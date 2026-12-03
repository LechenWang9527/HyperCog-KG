"""Unit tests for the Tier-1B post-hoc audit helpers.

The tests cover the pure scoring / deletion logic by hand (2 items x 3 KCs),
the frozen pick constructions, and the family-specific permutation operator.
They do not touch the test split, do not load any held-out artifact, and do not
train anything.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.embedding_upgrade.evaluate import Validation
from tools.kg_core_architecture_ab.audit_posthoc import (
    compute_dual_aopc_from_arrays,
    conjunctive_q_aggregate_np,
    full_score_item,
    g_only_raw_picks,
    g_plus_sameq_picks,
    kge_only_rank_picks,
    permute_checkpoint,
    raw_kge_picks,
)

HAS_PARENTS = np.array([1, 1, 0], dtype=bool)


class FullScoreHandTest(unittest.TestCase):
    """Hand-computed 2 items x 3 KCs scenario."""

    def test_linear_score_and_prereq_reweight(self):
        # Item A: w = [0.5, 0.3, 0.2]; two KCs carry a prerequisite parent.
        w = np.array([0.5, 0.3, 0.2])
        vals = np.array([10.0, 6.0, 2.0])
        hop = np.array([8.0, 4.0, 0.0])
        s = full_score_item(vals, w, hop, 0.0, HAS_PARENTS, 0.20, 0.0)
        # main = 7.2; hop = 0.2 * (0.5*8 + 0.3*4) / 0.8 = 1.3
        self.assertAlmostEqual(s, 8.5, places=12)

        rng = np.random.default_rng(0)
        res = compute_dual_aopc_from_arrays(vals, w, hop, 0.0, HAS_PARENTS, 0.20, 0.0, rng)
        # Deleting KC0 (highest, w = 0.5): remaining [0.6, 0.4], hop over KC1 only.
        self.assertAlmostEqual(res["top_del"][1], 8.5 - 5.2, places=10)
        # Deleting the bottleneck KC2 (value 2, no parent): [0.625, 0.375] + hop.
        self.assertAlmostEqual(res["bot_lift"][1], 1.3, places=10)

    def test_dead_edge_is_excluded_from_active_support(self):
        # KC2 has q > 0 but w_content == 0: it must never enter active_kcs.
        w = np.array([0.6, 0.4, 0.0])
        vals = np.array([9.0, 4.0, 10.0])  # dead edge has the largest value
        hop = np.array([5.0, 2.0, 0.0])
        rng = np.random.default_rng(7)
        res = compute_dual_aopc_from_arrays(
            vals, w, hop, 0.0, HAS_PARENTS, 0.20, 0.0, rng, k_dels=(1, 2, 3)
        )
        # Full score = 7.0 main + 0.2 * 3.8 hop = 7.76.
        # k=1 uses KC0 (top) and KC1 (bottleneck); never KC2.
        self.assertAlmostEqual(res["top_del"][1], 7.76 - 4.4, places=10)
        self.assertAlmostEqual(res["bot_lift"][1], 10.0 - 7.76, places=10)
        # Deleting a zero-weight KC leaves the score unchanged.
        self.assertLess(res["out_q_leak"][1], 1e-7)
        # k=2 exhausts the active support, so the loop skips it (len(active) == 2).
        self.assertNotIn(2, res["top_del"])

    def test_prereq_reweight_after_deleting_parent_kc(self):
        w = np.array([0.5, 0.3, 0.2])
        vals = np.array([10.0, 6.0, 2.0])
        hop = np.array([8.0, 4.0, 0.0])
        w_new = w.copy()
        w_new[0] = 0.0
        w_new /= w_new.sum()
        expected = 0.6 * 6.0 + 0.4 * 2.0 + 0.20 * 4.0  # hop reweights over KC1 only
        got = full_score_item(vals, w_new, hop, 0.0, HAS_PARENTS, 0.20, 0.0)
        self.assertAlmostEqual(got, expected, places=12)

    def test_softmin_beats_linear_on_bottleneck_short_board(self):
        vals = np.array([10.0, 10.0, 1.0])
        w = np.ones(3) / 3.0
        hop = np.zeros(3)
        has_parents = np.zeros(3, dtype=bool)

        linear = full_score_item(vals, w, hop, 0.0, has_parents, 0.0, 0.0)
        soft = full_score_item(
            vals, w, hop, 0.0, has_parents, 0.0, 0.0, conj_lambda=0.45, conj_tau=0.8
        )
        self.assertAlmostEqual(linear, 7.0, places=12)
        # -tau * log(mean(exp(-s/tau))) with tau = 0.8.
        expected_soft = -0.8 * np.log((2 * np.exp(-12.5) + np.exp(-1.25)) / 3.0)
        expected = 0.55 * 7.0 + 0.45 * expected_soft
        self.assertAlmostEqual(soft, expected, places=12)

        rng_a = np.random.default_rng(11)
        rng_b = np.random.default_rng(11)
        lin_res = compute_dual_aopc_from_arrays(
            vals, w, hop, 0.0, has_parents, 0.0, 0.0, rng_a, conj_lambda=None
        )
        soft_res = compute_dual_aopc_from_arrays(
            vals, w, hop, 0.0, has_parents, 0.0, 0.0, rng_b, conj_lambda=0.45, conj_tau=0.8
        )
        self.assertGreater(soft_res["bot_lift"][1], lin_res["bot_lift"][1])
        self.assertLess(soft_res["top_del"][1], lin_res["top_del"][1])
        # Hand solution for the bottleneck deletion (keep [10, 10]).
        self.assertAlmostEqual(soft_res["bot_lift"][1], 10.0 - expected, places=10)
        # And for the top deletion (keep [10, 1]).
        kept = 0.55 * 5.5 + 0.45 * (-0.8 * np.log((np.exp(-12.5) + np.exp(-1.25)) / 2.0))
        self.assertAlmostEqual(soft_res["top_del"][1], expected - kept, places=10)

    def test_conjunctive_matches_torch_reference(self):
        import torch

        from tools.kg_core_architecture_ab.hypercog import conjunctive_q_aggregate

        rng = np.random.default_rng(3)
        vals = rng.normal(size=112)
        w = rng.random(112)
        w[rng.random(112) < 0.3] = 0.0
        got = conjunctive_q_aggregate_np(vals, w, 0.45, 0.8)
        ref = float(
            conjunctive_q_aggregate(
                torch.tensor(vals[None], dtype=torch.float64),
                torch.tensor(w[None], dtype=torch.float64),
                0.45,
                0.8,
            ).item()
        )
        self.assertLess(abs(got - ref), 1e-10)


class PickConstructionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = Validation()

    def test_g_plus_sameq_matches_explicit_reference(self):
        v = self.v
        ids = np.broadcast_to(v.pool, v.g_rank.shape)
        order = np.lexsort((ids, v.g_rank), axis=-1)
        values = []
        for u, row in enumerate(order):
            strict = np.argsort(row)
            members = {}
            for c in np.unique(v.classes[row[:20]]):
                group = np.flatnonzero(v.classes == c)
                find = np.lexsort((v.pool[group], strict[group], -v.priority[u, group]))
                members[int(c)] = iter(v.pool[group[find]])
            values.append([next(members[int(v.classes[old])]) for old in row[:20]])
        ref = np.asarray(values)
        np.testing.assert_array_equal(g_plus_sameq_picks(v), ref)
        # The coarse stage is exactly the G-only ranking.
        np.testing.assert_array_equal(g_only_raw_picks(v), v.pool[order[:, :20]])

    def test_g_plus_sameq_frozen_metrics(self):
        v = self.v
        stats = v.metric(g_plus_sameq_picks(v)).mean(0)
        # Reproducible endpoint values of the frozen G_content + same-Q chain.
        expected = np.array([0.8249060662073632, 0.8167040460238538,
                             0.34881604710230996, 0.33103221551642803])
        np.testing.assert_allclose(stats, expected, atol=1e-12, rtol=0)

    def test_zero_scores_through_frozen_rank_are_not_g_only(self):
        # Forensics: argsort(argsort(-0)) returns the position vector, so a
        # literal all-zero score tensor does NOT produce a pure G_content
        # ordering in Validation.rank.  This pins the documented deviation from
        # the DS-19 audit table instead of silently asserting a false identity.
        v = self.v
        frozen = v.rank(np.zeros((1, len(v.uids), len(v.pool))))
        stats = v.metric(frozen).mean(0)
        np.testing.assert_allclose(
            stats, np.array([0.78331789, 0.78615326, 0.30069285, 0.29120712]), atol=1e-8, rtol=0
        )
        self.assertFalse(np.array_equal(frozen, g_plus_sameq_picks(v)))

    def test_kge_only_rank_hand_computed(self):
        pool = np.array([10, 20, 30, 40])
        scores3 = np.array([
            [[0.9, 0.1, 0.5, 0.5]],
            [[0.1, 0.9, 0.5, 0.5]],
            [[0.5, 0.5, 0.9, 0.1]],
        ])
        dummy = SimpleNamespace(pool=pool)
        got = kge_only_rank_picks(scores3, dummy)
        # Per-seed ranks -> [0,3,1,2], [3,0,1,2], [1,2,0,3]; avg = [1.333,1.667,0.667,2.333]
        # median = [1,2,1,2]; fused order -> positions [2,0,1,3].
        np.testing.assert_array_equal(got[0], np.array([30, 10, 20, 40]))

    def test_kge_only_rank_stable_on_fully_tied_scores(self):
        # A fully tied score row yields rank = arange, so the coarse order is
        # the pool order itself (no spurious reshuffle).
        pool = np.array([50, 10, 30, 20])
        scores3 = np.zeros((3, 1, 4))
        dummy = SimpleNamespace(pool=pool)
        got = kge_only_rank_picks(scores3, dummy)
        np.testing.assert_array_equal(got[0], pool)

    def test_raw_kge_picks_tie_break(self):
        scores = np.array([[0.5, 0.5, 0.9, 0.1]])
        pool = np.array([40, 10, 30, 20])
        got = raw_kge_picks(scores, pool)
        self.assertEqual(int(got[0, 0]), 30)
        self.assertEqual(int(got[0, 1]), 10)


class PermutationLogicTest(unittest.TestCase):
    def _spec(self, family):
        return SimpleNamespace(family=family)

    def test_box_permutes_relation_and_radii(self):
        ckpt = {
            "entity": np.arange(12, dtype=np.float32).reshape(6, 2),
            "relation": np.arange(12, dtype=np.float32).reshape(6, 2),
            "rho_rel_l": np.arange(12, dtype=np.float32).reshape(6, 2),
            "rho_rel_r": np.arange(12, dtype=np.float32).reshape(6, 2),
        }
        a = permute_checkpoint(ckpt, self._spec("box"), np.random.default_rng(5))
        b = permute_checkpoint(ckpt, self._spec("box"), np.random.default_rng(5))
        c = permute_checkpoint(ckpt, self._spec("box"), np.random.default_rng(6))
        np.testing.assert_array_equal(a["relation"], b["relation"])
        np.testing.assert_array_equal(a["rho_rel_l"], b["rho_rel_l"])
        self.assertFalse(np.array_equal(a["relation"], c["relation"]))
        self.assertFalse(np.array_equal(a["relation"], ckpt["relation"]))
        np.testing.assert_array_equal(a["entity"], ckpt["entity"])

    def test_cheb_pure_permutes_columns_and_relation(self):
        ckpt = {
            "entity": np.arange(20, dtype=np.float32).reshape(10, 2),
            "relation": np.arange(6, dtype=np.float32).reshape(3, 2),
            "C_ml": np.arange(8, dtype=np.float32).reshape(4, 2),
            "C_pk": np.arange(8, dtype=np.float32).reshape(4, 2),
            "C_fr": np.arange(8, dtype=np.float32).reshape(4, 2),
        }
        a = permute_checkpoint(ckpt, self._spec("func"), np.random.default_rng(9))
        b = permute_checkpoint(ckpt, self._spec("func"), np.random.default_rng(9))
        for key in ("relation", "C_ml", "C_pk", "C_fr"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["C_ml"], ckpt["C_ml"]))
        self.assertEqual(a["relation"].shape, ckpt["relation"].shape)

    def test_resgated_permutes_relation_rows_and_feature_columns(self):
        ckpt = {
            "entity": np.arange(20, dtype=np.float32).reshape(10, 2),
            "relation": np.arange(12, dtype=np.float32).reshape(6, 2),
            "C_res_ml": np.arange(8, dtype=np.float32).reshape(4, 2),
            "C_gate_ml": np.arange(8, dtype=np.float32).reshape(4, 2),
        }
        a = permute_checkpoint(ckpt, self._spec("func"), np.random.default_rng(13))
        b = permute_checkpoint(ckpt, self._spec("func"), np.random.default_rng(13))
        for key in ("relation", "C_res_ml", "C_gate_ml"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["relation"], ckpt["relation"]))
        self.assertFalse(np.array_equal(a["C_res_ml"], ckpt["C_res_ml"]))

    def test_hyper_and_ptkg_permute_only_relation_rows(self):
        for family in ("hyper", "ptkg"):
            ckpt = {
                "entity": np.arange(20, dtype=np.float32).reshape(10, 2),
                "relation": np.arange(12, dtype=np.float32).reshape(6, 2),
            }
            a = permute_checkpoint(ckpt, self._spec(family), np.random.default_rng(17))
            b = permute_checkpoint(ckpt, self._spec(family), np.random.default_rng(17))
            np.testing.assert_array_equal(a["relation"], b["relation"])
            np.testing.assert_array_equal(a["entity"], ckpt["entity"])
            self.assertFalse(np.array_equal(a["relation"], ckpt["relation"]))

    def test_permutation_is_a_true_row_permutation(self):
        ckpt = {"entity": np.zeros((4, 2), np.float32), "relation": np.arange(10, dtype=np.float32).reshape(5, 2)}
        a = permute_checkpoint(ckpt, self._spec("hyper"), np.random.default_rng(21))
        original_rows = {tuple(row) for row in ckpt["relation"].tolist()}
        permuted_rows = {tuple(row) for row in a["relation"].tolist()}
        self.assertEqual(original_rows, permuted_rows)


if __name__ == "__main__":
    unittest.main()
