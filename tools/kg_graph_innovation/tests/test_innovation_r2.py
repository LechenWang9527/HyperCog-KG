"""DS-12 Round-2 self-tests for PT-KG graph upgrades and spectral regularization.

Coverage:
1. zpd_h1 hybrid rec construction (9 old edges + 1 W_ped edge per train student).
2. Entity spectral Laplacian exact zero, finite-difference gradient, weight scale invariance.
3. abelian_diff kcfr initialization and stratified_sqrt state-group coverage.
4. Backward-compatible default 4-step CPU parity against frozen Core_Bal035.
5. Full Round-2 switch CPU smoke with valid scoring and spectral diagnostics.

No test reads the test split, HeldOut data, or metric artifacts.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POOL_FILE = ROOT / "runs/semantic_fpkc_20261113/stability/valid/results.npz"

_ASSETS = None


def get_assets():
    global _ASSETS
    if _ASSETS is None:
        from tools.kg_graph_innovation.kg_builder import load_innovation_assets

        _ASSETS = load_innovation_assets()
    return _ASSETS


def load_pool() -> np.ndarray:
    with np.load(POOL_FILE, allow_pickle=False) as z:
        return np.asarray(z["pool"], dtype=np.int64)


def _fd_gradient(fn, tensor: torch.Tensor, row: int, col: int, eps: float = 1e-6) -> float:
    orig = float(tensor.data[row, col])
    tensor.data[row, col] = orig + eps
    plus = float(fn())
    tensor.data[row, col] = orig - eps
    minus = float(fn())
    tensor.data[row, col] = orig
    return (plus - minus) / (2.0 * eps)


class TestHybrid1Rec(unittest.TestCase):
    """Top-9 old ready/ZPD edges plus one W_ped pedagogical edge per student."""

    @classmethod
    def setUpClass(cls):
        cls.assets = get_assets()

    def test_shape_relation_and_per_student_counts(self):
        from collections import Counter

        a = self.assets
        triples = a.zpd_hybrid1_triples
        self.assertEqual(triples.shape, (3670, 3))
        np.testing.assert_array_equal(np.unique(triples[:, 1]), np.array([a.base.rel_rec]))

        per_student = Counter(int(r[0]) for r in triples.tolist())
        self.assertEqual(len(per_student), 367)
        self.assertEqual(set(per_student.values()), {10})

    def test_exactly_nine_old_and_one_wped_per_student(self):
        from collections import Counter

        a = self.assets
        old_edges = set(map(tuple, a.base.old_rec_triples.tolist()))
        old_count = Counter()
        new_count = Counter()
        for row in a.zpd_hybrid1_triples.tolist():
            key = tuple(int(v) for v in row)
            if key in old_edges:
                old_count[int(row[0])] += 1
            else:
                new_count[int(row[0])] += 1

        self.assertEqual(len(old_count), 367)
        self.assertEqual(len(new_count), 367)
        self.assertEqual(set(old_count.values()), {9})
        self.assertEqual(set(new_count.values()), {1})

        old_by_uid = Counter(int(r[0]) for r in a.base.old_rec_triples.tolist())
        self.assertEqual(set(old_by_uid.values()), {10})
        for uid in old_by_uid:
            self.assertLessEqual(old_count[uid], old_by_uid[uid])


class TestEntitySpectralLaplacian(unittest.TestCase):
    """Weight-normalized entity smoothness functional and its gradient."""

    DIM = 6

    def test_identical_embeddings_give_exact_zero(self):
        from tools.kg_graph_innovation.model import compute_entity_spectral_laplacian

        e = torch.full((30, self.DIM), 0.317, dtype=torch.float64)
        heads = torch.tensor([0, 1, 2, 10, 20], dtype=torch.long)
        tails = torch.tensor([5, 6, 7, 11, 21], dtype=torch.long)
        weights = torch.tensor([1.0, 0.5, 2.0, 0.25, 3.0], dtype=torch.float64)
        loss = compute_entity_spectral_laplacian(e, heads, tails, weights)
        self.assertEqual(float(loss), 0.0)

    def test_autograd_matches_central_finite_difference(self):
        from tools.kg_graph_innovation.model import compute_entity_spectral_laplacian

        rng = np.random.default_rng(20261126)
        e = torch.tensor(rng.normal(0.0, 0.30, size=(40, self.DIM)), dtype=torch.float64, requires_grad=True)
        heads = torch.tensor([0, 1, 2, 3, 10, 20, 30, 5, 8, 12], dtype=torch.long)
        tails = torch.tensor([4, 6, 7, 9, 11, 21, 31, 15, 18, 22], dtype=torch.long)
        weights = torch.tensor([1.0, 0.5, 2.0, 0.25, 3.0, 1.5, 0.75, 2.5, 1.25, 0.9], dtype=torch.float64)

        loss = compute_entity_spectral_laplacian(e, heads, tails, weights)
        self.assertGreater(float(loss.detach()), 1e-6)
        loss.backward()
        self.assertIsNotNone(e.grad)

        def scalar():
            with torch.no_grad():
                return float(compute_entity_spectral_laplacian(e, heads, tails, weights))

        worst = 0.0
        for row in (0, 4, 5, 12, 22, 31):
            for col in (0, 2, 5):
                fd = _fd_gradient(scalar, e, row, col)
                worst = max(worst, abs(fd - float(e.grad[row, col])))
        self.assertLess(worst, 1e-4, f"spectral FD mismatch {worst:.3e}")

    def test_edge_weight_scale_invariance(self):
        from tools.kg_graph_innovation.model import compute_entity_spectral_laplacian

        rng = np.random.default_rng(20261127)
        e = torch.tensor(rng.normal(0.0, 0.30, size=(25, self.DIM)), dtype=torch.float64)
        heads = torch.tensor([0, 2, 4, 6, 8], dtype=torch.long)
        tails = torch.tensor([1, 3, 5, 7, 9], dtype=torch.long)
        weights = torch.tensor([1.0, 0.5, 2.0, 0.25, 3.0], dtype=torch.float64)
        base = float(compute_entity_spectral_laplacian(e, heads, tails, weights))
        scaled = float(compute_entity_spectral_laplacian(e, heads, tails, weights * 2.5))
        self.assertLessEqual(abs(base - scaled), 1e-12)


class TestKcfrInitAndStateBalance(unittest.TestCase):
    """Abelian-difference kcfr init and sqrt-stratified state group allocation."""

    def test_abelian_diff_is_exact_relation_identity(self):
        from tools.kg_graph_innovation.model import initialize_kcfr_relation

        rng = np.random.default_rng(20261128)
        r_exfr = rng.normal(0.0, 0.20, size=(101, 9)).astype(np.float32)
        r_covers = rng.normal(0.0, 0.20, size=(1, 9)).astype(np.float32)
        out = initialize_kcfr_relation(r_exfr, r_covers, "abelian_diff")
        np.testing.assert_array_equal(out, r_exfr - r_covers)
        self.assertEqual(out.dtype, np.float32)

    def test_exfr_copy_is_independent_copy(self):
        from tools.kg_graph_innovation.model import initialize_kcfr_relation

        rng = np.random.default_rng(20261129)
        r_exfr = rng.normal(0.0, 0.20, size=(101, 9)).astype(np.float32)
        r_covers = rng.normal(0.0, 0.20, size=(1, 9)).astype(np.float32)
        out = initialize_kcfr_relation(r_exfr, r_covers, "exfr_copy")
        np.testing.assert_array_equal(out, r_exfr)
        out[0, 0] += 1.0
        self.assertNotEqual(float(out[0, 0]), float(r_exfr[0, 0]))

    def test_invalid_mode_raises(self):
        from tools.kg_graph_innovation.model import initialize_kcfr_relation

        r = np.zeros((101, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            initialize_kcfr_relation(r, r[:1], "bogus")

    def test_state_group_slices_cover_all_rows(self):
        from tools.kg_graph_innovation.model import (
            _stratified_counts,
            build_state_group_slices,
        )

        a = get_assets()
        state_triples = np.vstack([a.base.state_triples, a.kcfr_triples])
        groups = build_state_group_slices(state_triples, len(a.base.state_triples), "kcfr")
        self.assertEqual([g[0] for g in groups], ["mlkc", "pkc", "exfr", "kcfr"])
        covered = np.sort(np.concatenate([g[1] for g in groups]))
        np.testing.assert_array_equal(covered, np.arange(len(state_triples)))
        counts = _stratified_counts([len(g[1]) for g in groups], 48)
        self.assertEqual(int(counts.sum()), 48)
        self.assertTrue((counts >= 1).all())

        shared = np.vstack([a.base.state_triples, a.shared_exfr_kc_triples])
        shared_groups = build_state_group_slices(shared, len(a.base.state_triples), "shared_exfr_kc")
        self.assertEqual([g[0] for g in shared_groups], ["mlkc", "pkc", "exfr", "shared_exfr_kc"])
        covered_shared = np.sort(np.concatenate([g[1] for g in shared_groups]))
        np.testing.assert_array_equal(covered_shared, np.arange(len(shared)))

    def test_two_step_abelian_stratified_train_is_finite(self):
        from tools.kg_graph_innovation.model import InnovationConfig, train_innovation_gpu

        cfg = InnovationConfig(
            name="kcfr_abelian_state_stratified",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            state_balance_mode="stratified_sqrt",
            steps=2,
            device="cpu",
        )
        e_np, r_np, meta = train_innovation_gpu(get_assets(), 42, cfg)
        self.assertTrue(np.isfinite(e_np).all())
        self.assertTrue(np.isfinite(r_np).all())
        self.assertTrue(np.isfinite(meta["mean_base_loss"]))
        self.assertIsNotNone(meta["mean_struct_loss"])


class TestR2Parity(unittest.TestCase):
    """Default Round-2 config must remain numerically equivalent to frozen Core_Bal035."""

    @classmethod
    def setUpClass(cls):
        from tools.kg_core_upgrade.model import ArmConfig, train_arm_gpu
        from tools.kg_graph_innovation.model import InnovationConfig, train_innovation_gpu

        cls.assets = get_assets()
        cls.core_cfg = ArmConfig(
            name="core_r2_parity",
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            w_ml=1.0,
            w_pk=0.35,
            w_fr=0.35,
            use_prereq_hop=True,
            prereq_hop_weight=0.20,
            steps=4,
            align_num_negs=8,
            struct_batch=64,
            device="cpu",
        )
        cls.innov_cfg = InnovationConfig(name="r2_parity_check", steps=4, device="cpu")
        cls.e_core, cls.r_core, cls.meta_core = train_arm_gpu(cls.assets.base, 42, cls.core_cfg)
        cls.e_inn, cls.r_inn, cls.meta_inn = train_innovation_gpu(
            cls.assets, 42, cls.innov_cfg
        )

    def test_embeddings_match_core(self):
        e_diff = float(np.max(np.abs(self.e_core - self.e_inn[: len(self.e_core)])))
        r_diff = float(np.max(np.abs(self.r_core - self.r_inn[: len(self.r_core)])))
        self.assertLess(e_diff, 1e-5, f"entity drift {e_diff:.3e}")
        self.assertLess(r_diff, 1e-5, f"relation drift {r_diff:.3e}")

    def test_loss_trajectories_match_core(self):
        self.assertAlmostEqual(
            self.meta_core["mean_base_loss"], self.meta_inn["mean_base_loss"], places=6
        )
        self.assertAlmostEqual(
            self.meta_core["mean_align_loss"], self.meta_inn["mean_align_loss"], places=6
        )
        self.assertAlmostEqual(
            self.meta_core["mean_struct_loss"], self.meta_inn["mean_struct_loss"], places=6
        )

    def test_new_default_fields_are_inert(self):
        from tools.kg_graph_innovation.model import InnovationConfig, train_innovation_gpu

        cfg = InnovationConfig(name="r2_parity_check_single_thread", steps=4, device="cpu")
        explicit = InnovationConfig(
            name="r2_parity_explicit_defaults",
            steps=4,
            device="cpu",
            kcfr_init_mode="exfr_copy",
            state_balance_mode="none",
            lap_ml_scale=1.0,
            lap_pk_scale=1.0,
            lap_fr_scale=1.0,
            lap_kcfr_scale=1.0,
            lap_lvl_scale=1.0,
            aux_struct_batch=0,
            aux_struct_weight=0.50,
            entity_lap_weight=0.0,
            entity_lap_batch=64,
            use_coreq_spectral=False,
            use_sim_content_spectral=False,
            use_cog_peer_spectral=False,
            empirical_centroid_init=False,
        )
        # Single-threaded CPU reductions make the bit-for-bit comparison reproducible.
        prev_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            e_a, r_a, _ = train_innovation_gpu(self.assets, 42, cfg)
            e_b, r_b, _ = train_innovation_gpu(self.assets, 42, explicit)
        finally:
            torch.set_num_threads(prev_threads)
        self.assertEqual(float(np.max(np.abs(e_a - e_b))), 0.0)
        self.assertEqual(float(np.max(np.abs(r_a - r_b))), 0.0)


class TestR2FullSwitchSmoke(unittest.TestCase):
    """All Round-2 switches on CPU: finite training and valid scoring diagnostics."""

    def test_full_switch_four_step_cpu_smoke(self):
        from tools.kg_graph_innovation.model import (
            InnovationConfig,
            evaluate_valid_innovation_gpu,
            train_innovation_gpu,
        )

        assets = get_assets()
        cfg = InnovationConfig(
            name="r2_full_switch_smoke",
            rec_mode="zpd_h1",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            state_balance_mode="stratified_sqrt",
            use_denoised_covers=True,
            use_coreq_edges=True,
            use_sim_content_edges=True,
            use_scaffold_edges=True,
            use_seq_prog_edges=True,
            use_diff_anchors=True,
            use_cog_peers=True,
            stratified_struct=True,
            laplacian_weight=0.02,
            zpd_branch_weight=0.10,
            aux_struct_batch=16,
            entity_lap_weight=0.05,
            use_coreq_spectral=True,
            use_sim_content_spectral=True,
            use_cog_peer_spectral=True,
            steps=4,
            device="cpu",
        )
        e_np, r_np, meta = train_innovation_gpu(assets, 42, cfg)
        self.assertEqual(e_np.shape, (1584, e_np.shape[1]))
        self.assertEqual(r_np.shape, (415, r_np.shape[1]))
        self.assertTrue(np.isfinite(e_np).all())
        self.assertTrue(np.isfinite(r_np).all())
        self.assertIsNotNone(meta["mean_aux_struct_loss"])
        self.assertIsNotNone(meta["mean_spec_loss"])
        self.assertGreaterEqual(float(meta["mean_spec_loss"]), 0.0)

        scores, diag = evaluate_valid_innovation_gpu(assets, e_np, r_np, load_pool(), cfg)
        self.assertEqual(scores.shape, (92, 729))
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(diag["ml_out_q_corr_mean"], 0.0)


class TestEmpiricalCentroidInit(unittest.TestCase):
    """Empirical 367-train centroid initializer shapes, finiteness, and Abelian alignment."""

    def test_centroid_init_shapes_and_abelian_alignment(self):
        from tools.embedding_upgrade.data import model_arrays
        from tools.kg_graph_innovation.model import (
            InnovationConfig,
            compute_empirical_centroid_inits,
            train_innovation_gpu,
        )

        assets = get_assets()
        base = assets.base
        e_base, r_base = model_arrays(42, base.entity_rows)
        dim = e_base.shape[1]
        z_cov = np.zeros((1, dim), dtype=np.float32)
        z_pre = np.zeros((1, dim), dtype=np.float32)
        z_tail = np.zeros((8, dim), dtype=np.float32)
        z_lvl = np.zeros((21, dim), dtype=np.float32)

        r_cov, r_pre, r_tail, e_lvl = compute_empirical_centroid_inits(
            e_base.astype(np.float32), assets, False, z_cov, z_pre, z_tail, z_lvl
        )
        self.assertEqual(r_cov.shape, (1, dim))
        self.assertEqual(r_pre.shape, (1, dim))
        self.assertEqual(r_tail.shape, (8, dim))
        self.assertEqual(e_lvl.shape, (21, dim))
        self.assertTrue(np.isfinite(r_cov).all())
        self.assertTrue(np.isfinite(e_lvl).all())
        # Empirical r_exfr - r_cov must align much closer to r_mlkc than raw r_exfr at bin 50
        raw_cos = float(np.dot(r_base[252], r_base[50]) / (np.linalg.norm(r_base[252]) * np.linalg.norm(r_base[50])))
        ab_vec = r_base[252] - r_cov[0]
        ab_cos = float(np.dot(ab_vec, r_base[50]) / (np.linalg.norm(ab_vec) * np.linalg.norm(r_base[50])))
        self.assertGreater(ab_cos, raw_cos + 0.15)

        cfg = InnovationConfig(
            name="emp_centroid_2step",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            empirical_centroid_init=True,
            use_diff_anchors=True,
            zpd_branch_weight=0.10,
            steps=2,
            device="cpu",
        )
        e_np, r_np, _ = train_innovation_gpu(assets, 42, cfg)
        self.assertTrue(np.isfinite(e_np).all())
        self.assertTrue(np.isfinite(r_np).all())


class TestR4Switches(unittest.TestCase):
    """Round-4 denoised covers and rec-mode switches."""

    def test_denoised_covers_prune_692_zero_weight_edges(self):
        a = get_assets()
        base_set = {tuple(int(v) for v in row) for row in a.base.covers_triples.tolist()}
        den_set = {tuple(int(v) for v in row) for row in a.denoised_covers_triples.tolist()}
        self.assertEqual(len(base_set), 10642)
        self.assertEqual(len(den_set), 9950)
        self.assertEqual(len(a.denoised_covers_weights), 9950)
        removed = base_set - den_set
        self.assertEqual(len(removed), 692)
        self.assertEqual(den_set - base_set, set())

        content_path = ROOT / "runs/content_local_probe_20261104/content.npz"
        with np.load(content_path, allow_pickle=False) as cz:
            raw_cw = np.asarray(cz["weights"], dtype=np.float64)
        kc_pos = {int(loc): k for k, loc in enumerate(a.base.kc_local.tolist())}
        for ex_loc, _, kc_loc in removed:
            ex_id = int(a.base.ex_pos_from_local[int(ex_loc)])
            self.assertEqual(float(raw_cw[ex_id, kc_pos[int(kc_loc)]]), 0.0)

        from tools.kg_graph_innovation.model import InnovationConfig, train_innovation_gpu

        cfg_off = InnovationConfig(name="den_off", steps=2, device="cpu")
        cfg_on = InnovationConfig(name="den_on", use_denoised_covers=True, steps=2, device="cpu")
        _, _, meta_off = train_innovation_gpu(a, 42, cfg_off)
        _, _, meta_on = train_innovation_gpu(a, 42, cfg_on)
        self.assertTrue(np.isfinite(meta_off["mean_struct_loss"]))
        self.assertTrue(np.isfinite(meta_on["mean_struct_loss"]))
        self.assertNotEqual(meta_off["mean_struct_loss"], meta_on["mean_struct_loss"])

    def test_round4_rec_switch_smoke(self):
        from tools.kg_graph_innovation.model import (
            InnovationConfig,
            evaluate_valid_innovation_gpu,
            train_innovation_gpu,
        )

        assets = get_assets()
        pool = load_pool()
        for rec_mode in ("zpd_reweight", "zpd_h3", "zpd_pure"):
            cfg = InnovationConfig(
                name=f"r4_{rec_mode}",
                use_subset_edges=True,
                rec_mode=rec_mode,
                steps=2,
                device="cpu",
            )
            e_np, r_np, meta = train_innovation_gpu(assets, 42, cfg)
            self.assertTrue(np.isfinite(e_np).all(), rec_mode)
            self.assertTrue(np.isfinite(r_np).all(), rec_mode)
            self.assertTrue(np.isfinite(meta["mean_base_loss"]), rec_mode)
            scores, diag = evaluate_valid_innovation_gpu(assets, e_np, r_np, pool, cfg)
            self.assertEqual(scores.shape, (92, 729), rec_mode)
            self.assertTrue(np.isfinite(scores).all(), rec_mode)
            self.assertEqual(diag["ml_out_q_corr_mean"], 0.0, rec_mode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
