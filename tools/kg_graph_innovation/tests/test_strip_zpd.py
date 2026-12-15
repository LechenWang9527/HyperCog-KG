"""Unit tests for the 2-arm ZPD/anchor stripping confirmation (isolation, zero-anchor touch, parity)."""
from __future__ import annotations

import ast
import builtins
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.kg_core_upgrade.model import (
    ArmConfig,
    _build_prereq_parent_matrix,
    score_items_q_grounded_torch,
)
from tools.kg_graph_innovation.kg_builder import (
    REL_AT_ABILITY,
    REL_HAS_DIFF,
    load_innovation_assets,
)
from tools.kg_graph_innovation.model import (
    InnovationConfig,
    evaluate_valid_innovation_gpu,
    score_items_innovation_torch,
    train_innovation_gpu,
)
from tools.kg_graph_innovation.run_strip_zpd_confirm import (
    _initial_anchor_slice,
    build_strip_systems,
)


class TestStripZPDConfigsAndIsolation(unittest.TestCase):
    def test_strip_arm_configs_exact_diff(self):
        arms = build_strip_systems()
        self.assertEqual([a.name for a in arms], ["Strip_00_NoAnchors_NoZPD", "Strip_01_KeepAnchors_NoZPD"])
        a0, a1 = arms
        self.assertFalse(a0.use_diff_anchors)
        self.assertTrue(a1.use_diff_anchors)
        self.assertEqual(a0.zpd_branch_weight, 0.0)
        self.assertEqual(a1.zpd_branch_weight, 0.0)
        self.assertTrue(a0.use_denoised_covers and a1.use_denoised_covers)
        self.assertTrue(a0.use_coreq_edges and a0.use_subset_edges)
        self.assertEqual(a0.aux_struct_batch, 32)
        self.assertEqual(a0.state_balance_mode, "stratified_sqrt")
        self.assertAlmostEqual(a0.laplacian_weight, 0.015)

    def test_no_forbidden_test_paths_in_runner_source(self):
        src = (ROOT / "tools/kg_graph_innovation/run_strip_zpd_confirm.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        docstrings = {
            node.body[0].value
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        }
        forbidden = ("/test/", "inputs_test", "scored_test", "heldout", "test_triples", "valid_triples")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docstrings:
                low = node.value.lower()
                for bad in forbidden:
                    self.assertNotIn(bad, low)

    def test_no_anchors_arm_leaves_21_anchors_and_diff_rels_bitwise_untouched(self):
        orig_open = builtins.open
        orig_path_open = Path.open
        orig_np_load = np.load

        def _guard(path_obj):
            p = str(path_obj).replace("\\", "/").lower()
            for bad in ("/test/", "inputs_test", "scored_test", "heldout", "reference.npz", "test_triples.txt", "valid_triples.txt"):
                if bad in p:
                    raise AssertionError(f"Forbidden path touched: {path_obj}")

        with mock.patch("builtins.open", lambda f, *a, **kw: (_guard(f), orig_open(f, *a, **kw))[1]), \
             mock.patch.object(Path, "open", lambda self, *a, **kw: (_guard(self), orig_path_open(self, *a, **kw))[1]), \
             mock.patch("numpy.load", lambda f, *a, **kw: (_guard(f) if isinstance(f, (str, Path)) else None, orig_np_load(f, *a, **kw))[1]):
            assets = load_innovation_assets()
            base_cfg = build_strip_systems()[0]
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            cfg = InnovationConfig(**{**base_cfg.__dict__, "steps": 2, "device": dev})
            e_np, r_np, _ = train_innovation_gpu(assets, 42, cfg)

        n_base = len(assets.base.entity_rows)
        self.assertEqual(n_base, 1563)
        e_lvl_init, r_tail_init = _initial_anchor_slice(42, e_np.shape[1])
        self.assertEqual(float(np.max(np.abs(e_np[n_base:] - e_lvl_init))), 0.0)
        self.assertEqual(float(np.max(np.abs(r_np[REL_HAS_DIFF] - r_tail_init[REL_HAS_DIFF - 407]))), 0.0)
        self.assertEqual(float(np.max(np.abs(r_np[REL_AT_ABILITY] - r_tail_init[REL_AT_ABILITY - 407]))), 0.0)

        # Scoring with zpd_branch_weight=0.0 must match Core_Bal035 unchanged scoring formula
        base = assets.base
        pool = np.arange(20, dtype=np.int64)
        e_t = torch.tensor(e_np, dtype=torch.float32)
        r_t = torch.tensor(r_np, dtype=torch.float32)
        p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
        p_mat_t = torch.tensor(p_mat_np, dtype=torch.long)
        p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32)

        s_innov = score_items_innovation_torch(
            e_t, r_t,
            torch.tensor(base.kc_local, dtype=torch.long),
            torch.tensor(base.ex_local[pool], dtype=torch.long),
            torch.tensor(base.w_content[pool], dtype=torch.float32),
            torch.tensor(base.ml_valid[:5], dtype=torch.long),
            torch.tensor(base.pk_valid[:5], dtype=torch.long),
            torch.tensor(base.frkc_valid[:5], dtype=torch.long),
            torch.tensor(assets.valid_ability_lvl_local[:5], dtype=torch.long),
            base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
        )
        arm_cfg = ArmConfig(
            name="core_ref", rec_teacher="old", use_covers_edges=True, use_prereq_edges=True,
            query_mode="q_content", forgetting_mode="per_kc_frkc",
            w_ml=cfg.w_ml, w_pk=cfg.w_pk, w_fr=cfg.w_fr,
            use_prereq_hop=True, prereq_hop_weight=cfg.prereq_hop_weight, device="cpu",
        )
        s_core = score_items_q_grounded_torch(
            e_t[:n_base], r_t[:306],
            torch.tensor(base.kc_local, dtype=torch.long),
            torch.tensor(base.ex_local[pool], dtype=torch.long),
            torch.tensor(base.w_content[pool], dtype=torch.float32),
            torch.tensor(base.ml_valid[:5], dtype=torch.long),
            torch.tensor(base.pk_valid[:5], dtype=torch.long),
            torch.tensor(base.fr_valid[:5], dtype=torch.long),
            torch.tensor(base.frkc_valid[:5], dtype=torch.long),
            base.rel_rec, base.rel_prereq, arm_cfg, p_mat_t, p_mask_t,
        )
        self.assertLessEqual(float((s_innov - s_core).abs().max().item()), 1e-5)

        # Zero OUT_Q leak counterfactual check: perturb KCs with zero w_content AND not a prereq parent of any active KC
        sc0, _ = evaluate_valid_innovation_gpu(assets, e_np, r_np, pool, cfg)
        active_kcs = np.flatnonzero(base.w_content[pool].sum(axis=0) > 0.0)
        parent_kcs = set()
        for k in active_kcs:
            for slot in range(p_mat_np.shape[1]):
                if p_mask_np[k, slot] > 0:
                    parent_kcs.add(int(p_mat_np[k, slot]))
        blocked = set(active_kcs.tolist()) | parent_kcs
        truly_out_kcs = np.asarray([k for k in range(base.w_content.shape[1]) if k not in blocked], dtype=np.int64)
        self.assertGreater(len(truly_out_kcs), 0)
        e_pert = e_np.copy()
        e_pert[base.kc_local[truly_out_kcs]] += 1000.0
        sc1, _ = evaluate_valid_innovation_gpu(assets, e_pert, r_np, pool, cfg)
        self.assertEqual(float(np.max(np.abs(sc0 - sc1))), 0.0)


if __name__ == "__main__":
    unittest.main()
