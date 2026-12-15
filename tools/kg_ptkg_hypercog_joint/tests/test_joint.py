"""Anti-cheat, parity, gradient, OUT_Q=0, and smoke tests for PTKG+HyperCog joint."""
from __future__ import annotations

import ast
import builtins
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.kg_core_architecture_ab.audit_posthoc import full_score_item
from tools.kg_core_upgrade.model import _build_prereq_parent_matrix
from tools.kg_graph_innovation.kg_builder import REL_HAS_DIFF, load_innovation_assets
from tools.kg_graph_innovation.model import (
    InnovationConfig,
    score_items_innovation_torch,
    train_innovation_gpu,
)
from tools.kg_ptkg_hypercog_joint.joint import (
    JointConfig,
    evaluate_valid_joint_gpu,
    score_items_joint_torch,
    train_joint_gpu,
)


class TestIsolation(unittest.TestCase):
    def test_ast_isolation(self):
        src = (ROOT / "tools/kg_ptkg_hypercog_joint/joint.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = (
            "evaluate",
            "cogeer_acc",
            "po_seen",
            "heldout",
            "held_out",
            "audit_posthoc",
            "rec_supervision_probe",
            "run_confirm_3seed",
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        self.assertNotIn(bad, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    self.assertNotIn(bad, node.module)

    def test_dynamic_import_firewall(self):
        code = (
            "import sys, tools.kg_ptkg_hypercog_joint.joint; "
            "print('\\n'.join(sorted(sys.modules)))"
        )
        out = subprocess.check_output(
            [sys.executable, "-B", "-c", code], cwd=str(ROOT), text=True
        )
        loaded = set(out.splitlines())
        for mod in (
            "tools.embedding_upgrade.evaluate",
            "tools.cogeer_acc.cogeer_acc",
            "tools.rec_supervision_probe.data",
            "tools.kg_core_architecture_ab.audit_posthoc",
        ):
            self.assertNotIn(mod, loaded)

    def test_runtime_io_guard(self):
        opened: list[str] = []
        orig_open = builtins.open
        orig_path_open = Path.open
        orig_np_load = np.load

        def _check(path_obj):
            p = str(path_obj).replace("\\", "/").lower()
            opened.append(p)
            for bad in (
                "/test/", "inputs_test", "scored_test", "heldout",
                "reference.npz", "test_triples.txt", "valid_triples.txt",
            ):
                if bad in p:
                    raise AssertionError(f"Forbidden path touched: {path_obj}")

        def guarded_open(file, *args, **kwargs):
            _check(file)
            return orig_open(file, *args, **kwargs)

        def guarded_path_open(self, *args, **kwargs):
            _check(self)
            return orig_path_open(self, *args, **kwargs)

        def guarded_np_load(file, *args, **kwargs):
            if isinstance(file, (str, Path)):
                _check(file)
            return orig_np_load(file, *args, **kwargs)

        with mock.patch("builtins.open", guarded_open), \
             mock.patch.object(Path, "open", guarded_path_open), \
             mock.patch("numpy.load", guarded_np_load):
            assets = load_innovation_assets()
            cfg = JointConfig(name="io_check", steps=1, device="cpu", agg_mode="softmin", conj_lambda=0.45, conj_tau=0.8)
            train_joint_gpu(assets, 42, cfg)
        self.assertGreater(len(opened), 0)


class TestParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_innovation_assets()

    def test_corebal035_2step_cpu_parity(self):
        ref_cfg = InnovationConfig(name="ref_core", steps=2, device="cpu")
        new_cfg = JointConfig(name="new_core", steps=2, device="cpu", agg_mode="linear", conj_lambda=0.0)
        e_ref, r_ref, _ = train_innovation_gpu(self.assets, 42, ref_cfg)
        e_new, r_new, _ = train_joint_gpu(self.assets, 42, new_cfg)
        self.assertLessEqual(float(np.max(np.abs(e_ref - e_new))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(r_ref - r_new))), 1e-6)

    def test_ptkg_unified_2step_cpu_parity_and_zero_lambda(self):
        common = dict(
            rec_mode="old",
            use_denoised_covers=True,
            state_balance_mode="stratified_sqrt",
            laplacian_weight=0.015,
            lap_ml_scale=0.5,
            lap_pk_scale=1.5,
            lap_fr_scale=0.5,
            lap_kcfr_scale=1.0,
            lap_lvl_scale=1.0,
            use_coreq_edges=True,
            use_subset_edges=True,
            aux_struct_batch=32,
            aux_struct_weight=0.40,
            entity_lap_weight=0.03,
            entity_lap_batch=64,
            use_coreq_spectral=True,
            use_cog_peer_spectral=True,
            use_diff_anchors=True,
            zpd_branch_weight=0.05,
            steps=2,
            device="cpu",
        )
        ref_cfg = InnovationConfig(name="ref_ptkg", **common)
        lin_cfg = JointConfig(name="lin_ptkg", agg_mode="linear", conj_lambda=0.0, **common)
        sm0_cfg = JointConfig(name="sm0_ptkg", agg_mode="softmin", conj_lambda=0.0, conj_tau=0.8, **common)

        e_ref, r_ref, _ = train_innovation_gpu(self.assets, 42, ref_cfg)
        e_lin, r_lin, _ = train_joint_gpu(self.assets, 42, lin_cfg)
        e_sm0, r_sm0, _ = train_joint_gpu(self.assets, 42, sm0_cfg)

        self.assertLessEqual(float(np.max(np.abs(e_ref - e_lin))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(r_ref - r_lin))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(e_ref - e_sm0))), 1e-5)

        pool_path = ROOT / "runs/kg_edu_baselines_20261124/inputs/pool_729.json"
        pool = np.asarray(json.loads(pool_path.read_text(encoding="utf-8")), dtype=np.int64)
        base = self.assets.base
        p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
        args = (
            torch.tensor(base.kc_local, dtype=torch.long),
            torch.tensor(base.ex_local[pool[:16]], dtype=torch.long),
            torch.tensor(base.w_content[pool[:16]], dtype=torch.float32),
            torch.tensor(base.ml_valid[:4], dtype=torch.long),
            torch.tensor(base.pk_valid[:4], dtype=torch.long),
            torch.tensor(base.frkc_valid[:4], dtype=torch.long),
            torch.tensor(self.assets.valid_ability_lvl_local[:4], dtype=torch.long),
            base.rel_rec,
            base.rel_prereq,
        )
        mats = (torch.tensor(p_mat_np, dtype=torch.long), torch.tensor(p_mask_np, dtype=torch.float32))
        sc_ref = score_items_innovation_torch(torch.tensor(e_ref), torch.tensor(r_ref), *args, ref_cfg, *mats)
        sc_lin = score_items_joint_torch(torch.tensor(e_lin), torch.tensor(r_lin), *args, lin_cfg, *mats)
        sc_sm0 = score_items_joint_torch(torch.tensor(e_sm0), torch.tensor(r_sm0), *args, sm0_cfg, *mats)
        self.assertLessEqual(float((sc_ref - sc_lin).abs().max()), 1e-6)
        self.assertLessEqual(float((sc_ref - sc_sm0).abs().max()), 1e-4)


class TestJointMathAndInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_innovation_assets()
        base = cls.assets.base
        # Find items that explicitly have both q>0 & w_content==0 dead edges
        cls.dead_items = np.flatnonzero(((base.q > 0) & (base.w_content == 0)).any(axis=1))[:8]
        cls.p_mat_np, cls.p_mask_np = _build_prereq_parent_matrix(base)

    def test_out_q_and_dead_edge_strict_zero_invariance(self):
        base = self.assets.base
        rng = np.random.default_rng(77)
        e_np = rng.normal(0.0, 0.1, size=(self.assets.n_ext_entities, 16)).astype(np.float64)
        r_np = rng.normal(0.0, 0.1, size=(415, 16)).astype(np.float64)
        cfg = JointConfig(
            name="inv", agg_mode="softmin", conj_lambda=0.45, conj_tau=0.8,
            zpd_branch_weight=0.05, prereq_hop_weight=0.20,
        )
        items = self.dead_items
        w_t = torch.tensor(base.w_content[items], dtype=torch.float64)
        p_mat_t = torch.tensor(self.p_mat_np, dtype=torch.long)
        p_mask_t = torch.tensor(self.p_mask_np, dtype=torch.float64)

        def _eval(ea, ra):
            return score_items_joint_torch(
                torch.tensor(ea), torch.tensor(ra),
                torch.tensor(base.kc_local, dtype=torch.long),
                torch.tensor(base.ex_local[items], dtype=torch.long),
                w_t,
                torch.tensor(base.ml_valid[:2], dtype=torch.long),
                torch.tensor(base.pk_valid[:2], dtype=torch.long),
                torch.tensor(base.frkc_valid[:2], dtype=torch.long),
                torch.tensor(self.assets.valid_ability_lvl_local[:2], dtype=torch.long),
                base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
            ).numpy()

        s0 = _eval(e_np, r_np)
        # Perturb every KC with w_content == 0 for item 0 (including dead q=1, w=0 KCs & non-parents)
        w0 = base.w_content[items[0]]
        dead_or_out = np.flatnonzero(w0 == 0)
        # Exclude KCs that serve as prerequisites of any active KC of item 0
        active = np.flatnonzero(w0 > 0)
        parents_of_active = {p for k in active for p in base.prereq_parents.get(int(k), [])}
        safe_out = [int(k) for k in dead_or_out if int(k) not in parents_of_active]
        self.assertGreater(len(safe_out), 0)

        e_mod = e_np.copy()
        r_mod = r_np.copy()
        # 1. Perturb KC entity embeddings for all zero-weight (incl. dead q=1, w=0) slots
        for k in safe_out:
            e_mod[base.kc_local[k]] += 1e4
        s1 = _eval(e_mod, r_mod)
        np.testing.assert_allclose(s1[:, 0], s0[:, 0], atol=1e-12, rtol=0)

        # 2. Verify relation perturbation on non-shared relation rows causes exact 0 change
        ml_row = base.ml_valid[:2].copy()
        pk_row = base.pk_valid[:2].copy()
        fr_row = base.frkc_valid[:2].copy()
        dead_k = int(safe_out[0])
        ml_row[:, dead_k] = 99
        pk_row[:, dead_k] = 200
        fr_row[:, dead_k] = 301
        ml_row[:, active] = np.clip(ml_row[:, active], 0, 80)
        pk_row[:, active] = np.clip(pk_row[:, active], 101, 180)
        fr_row[:, active] = np.clip(fr_row[:, active], 202, 280)
        r_iso = r_np.copy()
        r_iso[99] += 1e3
        r_iso[200] -= 1e3
        r_iso[301] += 5e2
        s_rel0 = score_items_joint_torch(
            torch.tensor(e_np), torch.tensor(r_np),
            torch.tensor(base.kc_local, dtype=torch.long),
            torch.tensor(base.ex_local[items], dtype=torch.long),
            w_t, torch.tensor(ml_row, dtype=torch.long),
            torch.tensor(pk_row, dtype=torch.long),
            torch.tensor(fr_row, dtype=torch.long),
            torch.tensor(self.assets.valid_ability_lvl_local[:2], dtype=torch.long),
            base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
        ).numpy()
        s_rel1 = score_items_joint_torch(
            torch.tensor(e_np), torch.tensor(r_iso),
            torch.tensor(base.kc_local, dtype=torch.long),
            torch.tensor(base.ex_local[items], dtype=torch.long),
            w_t, torch.tensor(ml_row, dtype=torch.long),
            torch.tensor(pk_row, dtype=torch.long),
            torch.tensor(fr_row, dtype=torch.long),
            torch.tensor(self.assets.valid_ability_lvl_local[:2], dtype=torch.long),
            base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
        ).numpy()
        np.testing.assert_allclose(s_rel1[:, 0], s_rel0[:, 0], atol=1e-12, rtol=0)

        # Active perturbation must change the score
        e_act = e_np.copy()
        e_act[base.kc_local[int(active[0])]] += 1.0
        s2 = _eval(e_act, r_np)
        self.assertGreater(float(np.max(np.abs(s2[:, 0] - s0[:, 0]))), 1e-2)

    def test_float64_central_difference_gradients(self):
        rng = np.random.default_rng(123)
        base = self.assets.base
        items = self.dead_items[:3]
        cfg = JointConfig(
            name="fd", agg_mode="softmin", conj_lambda=0.45, conj_tau=0.8,
            zpd_branch_weight=0.05, prereq_hop_weight=0.20,
        )
        e_np = rng.normal(0.0, 0.2, size=(self.assets.n_ext_entities, 8)).astype(np.float64)
        r_np = rng.normal(0.0, 0.2, size=(415, 8)).astype(np.float64)
        e_t = torch.tensor(e_np, dtype=torch.float64, requires_grad=True)
        r_t = torch.tensor(r_np, dtype=torch.float64, requires_grad=True)
        sc = score_items_joint_torch(
            e_t, r_t,
            torch.tensor(base.kc_local, dtype=torch.long),
            torch.tensor(base.ex_local[items], dtype=torch.long),
            torch.tensor(base.w_content[items], dtype=torch.float64),
            torch.tensor(base.ml_valid[:2], dtype=torch.long),
            torch.tensor(base.pk_valid[:2], dtype=torch.long),
            torch.tensor(base.frkc_valid[:2], dtype=torch.long),
            torch.tensor(self.assets.valid_ability_lvl_local[:2], dtype=torch.long),
            base.rel_rec, base.rel_prereq, cfg,
            torch.tensor(self.p_mat_np, dtype=torch.long),
            torch.tensor(self.p_mask_np, dtype=torch.float64),
        ).sum()
        sc.backward()

        eps = 1e-6
        active_k = int(np.flatnonzero(base.w_content[items[0]] > 0)[0])
        for label, arr, grad, row in (
            ("kc", e_np, e_t.grad.detach().numpy(), int(base.kc_local[active_k])),
            ("item", e_np, e_t.grad.detach().numpy(), int(base.ex_local[items[0]])),
            ("ability_lvl", e_np, e_t.grad.detach().numpy(), int(self.assets.valid_ability_lvl_local[0])),
            ("rel_has_diff", r_np, r_t.grad.detach().numpy(), REL_HAS_DIFF),
            ("rel_ml", r_np, r_t.grad.detach().numpy(), int(base.ml_valid[0, active_k])),
        ):
            for d in range(2):
                arr_p = arr.copy()
                arr_m = arr.copy()
                arr_p[row, d] += eps
                arr_m[row, d] -= eps
                with torch.no_grad():
                    def _f(ea, ra):
                        return float(score_items_joint_torch(
                            torch.tensor(ea), torch.tensor(ra),
                            torch.tensor(base.kc_local, dtype=torch.long),
                            torch.tensor(base.ex_local[items], dtype=torch.long),
                            torch.tensor(base.w_content[items], dtype=torch.float64),
                            torch.tensor(base.ml_valid[:2], dtype=torch.long),
                            torch.tensor(base.pk_valid[:2], dtype=torch.long),
                            torch.tensor(base.frkc_valid[:2], dtype=torch.long),
                            torch.tensor(self.assets.valid_ability_lvl_local[:2], dtype=torch.long),
                            base.rel_rec, base.rel_prereq, cfg,
                            torch.tensor(self.p_mat_np, dtype=torch.long),
                            torch.tensor(self.p_mask_np, dtype=torch.float64),
                        ).sum())
                    fd = (_f(arr_p, r_np) - _f(arr_m, r_np)) / (2 * eps) if arr is e_np else (_f(e_np, arr_p) - _f(e_np, arr_m)) / (2 * eps)
                self.assertAlmostEqual(float(grad[row, d]), fd, places=6, msg=f"FD mismatch on {label}[{row},{d}]")

    def test_full_score_item_matches_torch(self):
        base = self.assets.base
        rng = np.random.default_rng(9)
        e_np = rng.normal(0.0, 0.1, size=(self.assets.n_ext_entities, 12)).astype(np.float32)
        r_np = rng.normal(0.0, 0.1, size=(415, 12)).astype(np.float32)
        cfg = JointConfig(name="recon", agg_mode="softmin", conj_lambda=0.45, conj_tau=0.8, zpd_branch_weight=0.05)
        item_id = int(self.dead_items[0])
        sc_t = float(score_items_joint_torch(
            torch.tensor(e_np), torch.tensor(r_np),
            torch.tensor(base.kc_local, dtype=torch.long),
            torch.tensor([base.ex_local[item_id]], dtype=torch.long),
            torch.tensor(base.w_content[[item_id]], dtype=torch.float32),
            torch.tensor(base.ml_valid[:1], dtype=torch.long),
            torch.tensor(base.pk_valid[:1], dtype=torch.long),
            torch.tensor(base.frkc_valid[:1], dtype=torch.long),
            torch.tensor(self.assets.valid_ability_lvl_local[:1], dtype=torch.long),
            base.rel_rec, base.rel_prereq, cfg,
            torch.tensor(self.p_mat_np, dtype=torch.long),
            torch.tensor(self.p_mask_np, dtype=torch.float32),
        )[0, 0])

        # Reconstruct using exact numpy per-KC arrays
        kc_emb = e_np[base.kc_local]
        ex_c = e_np[base.ex_local[item_id]]
        rec_v = r_np[base.rel_rec]
        def _sm(v):
            return 12.0 - np.abs(v - ex_c[None, :]).sum(axis=-1)
        vals = (
            cfg.w_ml * _sm(kc_emb + r_np[base.ml_valid[0]] + rec_v)
            + cfg.w_pk * _sm(kc_emb + r_np[base.pk_valid[0]] + rec_v)
            + cfg.w_fr * _sm(kc_emb + r_np[base.frkc_valid[0]] + rec_v)
        )
        p_states = kc_emb + r_np[base.ml_valid[0]] + r_np[base.rel_prereq] + rec_v
        pq_k = (p_states[self.p_mat_np] * self.p_mask_np[:, :, None]).sum(axis=1)
        hop = _sm(pq_k)
        zpd_target = e_np[int(self.assets.valid_ability_lvl_local[0])] - r_np[REL_HAS_DIFF]
        s_zpd = float(12.0 - np.abs(zpd_target - ex_c).sum())
        has_parents = self.p_mask_np.sum(axis=1) > 0
        sc_np = full_score_item(
            vals, base.w_content[item_id], hop, s_zpd, has_parents,
            cfg.prereq_hop_weight, cfg.zpd_branch_weight, 0.45, 0.8,
        )
        self.assertAlmostEqual(sc_t, sc_np, places=5)


class TestEndToEndSmoke(unittest.TestCase):
    def test_2step_smoke_and_dry_run_cli(self):
        assets = load_innovation_assets()
        cfg = JointConfig(
            name="smoke_joint",
            rec_mode="old",
            use_denoised_covers=True,
            state_balance_mode="stratified_sqrt",
            laplacian_weight=0.015,
            lap_ml_scale=0.5,
            lap_pk_scale=1.5,
            lap_fr_scale=0.5,
            lap_kcfr_scale=1.0,
            lap_lvl_scale=1.0,
            use_coreq_edges=True,
            use_subset_edges=True,
            aux_struct_batch=32,
            aux_struct_weight=0.40,
            entity_lap_weight=0.03,
            entity_lap_batch=64,
            use_coreq_spectral=True,
            use_cog_peer_spectral=True,
            use_diff_anchors=True,
            zpd_branch_weight=0.05,
            agg_mode="softmin",
            conj_lambda=0.45,
            conj_tau=0.8,
            steps=2,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        e_np, r_np, meta = train_joint_gpu(assets, 42, cfg)
        self.assertTrue(np.isfinite(e_np).all())
        self.assertTrue(np.isfinite(r_np).all())
        pool_path = ROOT / "runs/kg_edu_baselines_20261124/inputs/pool_729.json"
        pool = np.asarray(json.loads(pool_path.read_text(encoding="utf-8")), dtype=np.int64)
        sc, diag = evaluate_valid_joint_gpu(assets, e_np, r_np, pool, cfg)
        self.assertEqual(sc.shape, (92, 729))
        self.assertTrue(np.isfinite(sc).all())
        self.assertEqual(diag["ml_out_q_corr_mean"], 0.0)
        self.assertGreater(diag["ml_in_q_corr_mean"], -1.0)

        out = subprocess.check_output(
            [sys.executable, "-B", "tools/kg_ptkg_hypercog_joint/run_joint_confirm.py", "--dry-run"],
            cwd=str(ROOT),
            text=True,
        )
        self.assertIn("Joint_04_Joint_SharpL045", out)
        self.assertIn("verified 6 historical reference paths", out)


if __name__ == "__main__":
    unittest.main()
