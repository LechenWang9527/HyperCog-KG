"""Anti-cheat, exact 1563x306 Core_Bal035 parity, graph pruning, and smoke tests."""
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

from tools.kg_clean_ptkg.clean_ptkg import (
    CleanPTKGConfig,
    evaluate_valid_clean_ptkg_gpu,
    train_clean_ptkg_gpu,
)
from tools.kg_core_upgrade.model import (
    ArmConfig,
    _build_prereq_parent_matrix,
    score_items_q_grounded_torch,
    train_arm_gpu,
)
from tools.kg_graph_innovation.kg_builder import load_innovation_assets


class TestIsolation(unittest.TestCase):
    def test_ast_isolation(self):
        src = (ROOT / "tools/kg_clean_ptkg/clean_ptkg.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = (
            "evaluate", "cogeer_acc", "po_seen", "heldout",
            "held_out", "audit_posthoc", "rec_supervision_probe", "run_confirm",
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
        code = "import sys, tools.kg_clean_ptkg.clean_ptkg; print('\\n'.join(sorted(sys.modules)))"
        out = subprocess.check_output([sys.executable, "-B", "-c", code], cwd=str(ROOT), text=True)
        loaded = set(out.splitlines())
        for bad in (
            "tools.embedding_upgrade.evaluate",
            "tools.cogeer_acc.cogeer_acc",
            "tools.rec_supervision_probe.data",
            "tools.kg_core_architecture_ab.audit_posthoc",
        ):
            self.assertNotIn(bad, loaded)

    def test_runtime_io_guard(self):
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
            cfg = CleanPTKGConfig(
                name="io_clean", use_denoised_covers=True, state_balance_mode="stratified_sqrt",
                laplacian_weight=0.015, entity_lap_weight=0.03, use_coreq_spectral=True,
                steps=1, device="cpu",
            )
            train_clean_ptkg_gpu(assets, 42, cfg)


class TestExact1563CoreParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_innovation_assets()

    def test_exact_2step_parity_with_corebal035_and_compact_shape(self):
        ref_cfg = ArmConfig(
            name="ref_core", rec_teacher="old", use_covers_edges=True, use_prereq_edges=True,
            query_mode="q_content", forgetting_mode="per_kc_frkc",
            w_ml=1.0, w_pk=0.35, w_fr=0.35, use_prereq_hop=True, prereq_hop_weight=0.20,
            steps=2, align_num_negs=8, struct_batch=64, device="cpu",
        )
        new_cfg = CleanPTKGConfig(name="clean_core", steps=2, device="cpu")
        e_ref, r_ref, _ = train_arm_gpu(self.assets.base, 42, ref_cfg)
        e_new, r_new, _ = train_clean_ptkg_gpu(self.assets, 42, new_cfg)
        self.assertEqual(e_new.shape, (1563, 1000))
        self.assertEqual(r_new.shape, (306, 1000))
        self.assertLessEqual(float(np.max(np.abs(e_ref - e_new))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(r_ref - r_new))), 1e-6)


class TestGraphInvariantsAndSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_innovation_assets()

    def test_denoised_covers_and_spectral_endpoints_clean(self):
        a = self.assets
        self.assertEqual(len(a.base.covers_triples), 10642)
        self.assertEqual(len(a.base.covers_triples) - len(a.denoised_covers_triples), 692)
        self.assertEqual(len(a.denoised_covers_triples), 9950)
        n_base = len(a.base.entity_rows)
        self.assertEqual(n_base, 1563)
        self.assertTrue((a.coreq_triples[:, [0, 2]] < n_base).all())
        self.assertTrue((a.cog_peer_triples[:, [0, 2]] < n_base).all())

    def test_out_q_dead_edge_zero_and_2step_smoke(self):
        base = self.assets.base
        cfg = CleanPTKGConfig(
            name="smoke_clean", use_denoised_covers=True, state_balance_mode="stratified_sqrt",
            laplacian_weight=0.015, entity_lap_weight=0.03,
            use_coreq_spectral=True, use_cog_peer_spectral=True,
            steps=2, device="cuda" if torch.cuda.is_available() else "cpu",
        )
        e_np, r_np, meta = train_clean_ptkg_gpu(self.assets, 42, cfg)
        self.assertEqual(e_np.shape, (1563, 1000))
        self.assertEqual(r_np.shape, (306, 1000))
        self.assertTrue(np.isfinite(e_np).all())
        self.assertTrue(np.isfinite(r_np).all())
        self.assertIsNotNone(meta["mean_lap_loss"])
        self.assertIsNotNone(meta["mean_spec_loss"])

        pool = np.asarray(json.loads((ROOT / "runs/kg_edu_baselines_20261124/inputs/pool_729.json").read_text(encoding="utf-8")), dtype=np.int64)
        sc, diag = evaluate_valid_clean_ptkg_gpu(self.assets, e_np, r_np, pool, cfg)
        self.assertEqual(sc.shape, (92, 729))
        self.assertTrue(np.isfinite(sc).all())
        self.assertEqual(diag["ml_out_q_corr_mean"], 0.0)

        out = subprocess.check_output(
            [sys.executable, "-B", "tools/kg_clean_ptkg/run_clean_confirm.py", "--dry-run"],
            cwd=str(ROOT), text=True,
        )
        self.assertIn("Clean_03_PurePTKG_CoreqPeer", out)
        self.assertIn("verified 6 reference valid.npz paths", out)


if __name__ == "__main__":
    unittest.main()
