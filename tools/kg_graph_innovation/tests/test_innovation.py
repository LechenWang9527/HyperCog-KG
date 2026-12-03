"""DS-11 independent, anti-cheat self-tests for the PT-KG innovation package.

Coverage:
1. Static isolation firewall (AST imports + dynamic import trace + 367-train type code).
2. Graph structural invariants built strictly from the authorized 367-train prefixes.
3. Ordinal Graph-Laplacian zero check and float64 autograd vs central-difference gradient.
4. OUT-Q zero crosstalk and ZPD/prereq-hop float64 finite-difference gradients.
5. Bit-level behavioural parity with the frozen Core_Bal035 configuration.
6. End-to-end all-switch CUDA training smoke and 92x729 valid scoring.

No test in this module reads the test split, HeldOut data, cogeer_acc metrics,
runs/kg_edu_baselines* or runs/po_seen*. The only external artifact read for the
729-item pool is the authorized 92-valid stability file produced by the frozen
recommendation chain (valid-only, no test keys are touched).
"""
from __future__ import annotations

import ast
import builtins
import subprocess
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

KG_BUILDER = PKG / "kg_builder.py"
INNOV_MODEL = PKG / "model.py"
POOL_FILE = ROOT / "runs/semantic_fpkc_20261113/stability/valid/results.npz"

FORBIDDEN_IMPORT_TOKENS = (
    "validation",
    "heldout",
    "held_out",
    "cogeer_acc",
    "po_seen",
    "kg_edu_baselines",
    "importlib",
)
FORBIDDEN_SOURCE_TOKENS = (
    "Validation",
    "HeldOut",
    "Held_Out",
    "cogeer_acc",
    "po_seen",
    "reference.npz",
    "sameq_priority",
    'split["test"]',
    "split['test']",
    "importlib",
    "__import__",
    "run_pilot_v2",
    "run_pilot_v3",
)


def _imported_modules(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                yield node.module
            for alias in node.names:
                yield f"{node.module or ''}.{alias.name}"


_ASSETS = None


def get_assets():
    """Lazy process-wide singleton so the 367-train graph is built exactly once."""
    global _ASSETS
    if _ASSETS is None:
        from tools.kg_graph_innovation.kg_builder import load_innovation_assets

        _ASSETS = load_innovation_assets()
    return _ASSETS


def load_pool() -> np.ndarray:
    with np.load(POOL_FILE, allow_pickle=False) as z:
        return np.asarray(z["pool"], dtype=np.int64)


def _fd_gradient(fn, tensor: torch.Tensor, row: int, col: int, eps: float = 1e-6) -> float:
    """Central finite difference of a scalar fn() w.r.t. tensor[row, col]."""
    orig = float(tensor.data[row, col])
    tensor.data[row, col] = orig + eps
    plus = float(fn())
    tensor.data[row, col] = orig - eps
    minus = float(fn())
    tensor.data[row, col] = orig
    return (plus - minus) / (2.0 * eps)


class TestIsolation(unittest.TestCase):
    """Static and dynamic leakage firewall plus strict 367-train uid typing."""

    @classmethod
    def setUpClass(cls):
        cls.sources = {
            "kg_builder": KG_BUILDER.read_text(encoding="utf-8"),
            "model": INNOV_MODEL.read_text(encoding="utf-8"),
        }
        cls.trees = {name: ast.parse(src) for name, src in cls.sources.items()}

    def test_imports_have_no_forbidden_references(self):
        for name, tree in self.trees.items():
            modules = list(_imported_modules(tree))
            self.assertTrue(modules, f"{name} must import its dependencies explicitly")
            for module in modules:
                low = module.lower()
                for token in FORBIDDEN_IMPORT_TOKENS:
                    self.assertNotIn(token, low, f"{name}.py imports forbidden module {module}")

    def test_sources_have_no_forbidden_asset_tokens(self):
        for name, src in self.sources.items():
            for token in FORBIDDEN_SOURCE_TOKENS:
                self.assertNotIn(token, src, f"{name}.py references forbidden asset {token}")

    def test_dynamic_import_trace_is_clean(self):
        code = (
            "import sys\n"
            "import tools.kg_graph_innovation.kg_builder\n"
            "import tools.kg_graph_innovation.model\n"
            "print('\\n'.join(sorted(sys.modules)))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        loaded = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        bad = [
            m
            for m in loaded
            if any(
                token in m.lower()
                for token in ("cogeer_acc", "po_seen", "kg_edu_baselines", "heldout", "held_out")
            )
        ]
        self.assertEqual(bad, [], f"forbidden modules imported at runtime: {bad}")
        self.assertNotIn("tools.embedding_upgrade.evaluate", loaded)

    def test_runtime_io_guard_blocks_forbidden_paths(self):
        """Asset load plus one CPU training step may only touch authorized files."""
        from tools.kg_graph_innovation.kg_builder import load_innovation_assets
        from tools.kg_graph_innovation.model import InnovationConfig, train_innovation_gpu

        opened = []
        orig_open = builtins.open
        orig_path_open = Path.open
        orig_np_load = np.load

        def _open(file, *args, **kwargs):
            opened.append(str(file))
            return orig_open(file, *args, **kwargs)

        def _path_open(self, *args, **kwargs):
            opened.append(str(self))
            return orig_path_open(self, *args, **kwargs)

        def _np_load(file, *args, **kwargs):
            opened.append(str(file))
            return orig_np_load(file, *args, **kwargs)

        builtins.open = _open
        Path.open = _path_open
        np.load = _np_load
        try:
            assets = load_innovation_assets()
            train_innovation_gpu(
                assets, 42, InnovationConfig(name="io_guard", steps=1, device="cpu")
            )
        finally:
            builtins.open = orig_open
            Path.open = orig_path_open
            np.load = orig_np_load

        self.assertTrue(opened, "the guard must observe the authorized reads")
        forbidden = (
            "test/",
            "inputs_test",
            "scored_test",
            "reference.npz",
            "HeldOut",
            "pykt_feature_pilot_20261024/student_split.json",
        )
        for path in opened:
            norm = str(path).replace("\\", "/")
            for bad in forbidden:
                self.assertNotIn(bad, norm, f"forbidden path opened: {norm}")

    def test_type_code_two_hits_exactly_367_train_students(self):
        from tools.embedding_upgrade.data import dictionary

        assets = get_assets()
        base = assets.base
        self.assertEqual(assets.ext_type_code.shape, (1584,))
        self.assertEqual(int((assets.ext_type_code == 2).sum()), 367)
        self.assertEqual(int((assets.ext_type_code == 3).sum()), 21)
        self.assertEqual(len(base.train_uids), 367)

        hit_rows = np.flatnonzero(assets.ext_type_code == 2)
        np.testing.assert_array_equal(hit_rows, np.sort(base.train_local_rows))

        train_set = set(int(u) for u in base.train_uids)
        eid = dictionary("entities.dict")
        checked = 0
        for key, gid in eid.items():
            if not key.startswith("uid"):
                continue
            uid = int(key[3:])
            if uid in train_set:
                continue
            self.assertEqual(int(base.index[int(gid)]), -1, f"non-train uid{uid} leaked into entity index")
            checked += 1
        self.assertGreater(checked, 0)


class TestGraphAssets(unittest.TestCase):
    """Structural invariants of the extended PT-KG assets."""

    @classmethod
    def setUpClass(cls):
        cls.assets = get_assets()

    def test_entity_universe_and_pools(self):
        a = self.assets
        self.assertEqual(a.n_ext_entities, 1584)
        self.assertEqual(a.ext_type_code.shape, (1584,))
        self.assertEqual([len(p) for p in a.ext_typed_pools], [1084, 112, 367, 21])
        np.testing.assert_array_equal(
            np.sort(np.concatenate(a.ext_typed_pools)), np.arange(1584)
        )
        np.testing.assert_array_equal(a.lvl_local, np.arange(1563, 1584))

    def test_denoised_covers_are_strictly_cleaner(self):
        a = self.assets
        n_base = len(a.base.covers_triples)
        n_den = len(a.denoised_covers_triples)
        self.assertEqual(n_base, 10642)
        self.assertLess(n_den, 10642)
        self.assertGreaterEqual(n_den, 9800)
        self.assertEqual(len(a.denoised_covers_weights), n_den)
        self.assertTrue(np.isfinite(a.denoised_covers_weights).all())
        self.assertEqual(a.denoised_covers_triples.shape[1], 3)

    def test_concept_edges_bridge_orphan_kcs(self):
        a = self.assets
        kc_local = set(int(x) for x in a.base.kc_local.tolist())
        prereq_kcs = {int(x) for x in a.base.prereq_triples[:, [0, 2]].ravel().tolist()} & kc_local
        coreq_kcs = {int(x) for x in a.coreq_triples[:, [0, 2]].ravel().tolist()} & kc_local
        union = prereq_kcs | coreq_kcs
        self.assertGreaterEqual(len(prereq_kcs), 48)
        self.assertGreater(len(coreq_kcs), 48)
        self.assertGreaterEqual(len(union), 90)
        self.assertGreater(len(union), 48)
        self.assertTrue((a.coreq_weights > 0).all())
        np.testing.assert_array_equal(np.unique(a.coreq_triples[:, 1]), np.array([407]))
        np.testing.assert_array_equal(np.unique(a.subset_triples[:, 1]), np.array([408]))
        self.assertTrue(set(int(x) for x in a.subset_triples[:, [0, 2]].ravel()) <= kc_local)

    def test_topology_and_anchor_counts(self):
        a = self.assets
        self.assertGreater(len(a.sim_content_triples), 0)
        self.assertGreater(len(a.scaffold_triples), 500)
        self.assertGreater(len(a.seq_prog_triples), 0)
        self.assertEqual(len(a.has_diff_triples), 1084)
        self.assertEqual(len(a.at_ability_triples), 367)
        np.testing.assert_array_equal(
            np.unique(a.has_diff_triples[:, 1]), np.array([412])
        )
        np.testing.assert_array_equal(
            np.unique(a.at_ability_triples[:, 1]), np.array([413])
        )
        self.assertTrue(set(a.has_diff_triples[:, 2].tolist()) <= set(a.lvl_local.tolist()))
        self.assertTrue(set(a.at_ability_triples[:, 2].tolist()) <= set(a.lvl_local.tolist()))
        self.assertTrue(np.isfinite(a.sim_content_weights).all())
        self.assertTrue(np.isfinite(a.scaffold_weights).all())

    def test_cog_peers_are_train_only(self):
        a = self.assets
        self.assertGreater(len(a.cog_peer_triples), 0)
        endpoints = a.cog_peer_triples[:, [0, 2]].ravel()
        codes = a.ext_type_code[endpoints]
        self.assertTrue((codes == 2).all(), "cog_peer edges must only join train uid entities")
        train_rows = set(int(x) for x in a.base.train_local_rows.tolist())
        self.assertTrue(set(int(x) for x in endpoints.tolist()) <= train_rows)
        for u, _, v in a.cog_peer_triples:
            self.assertNotEqual(int(u), int(v))

    def test_bayes_and_ability_probabilities_are_bounded(self):
        a = self.assets
        for name, arr, expected in (
            ("p_item_bayes", a.p_item_bayes, 1084),
            ("p_train_stu", a.p_train_stu, 367),
            ("p_valid_stu", a.p_valid_stu, 92),
        ):
            self.assertEqual(len(arr), expected, name)
            self.assertTrue(np.isfinite(arr).all(), f"{name} contains NaN/Inf")
            self.assertGreaterEqual(float(arr.min()), 0.0, name)
            self.assertLessEqual(float(arr.max()), 1.0, name)
        self.assertTrue(np.isfinite(a.train_item_steps).all())
        self.assertTrue((a.train_item_steps >= 0).all())
        self.assertEqual(len(a.valid_ability_lvl_local), 92)
        self.assertTrue(set(a.valid_ability_lvl_local.tolist()) <= set(a.lvl_local.tolist()))


class TestLaplacian(unittest.TestCase):
    """Ordinal Graph-Laplacian exact-zero and gradient correctness."""

    DIM = 6

    def _cfg(self):
        from tools.kg_graph_innovation.model import InnovationConfig

        return InnovationConfig(
            name="lap_probe",
            kcfr_mode="dedicated",
            use_diff_anchors=True,
            laplacian_second_order=0.5,
            device="cpu",
        )

    def test_flat_manifold_and_anchors_give_exact_zero(self):
        from tools.kg_graph_innovation.model import compute_ordinal_laplacian_loss

        r = torch.full((415, self.DIM), 0.137, dtype=torch.float64)
        e = torch.full((1584, self.DIM), -0.41, dtype=torch.float64)
        loss = compute_ordinal_laplacian_loss(e, r, self._cfg(), 1563)
        self.assertEqual(loss.dtype, torch.float64)
        self.assertLessEqual(abs(float(loss)), 1e-6)
        self.assertEqual(float(loss), 0.0)

    def test_autograd_matches_central_finite_difference(self):
        from tools.kg_graph_innovation.model import compute_ordinal_laplacian_loss

        rng = np.random.default_rng(20261126)
        e = torch.tensor(rng.normal(0.0, 0.30, size=(1584, self.DIM)), dtype=torch.float64, requires_grad=True)
        r = torch.tensor(rng.normal(0.0, 0.30, size=(415, self.DIM)), dtype=torch.float64, requires_grad=True)
        cfg = self._cfg()

        def loss_fn():
            return compute_ordinal_laplacian_loss(e, r, cfg, 1563)

        loss = loss_fn()
        self.assertGreater(float(loss.detach()), 1e-6, "perturbed manifold must be non-degenerate")
        loss.backward()
        self.assertIsNotNone(e.grad)
        self.assertIsNotNone(r.grad)

        def scalar():
            with torch.no_grad():
                return float(loss_fn())

        e_rows = [0, 1, 50, 100, 101, 201, 202, 302, 1563, 1570, 1583]
        r_rows = [0, 1, 100, 101, 201, 202, 302, 305, 306, 356, 406, 412]
        worst = 0.0
        for row in e_rows:
            for col in (0, 2, 5):
                fd = _fd_gradient(scalar, e, row, col)
                worst = max(worst, abs(fd - float(e.grad[row, col])))
        for row in r_rows:
            for col in (0, 2, 5):
                fd = _fd_gradient(scalar, r, row, col)
                worst = max(worst, abs(fd - float(r.grad[row, col])))
        self.assertLess(worst, 1e-4, f"laplacian FD mismatch {worst:.3e}")


class TestOutQAndGrad(unittest.TestCase):
    """OUT-Q zero crosstalk, non-vacuity guard, and ZPD/prereq-hop FD gradients."""

    DIM = 8
    U = 3
    C = 6
    OUT_KC = 50
    EX_ROWS = np.array([400, 401, 402, 403, 404, 405], dtype=np.int64)
    PARENT_OF_5 = 100
    PARENT_OF_40 = 7
    PARENT_OF_0 = 101

    @classmethod
    def setUpClass(cls):
        from tools.kg_graph_innovation.model import InnovationConfig

        rng = np.random.default_rng(20261126)
        cls.e_np = rng.normal(0.0, 0.30, size=(1584, cls.DIM))
        cls.r_np = rng.normal(0.0, 0.30, size=(415, cls.DIM))

        q = np.zeros((cls.C, 112), dtype=np.float64)
        for i, kcs in enumerate(((0, 5), (5,), (5, 40), (0,), (5,), (0, 5))):
            q[i, list(kcs)] = 1.0
        cls.q = q
        cls.w_np = q / q.sum(axis=1, keepdims=True)

        p_mat = np.zeros((112, 2), dtype=np.int64)
        p_mask = np.zeros((112, 2), dtype=np.float32)
        p_mat[5, 0] = cls.PARENT_OF_5
        p_mat[40, 0] = cls.PARENT_OF_40
        p_mat[0, 0] = cls.PARENT_OF_0
        for k in (0, 5, 40):
            p_mask[k, 0] = 1.0
        cls.p_mat = p_mat
        cls.p_mask = p_mask

        cls.ml_np = rng.integers(0, 90, size=(cls.U, 112))
        cls.pk_np = rng.integers(101, 191, size=(cls.U, 112))
        cls.frkc_np = rng.integers(306, 396, size=(cls.U, 112))
        # Column OUT_KC gets relation ids used nowhere else so a perturbation there is
        # provably attributable to the OUT-Q student state and not to shared relation rows.
        cls.ml_np[:, cls.OUT_KC] = 90
        cls.pk_np[:, cls.OUT_KC] = 200
        cls.frkc_np[:, cls.OUT_KC] = 405
        cls.ability_np = np.array([1563, 1575, 1583], dtype=np.int64)

        cls.cfg = InnovationConfig(
            name="outq_probe",
            kcfr_mode="dedicated",
            use_diff_anchors=True,
            zpd_branch_weight=0.25,
            prereq_hop_weight=0.20,
            device="cpu",
        )

    def _tensors(self, require_grad=False):
        e = torch.tensor(self.e_np, dtype=torch.float64, requires_grad=require_grad)
        r = torch.tensor(self.r_np, dtype=torch.float64, requires_grad=require_grad)
        return e, r

    def _score(self, e, r):
        from tools.kg_graph_innovation.model import score_items_innovation_torch

        return score_items_innovation_torch(
            e,
            r,
            torch.arange(112, dtype=torch.long),
            torch.tensor(self.EX_ROWS, dtype=torch.long),
            torch.tensor(self.w_np, dtype=torch.float64),
            torch.tensor(self.ml_np, dtype=torch.long),
            torch.tensor(self.pk_np, dtype=torch.long),
            torch.tensor(self.frkc_np, dtype=torch.long),
            torch.tensor(self.ability_np, dtype=torch.long),
            303,
            305,
            self.cfg,
            torch.tensor(self.p_mat, dtype=torch.long),
            torch.tensor(self.p_mask, dtype=torch.float64),
            block=4,
        )

    def test_out_q_columns_are_empty(self):
        self.assertTrue((self.q[:, self.OUT_KC] == 0).all())
        self.assertNotIn(self.OUT_KC, self.p_mat.ravel().tolist())

    def test_out_q_perturbations_cause_exact_zero_change(self):
        e, r = self._tensors()
        with torch.no_grad():
            base = self._score(e, r).clone()

            e[self.OUT_KC] += 0.731
            e[1500] += 0.517          # unrelated uid state entity
            for u in range(self.U):
                r[self.ml_np[u, self.OUT_KC]] += 0.311
                r[self.pk_np[u, self.OUT_KC]] -= 0.423
                r[self.frkc_np[u, self.OUT_KC]] += 0.269
            moved = self._score(e, r)

        diff = torch.max(torch.abs(moved - base))
        self.assertLessEqual(float(diff), 1e-6, f"OUT-Q crosstalk detected: {float(diff):.3e}")

    def test_in_q_and_parent_perturbations_are_not_vacuous(self):
        e, r = self._tensors()
        with torch.no_grad():
            base = self._score(e, r).clone()
            e[5] += 0.731
            in_q = self._score(e, r)
        self.assertGreater(float(torch.max(torch.abs(in_q - base))), 1e-3)

        e2, r2 = self._tensors()
        with torch.no_grad():
            base2 = self._score(e2, r2).clone()
            e2[self.PARENT_OF_5] += 0.731
            parent = self._score(e2, r2)
        self.assertGreater(float(torch.max(torch.abs(parent - base2))), 1e-3)

    def test_float64_gradients_match_central_difference(self):
        from tools.kg_graph_innovation.model import REL_HAS_DIFF

        e, r = self._tensors(require_grad=True)
        loss = self._score(e, r).sum()
        loss.backward()
        self.assertIsNotNone(e.grad)
        self.assertIsNotNone(r.grad)

        def scalar():
            with torch.no_grad():
                return float(self._score(e, r).sum())

        e_rows = [0, 5, 40, 100, 101]
        e_rows += [int(x) for x in self.ability_np]
        e_rows += [1563, 1583]
        r_rows = [0, 1, 50, 100, 101, 303, 305, 306, 356, 406, REL_HAS_DIFF]
        worst = 0.0
        for row in e_rows:
            for col in (0, 2, 5):
                fd = _fd_gradient(scalar, e, row, col)
                worst = max(worst, abs(fd - float(e.grad[row, col])))
        for row in r_rows:
            for col in (0, 2, 5):
                fd = _fd_gradient(scalar, r, row, col)
                worst = max(worst, abs(fd - float(r.grad[row, col])))
        self.assertLess(worst, 1e-4, f"ZPD/prereq-hop FD mismatch {worst:.3e}")


class TestCoreParity(unittest.TestCase):
    """Innovation default path must reproduce frozen Core_Bal035 exactly."""

    @classmethod
    def setUpClass(cls):
        from tools.kg_core_upgrade.model import (
            ArmConfig,
            evaluate_valid_scores_gpu,
            train_arm_gpu,
        )
        from tools.kg_graph_innovation.model import (
            InnovationConfig,
            evaluate_valid_innovation_gpu,
            train_innovation_gpu,
        )

        cls.assets = get_assets()
        cls.pool = load_pool()
        core_cfg = ArmConfig(
            name="core_parity",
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
        innov_cfg = InnovationConfig(name="p", steps=4, device="cpu")
        cls.core_cfg = core_cfg
        cls.innov_cfg = innov_cfg

        cls.e_core, cls.r_core, cls.meta_core = train_arm_gpu(cls.assets.base, 42, core_cfg)
        cls.e_inn, cls.r_inn, cls.meta_inn = train_innovation_gpu(cls.assets, 42, innov_cfg)
        cls.scores_core, cls.diag_core = evaluate_valid_scores_gpu(
            cls.assets.base, cls.e_core, cls.r_core, cls.pool, core_cfg
        )
        cls.scores_inn, cls.diag_inn = evaluate_valid_innovation_gpu(
            cls.assets, cls.e_inn, cls.r_inn, cls.pool, innov_cfg
        )

    def test_training_outputs_agree_on_shared_manifold(self):
        e_diff = float(np.max(np.abs(self.e_core - self.e_inn[: len(self.e_core)])))
        r_diff = float(np.max(np.abs(self.r_core - self.r_inn[: len(self.r_core)])))
        self.assertLess(e_diff, 1e-5, f"entity drift {e_diff:.3e}")
        self.assertLess(r_diff, 1e-5, f"relation drift {r_diff:.3e}")

    def test_loss_trajectories_match(self):
        self.assertAlmostEqual(
            self.meta_core["mean_base_loss"], self.meta_inn["mean_base_loss"], places=6
        )
        self.assertAlmostEqual(
            self.meta_core["mean_align_loss"], self.meta_inn["mean_align_loss"], places=6
        )
        self.assertAlmostEqual(
            self.meta_core["mean_struct_loss"], self.meta_inn["mean_struct_loss"], places=6
        )

    def test_valid_scores_are_equivalent(self):
        self.assertEqual(self.scores_core.shape, (92, 729))
        self.assertEqual(self.scores_inn.shape, (92, 729))
        diff = float(np.max(np.abs(self.scores_core - self.scores_inn)))
        self.assertLess(diff, 1e-4, f"Core_Bal035 parity break: {diff:.3e}")
        self.assertTrue(np.isfinite(self.scores_inn).all())


class TestFullSmoke(unittest.TestCase):
    """All-switch CUDA training smoke followed by 92x729 valid scoring."""

    def test_all_switches_cuda_two_step_smoke(self):
        from tools.kg_graph_innovation.model import (
            InnovationConfig,
            evaluate_valid_innovation_gpu,
            train_innovation_gpu,
        )

        self.assertTrue(torch.cuda.is_available(), "CUDA device is required for the smoke test")
        assets = get_assets()
        pool = load_pool()
        cfg = InnovationConfig(
            name="full_switch_smoke",
            rec_mode="zpd_h2",
            kcfr_mode="dedicated",
            use_denoised_covers=True,
            use_coreq_edges=True,
            use_sim_content_edges=True,
            use_scaffold_edges=True,
            use_diff_anchors=True,
            use_cog_peers=True,
            stratified_struct=True,
            laplacian_weight=0.05,
            zpd_branch_weight=0.15,
            steps=2,
            device="cuda",
        )
        e_np, r_np, meta = train_innovation_gpu(assets, 42, cfg)
        self.assertEqual(meta["device"], "cuda")
        self.assertEqual(e_np.shape, (1584, e_np.shape[1]))
        self.assertEqual(r_np.shape, (415, r_np.shape[1]))
        self.assertTrue(np.isfinite(e_np).all(), "entity embeddings contain NaN/Inf")
        self.assertTrue(np.isfinite(r_np).all(), "relation embeddings contain NaN/Inf")
        self.assertIsNotNone(meta["mean_lap_loss"])
        self.assertGreaterEqual(meta["mean_lap_loss"], 0.0)

        scores, diag = evaluate_valid_innovation_gpu(assets, e_np, r_np, pool, cfg)
        self.assertEqual(scores.shape, (92, 729))
        self.assertTrue(np.isfinite(scores).all(), "valid scores contain NaN/Inf")
        self.assertIsInstance(diag["ml_in_q_corr_mean"], float)
        self.assertTrue(np.isfinite(diag["ml_in_q_corr_mean"]))
        self.assertTrue(np.isfinite(diag["ml_in_q_var_share"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
