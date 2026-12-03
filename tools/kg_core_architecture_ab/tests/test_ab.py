"""Isolation, Core_Bal035 parity, gradient and counterfactual tests for the A/B package."""
from __future__ import annotations

import ast
import builtins
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.kg_core_architecture_ab import cogbox, cogfunc, hypercog
from tools.kg_core_architecture_ab.common import (
    ABAssets,
    in_q_attribution_metrics,
    load_ab_assets,
)
from tools.embedding_upgrade.data import model_arrays
from tools.kg_core_upgrade.model import (
    ArmConfig,
    _build_prereq_parent_matrix,
    evaluate_valid_scores_gpu,
    score_items_q_grounded_torch,
    train_arm_gpu,
)

PACKAGE_DIR = Path(__file__).resolve().parents[1]
MODEL_FILES = ("common.py", "cogbox.py", "cogfunc.py", "hypercog.py")
ASSETS: ABAssets | None = None
_ORIG_NUM_THREADS: int | None = None


def setUpModule() -> None:  # noqa: N802 - unittest hook
    global ASSETS, _ORIG_NUM_THREADS
    # Deterministic CPU reductions: the parity tests compare two runs of the
    # frozen trainer bit for bit.
    _ORIG_NUM_THREADS = torch.get_num_threads()
    torch.set_num_threads(1)
    ASSETS = load_ab_assets()


def tearDownModule() -> None:  # noqa: N802 - unittest hook
    if _ORIG_NUM_THREADS is not None:
        torch.set_num_threads(_ORIG_NUM_THREADS)


def _assets() -> ABAssets:
    assert ASSETS is not None
    return ASSETS


def _small_pool_arrays(assets: ABAssets, n_items: int = 16):
    base = assets.base
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    return {
        "pool": np.arange(n_items),
        "kc_local_t": torch.tensor(base.kc_local, dtype=torch.long),
        "p_mat_t": torch.tensor(p_mat_np, dtype=torch.long),
        "p_mask_t": torch.tensor(p_mask_np, dtype=torch.float32),
    }


# ---------------------------------------------------------------------------
# 1. Isolation
# ---------------------------------------------------------------------------


class TestIsolation(unittest.TestCase):
    FORBIDDEN_MODULES = (
        "tools.embedding_upgrade.evaluate",
        "tools.kg_core_upgrade.run_pilot",
        "tools.kg_core_upgrade.run_confirm_3seed",
        "tools.kg_edu_baselines",
        "importlib",
    )
    FORBIDDEN_NAMES = (
        "Validation",
        "HeldOut",
        "sameq_priority",
        "J_seen",
        "raw_kge_picks",
        "kge_plus_sameq_picks",
        "summarize_metrics",
        "importlib",
        "__import__",
        "run_pilot_v2",
        "run_pilot_v3",
        "inputs_test",
        "scored_test",
        "test_run",
    )
    FORBIDDEN_TEXT = (
        "reference.npz",
        "HeldOut",
        "sameq_priority",
        "J_seen",
        "importlib",
        "__import__",
        "run_pilot_v2",
        "run_pilot_v3",
        "inputs_test",
        "scored_test",
        "test_run.lock",
    )

    def test_static_ast_isolation(self) -> None:
        for name in MODEL_FILES:
            path = PACKAGE_DIR / name
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in self.FORBIDDEN_MODULES:
                            self.assertFalse(
                                alias.name == bad or alias.name.startswith(bad + "."),
                                f"{name} imports forbidden module {alias.name}",
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in self.FORBIDDEN_MODULES:
                        self.assertFalse(
                            mod == bad or mod.startswith(bad + "."),
                            f"{name} imports from forbidden module {mod}",
                        )
                    self.assertFalse(mod.endswith(".evaluate"), f"{name} imports the evaluate module")
                    for alias in node.names:
                        self.assertNotIn(alias.name, self.FORBIDDEN_NAMES, f"{name} imports {alias.name}")
                elif isinstance(node, ast.Name):
                    self.assertNotIn(node.id, self.FORBIDDEN_NAMES, f"{name} references {node.id}")
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, self.FORBIDDEN_NAMES, f"{name} references .{node.attr}")
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for bad in self.FORBIDDEN_TEXT:
                        self.assertNotIn(bad, node.value, f"{name} contains literal {bad}")

            # No "split['test']" style access anywhere.
            for node in ast.walk(tree):
                if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                    self.assertNotEqual(node.slice.value, "test", f"{name} subscripts a test split")

    def test_dynamic_import_surface(self) -> None:
        code = (
            "import sys;"
            "import tools.kg_core_architecture_ab.cogbox;"
            "import tools.kg_core_architecture_ab.cogfunc;"
            "import tools.kg_core_architecture_ab.hypercog;"
            "import json;"
            "print(json.dumps(sorted(m for m in sys.modules if 'evaluate' in m or 'run_pilot' in m"
            " or 'run_confirm' in m or 'kg_edu_baselines' in m)))"
        )
        probe = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        loaded = probe.stdout.strip().splitlines()[-1]
        self.assertEqual(loaded, "[]", f"model import pulled in evaluation modules: {loaded}")

        for mod in (cogbox, cogfunc, hypercog):
            for attr in self.FORBIDDEN_NAMES:
                self.assertFalse(hasattr(mod, attr), f"{mod.__name__} exposes {attr}")

    def test_only_authorized_arrays_are_touched(self) -> None:
        assets = _assets()
        self.assertEqual(len(assets.train_uids), 367)
        self.assertEqual(len(assets.valid_uids), 92)
        self.assertEqual(assets.train_frkc_cont.shape, (367, 112))
        self.assertEqual(assets.valid_frkc_cont.shape, (92, 112))
        self.assertEqual(assets.base.state_triples.shape[0], 480036)

    def test_runtime_io_guard_blocks_forbidden_paths(self) -> None:
        """Every file opened during asset load and one CPU step stays authorized."""
        assets = _assets()
        opened: list[str] = []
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
            fresh = load_ab_assets()
            cogbox.train_cogbox_gpu(
                fresh, 42,
                cogbox.CogBoxConfig(name="io_guard_box", steps=1, align_num_negs=4, device="cpu"),
            )
            cogfunc.train_cogfunc_gpu(
                fresh, 42,
                cogfunc.CogFuncConfig(
                    name="io_guard_func", func_mode="discrete", steps=1,
                    align_num_negs=4, device="cpu",
                ),
            )
            hypercog.train_hypercog_gpu(
                fresh, 42,
                hypercog.HyperCogConfig(
                    name="io_guard_hyper", agg_mode="softmin", conj_lambda=0.30,
                    steps=1, align_num_negs=4, device="cpu",
                ),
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

    def test_official_split_partition_integrity(self) -> None:
        split_path = ROOT / "runs/pkc_step_set_20261029/student_split.json"
        payload = json.loads(split_path.read_text(encoding="utf-8-sig"))
        train = set(int(u) for u in payload["train"])
        valid = set(int(u) for u in payload["valid"])
        test = set(int(u) for u in payload["test"])
        self.assertEqual(len(train), 367)
        self.assertEqual(len(valid), 92)
        self.assertEqual(len(test), 115)
        self.assertEqual(len(train & valid), 0)
        self.assertEqual(len(train & test), 0)
        self.assertEqual(len(valid & test), 0)
        self.assertEqual(train | valid | test, set(range(574)))


# ---------------------------------------------------------------------------
# 2. Exact Core_Bal035 parity
# ---------------------------------------------------------------------------


class TestCoreParity(unittest.TestCase):
    """box_mode='none' and func_mode='discrete' must reproduce Core_Bal035 exactly."""

    STEPS = 4

    @classmethod
    def setUpClass(cls) -> None:
        cls.assets = _assets()
        cls.arrays = _small_pool_arrays(cls.assets)
        cls.core_cfg = ArmConfig(
            name="Core_Bal035",
            rec_teacher="old",
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            w_ml=1.0,
            w_pk=0.35,
            w_fr=0.35,
            use_prereq_hop=True,
            prereq_hop_weight=0.20,
            steps=cls.STEPS,
            align_num_negs=4,
            struct_batch=64,
            device="cpu",
        )
        e_core, r_core, cls.core_meta = train_arm_gpu(cls.assets.base, 42, cls.core_cfg)
        cls.core_ckpt = {"entity": e_core, "relation": r_core}
        cls.core_scores, cls.core_diag = evaluate_valid_scores_gpu(
            cls.assets.base, e_core, r_core, cls.arrays["pool"], cls.core_cfg
        )

    def test_box_none_matches_core(self) -> None:
        """box_mode='none' must delegate end-to-end to the frozen train_arm_gpu."""
        cfg = cogbox.CogBoxConfig(
            name="AB_00_CoreBal035_Baseline",
            box_mode="none",
            steps=self.STEPS,
            align_num_negs=4,
            device="cpu",
        )
        ckpt, meta = cogbox.train_cogbox_gpu(self.assets, 42, cfg)
        np.testing.assert_array_equal(ckpt["entity"], self.core_ckpt["entity"])
        np.testing.assert_array_equal(ckpt["relation"], self.core_ckpt["relation"])
        self.assertAlmostEqual(meta["mean_base_loss"], self.core_meta["mean_base_loss"], places=12)
        self.assertAlmostEqual(meta["mean_align_loss"], self.core_meta["mean_align_loss"], places=12)
        self.assertAlmostEqual(meta["mean_struct_loss"], self.core_meta["mean_struct_loss"], places=12)
        self.assertEqual(meta["delta_mean"], 0.0)
        self.assertEqual(meta["delta_std"], 0.0)
        self.assertEqual(meta["asym_gap_mean"], 0.0)

        scores, diag = cogbox.evaluate_cogbox_valid_gpu(self.assets, ckpt, self.arrays["pool"], cfg)
        np.testing.assert_allclose(scores, self.core_scores, atol=1e-5, rtol=0)
        self.assertAlmostEqual(diag["ml_in_q_corr_mean"], self.core_diag["ml_in_q_corr_mean"], places=10)
        self.assertEqual(diag["ml_out_q_corr_mean"], 0.0)

    def test_func_discrete_matches_core(self) -> None:
        """func_mode='discrete' must delegate end-to-end to the frozen train_arm_gpu."""
        cfg = cogfunc.CogFuncConfig(
            name="AB_10_CoreBal035_Discrete",
            func_mode="discrete",
            steps=self.STEPS,
            align_num_negs=4,
            device="cpu",
        )
        ckpt, meta = cogfunc.train_cogfunc_gpu(self.assets, 42, cfg)
        np.testing.assert_array_equal(ckpt["entity"], self.core_ckpt["entity"])
        np.testing.assert_array_equal(ckpt["relation"], self.core_ckpt["relation"])
        self.assertAlmostEqual(meta["mean_base_loss"], self.core_meta["mean_base_loss"], places=12)
        self.assertAlmostEqual(meta["mean_align_loss"], self.core_meta["mean_align_loss"], places=12)
        self.assertEqual(meta["n_state_params"], 303 * 1000)
        self.assertEqual(meta["gamma_rms"], 0.0)

        scores, diag = cogfunc.evaluate_cogfunc_valid_gpu(self.assets, ckpt, self.arrays["pool"], cfg)
        np.testing.assert_allclose(scores, self.core_scores, atol=1e-5, rtol=0)
        self.assertAlmostEqual(diag["ml_in_q_corr_mean"], self.core_diag["ml_in_q_corr_mean"], places=10)
        self.assertEqual(diag["ml_out_q_corr_mean"], 0.0)

    def test_hypercog_softmin_zero_lambda_2step_matches_core(self) -> None:
        """HyperCog's own loop at lambda=0 must trace train_arm_gpu for 2 CPU steps."""
        core_cfg = ArmConfig(
            name="hyper_zero_core",
            rec_teacher="old",
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            w_ml=1.0,
            w_pk=0.35,
            w_fr=0.35,
            use_prereq_hop=True,
            prereq_hop_weight=0.20,
            steps=2,
            align_num_negs=4,
            struct_batch=64,
            device="cpu",
        )
        e_core, r_core, _ = train_arm_gpu(self.assets.base, 42, core_cfg)
        cfg = hypercog.HyperCogConfig(
            name="hyper_zero_softmin",
            agg_mode="softmin",
            conj_lambda=0.0,
            steps=2,
            align_num_negs=4,
            device="cpu",
        )
        ckpt, _ = hypercog.train_hypercog_gpu(self.assets, 42, cfg)
        self.assertLess(float(np.abs(ckpt["entity"] - e_core).max()), 1e-5)
        self.assertLess(float(np.abs(ckpt["relation"] - r_core).max()), 1e-5)

        core_scores, _ = evaluate_valid_scores_gpu(
            self.assets.base, e_core, r_core, self.arrays["pool"], core_cfg
        )
        hyper_scores, _ = hypercog.evaluate_hypercog_valid_gpu(
            self.assets, ckpt, self.arrays["pool"], cfg
        )
        self.assertLess(float(np.abs(hyper_scores - core_scores).max()), 1e-4)

    def test_point_scoring_parity(self) -> None:
        """The shared cogbox scorers must agree with the frozen point scorer."""
        base = self.assets.base
        e = torch.tensor(self.core_ckpt["entity"], dtype=torch.float32)
        r = torch.tensor(self.core_ckpt["relation"], dtype=torch.float32)
        pool = self.arrays["pool"]
        cfg = cogbox.CogBoxConfig(name="parity", box_mode="none", device="cpu")
        core = score_items_q_grounded_torch(
            e, r, self.arrays["kc_local_t"], torch.tensor(base.ex_local[pool], dtype=torch.long),
            torch.tensor(base.w_content[pool], dtype=torch.float32),
            torch.tensor(base.ml_valid[:2], dtype=torch.long),
            torch.tensor(base.pk_valid[:2], dtype=torch.long),
            torch.tensor(base.fr_valid[:2][:, pool], dtype=torch.long),
            torch.tensor(base.frkc_valid[:2], dtype=torch.long),
            base.rel_rec, base.rel_prereq, self.core_cfg,
            self.arrays["p_mat_t"], self.arrays["p_mask_t"],
        )
        mine = cogbox.score_items_cogbox_torch(
            e, r, {}, self.arrays["kc_local_t"], torch.tensor(base.ex_local[pool], dtype=torch.long),
            torch.tensor(base.w_content[pool], dtype=torch.float32),
            torch.tensor(base.ml_valid[:2], dtype=torch.long),
            torch.tensor(base.pk_valid[:2], dtype=torch.long),
            torch.tensor(base.frkc_valid[:2], dtype=torch.long),
            base.rel_rec, base.rel_prereq, cfg,
            self.arrays["p_mat_t"], self.arrays["p_mask_t"],
        )
        np.testing.assert_allclose(mine.detach().numpy(), core.detach().numpy(), atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------
# 3. CogBox unit tests
# ---------------------------------------------------------------------------


class TestCogBoxUnits(unittest.TestCase):
    def test_radius_origin_and_gradient(self) -> None:
        rho = torch.zeros(5, 3, dtype=torch.float64, requires_grad=True)
        delta = cogbox.softplus_radius(rho, 0.004)
        np.testing.assert_allclose(delta.detach().numpy(), 0.004, atol=1e-12)
        grad = torch.autograd.grad(delta.sum(), rho)[0]
        np.testing.assert_allclose(grad.numpy(), 0.5 * 0.004 / np.log(2.0), atol=1e-12)

    def test_delta_to_zero_limits(self) -> None:
        torch.manual_seed(0)
        c1 = torch.randn(6, 7, dtype=torch.float64)
        c2 = torch.randn(6, 7, dtype=torch.float64)
        tiny = torch.full((6, 7), 1e-9, dtype=torch.float64)
        zeros = torch.zeros_like(tiny)
        alpha = 0.25
        l1 = (c1 - c2).abs().sum(dim=-1)
        sym = cogbox.box_distance(c1, zeros, tiny, c2, zeros, tiny, "sym_q2b", 0.0)
        asym = cogbox.box_distance(c1, tiny, tiny, c2, zeros, zeros, "asym_zpd_box", 0.0)
        asy_a = cogbox.box_distance(c1, tiny, tiny, c2, zeros, zeros, "asym_zpd_box", alpha)
        self.assertLess(float((sym - l1).abs().max()), 1e-7)
        self.assertLess(float((asym - l1).abs().max()), 1e-7)
        self.assertLess(float((asy_a - (1.0 + alpha) * l1).abs().max()), 1e-7)

    def test_asymmetric_containment(self) -> None:
        big_c = torch.zeros(1, 4, dtype=torch.float64)
        small_c = torch.zeros(1, 4, dtype=torch.float64)
        one = torch.ones(1, 4, dtype=torch.float64)
        tenth = torch.full((1, 4), 0.1, dtype=torch.float64)
        d_in = cogbox.box_distance(small_c, tenth, tenth, big_c, one, one, "asym_zpd_box", 0.0)
        d_out = cogbox.box_distance(big_c, one, one, small_c, tenth, tenth, "asym_zpd_box", 0.0)
        self.assertEqual(float(d_in), 0.0)
        self.assertGreater(float(d_out), 0.0)

    def test_asym_query_box_properties(self) -> None:
        torch.manual_seed(11)
        c1 = torch.randn(4, 5, dtype=torch.float64)
        c2 = torch.randn(4, 5, dtype=torch.float64)
        dl1 = torch.rand(4, 5, dtype=torch.float64) + 0.1
        dr1 = torch.rand(4, 5, dtype=torch.float64) + 0.1
        rad = torch.rand(4, 5, dtype=torch.float64) + 0.1
        alpha = 0.25

        # (i) symmetric widths make asym_query_box identical to sym_q2b.
        aq = cogbox.box_distance(c1, dl1, dr1, c2, rad, rad, "asym_query_box", alpha)
        sym = cogbox.box_distance(c1, dl1, dr1, c2, rad, rad, "sym_q2b", alpha)
        np.testing.assert_allclose(aq.numpy(), sym.numpy(), atol=1e-12, rtol=0)

        # (ii) the candidate radii are ignored: items stay point embeddings.
        zeros = torch.zeros_like(dl1)
        as_point = cogbox.box_distance(c1, zeros, zeros, c2, rad, rad, "asym_query_box", alpha)
        np.testing.assert_allclose(aq.numpy(), as_point.numpy(), atol=1e-12, rtol=0)

        # (iii) shrinking the query box recovers the L1 distance.
        tiny = torch.full((4, 5), 1e-9, dtype=torch.float64)
        l1 = (c1 - c2).abs().sum(dim=-1)
        d0 = cogbox.box_distance(c1, zeros, zeros, c2, tiny, tiny, "asym_query_box", alpha)
        self.assertLess(float((d0 - l1).abs().max()), 1e-7)

        # (iv) asymmetric spillover: only the violated side receives gradient.
        dr2 = (torch.rand(1, 5, dtype=torch.float64) + 0.1).requires_grad_(True)
        dl2 = (torch.rand(1, 5, dtype=torch.float64) + 0.1).requires_grad_(True)
        hi_c1 = c2.detach() + dr2.detach() + 1.0
        g_hi = torch.autograd.grad(
            cogbox.box_distance(hi_c1, zeros, zeros, c2, dl2, dr2, "asym_query_box", 0.0).sum(),
            [dl2, dr2],
        )
        self.assertTrue(bool((g_hi[1] < 0).all()))
        self.assertTrue(bool((g_hi[0] == 0).all()))

        lo_c1 = c2.detach() - dl2.detach() - 1.0
        g_lo = torch.autograd.grad(
            cogbox.box_distance(lo_c1, zeros, zeros, c2, dl2, dr2, "asym_query_box", 0.0).sum(),
            [dl2, dr2],
        )
        self.assertTrue(bool((g_lo[0] < 0).all()))
        self.assertTrue(bool((g_lo[1] == 0).all()))

    def test_box_distance_fd(self) -> None:
        torch.manual_seed(1)
        def build():
            c1 = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
            c2 = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
            dl1 = torch.rand(5, 6, dtype=torch.float64, requires_grad=True) + 0.1
            dr1 = torch.rand(5, 6, dtype=torch.float64, requires_grad=True) + 0.1
            dl2 = torch.rand(5, 6, dtype=torch.float64, requires_grad=True) + 0.1
            dr2 = torch.rand(5, 6, dtype=torch.float64, requires_grad=True) + 0.1
            return [c1, c2, dl1, dr1, dl2, dr2]

        for mode in ("sym_q2b", "asym_query_box", "asym_zpd_box"):
            tensors = build()
            f = lambda: cogbox.box_distance(*tensors, mode, 0.25).sum()
            grads = torch.autograd.grad(f(), tensors, allow_unused=True)
            analytic = [torch.zeros_like(t) if g is None else g for t, g in zip(tensors, grads)]
            for t_idx, t in enumerate(tensors):
                for flat_i in (0, 13):
                    idx = np.unravel_index(flat_i, t.shape)
                    eps = 1e-6
                    with torch.no_grad():
                        t[idx] += eps
                        up = float(f())
                        t[idx] -= 2 * eps
                        down = float(f())
                        t[idx] += eps
                    fd = (up - down) / (2 * eps)
                    self.assertAlmostEqual(fd, float(analytic[t_idx][idx]), delta=1e-4)

    def test_box_distance_outside_weight_fd(self) -> None:
        """Round-3 outside_weight must scale only the outside branch, smoothly."""
        torch.manual_seed(21)

        def build():
            c1 = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
            c2 = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
            dl2 = torch.rand(5, 6, dtype=torch.float64, requires_grad=True) + 0.1
            dr2 = torch.rand(5, 6, dtype=torch.float64, requires_grad=True) + 0.1
            return [c1, c2, dl2, dr2]

        tensors = build()
        zeros = torch.zeros(5, 6, dtype=torch.float64)

        def f() -> torch.Tensor:
            return cogbox.box_distance(
                tensors[0], zeros, zeros, tensors[1], tensors[2], tensors[3],
                "asym_query_box", 0.50, 1.25,
            ).sum()

        analytic = torch.autograd.grad(f(), tensors)
        for t_idx, t in enumerate(tensors):
            for flat_i in (0, 17):
                idx = np.unravel_index(flat_i, t.shape)
                eps = 1e-6
                with torch.no_grad():
                    t[idx] += eps
                    up = float(f())
                    t[idx] -= 2 * eps
                    down = float(f())
                    t[idx] += eps
                fd = (up - down) / (2 * eps)
                self.assertAlmostEqual(fd, float(analytic[t_idx][idx]), delta=1e-4)

    def test_score_fd(self) -> None:
        torch.manual_seed(2)
        n_ent, n_rel, dim, n_kc, n_item = 9, 4, 5, 3, 4
        e = torch.randn(n_ent, dim, dtype=torch.float64, requires_grad=True)
        r = torch.randn(n_rel, dim, dtype=torch.float64, requires_grad=True)
        rho_ent = torch.zeros(n_ent, dim, dtype=torch.float64, requires_grad=True)
        rho_rel = torch.zeros(n_rel, dim, dtype=torch.float64, requires_grad=True)
        params = {"rho_ent": rho_ent, "rho_rel_delta": rho_rel}
        kc_ids = torch.arange(n_kc)
        ex_ids = torch.arange(n_kc, n_kc + n_item)
        item_w = torch.full((n_item, n_kc), 1.0 / n_kc, dtype=torch.float64)
        ml_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        pk_ids = torch.tensor([[1, 1, 1]], dtype=torch.long)
        fr_ids = torch.tensor([[2, 2, 3]], dtype=torch.long)
        p_mat = torch.tensor([[0, 1], [1, 0], [2, 0]], dtype=torch.long)
        p_mask = torch.tensor([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        cfg = cogbox.CogBoxConfig(name="fd", box_mode="sym_q2b", prereq_hop_weight=0.2, device="cpu")

        def f():
            return cogbox.score_items_cogbox_torch(
                e, r, params, kc_ids, ex_ids, item_w, ml_ids, pk_ids, fr_ids,
                0, 1, cfg, p_mat, p_mask,
            ).sum()

        tensors = [e, rho_ent, rho_rel]
        analytic = torch.autograd.grad(f(), tensors)
        for t_idx, t in enumerate(tensors):
            for flat_i in (0, 7, 19):
                idx = np.unravel_index(flat_i, t.shape)
                eps = 1e-6
                with torch.no_grad():
                    t[idx] += eps
                    up = float(f())
                    t[idx] -= 2 * eps
                    down = float(f())
                    t[idx] += eps
                fd = (up - down) / (2 * eps)
                self.assertAlmostEqual(fd, float(analytic[t_idx][idx]), delta=1e-4)

    def test_score_fd_asym_query_box(self) -> None:
        torch.manual_seed(12)
        n_ent, n_rel, dim, n_kc, n_item = 9, 4, 5, 3, 4
        e = torch.randn(n_ent, dim, dtype=torch.float64, requires_grad=True)
        r = torch.randn(n_rel, dim, dtype=torch.float64, requires_grad=True)
        rho_ent_l = torch.zeros(n_ent, dim, dtype=torch.float64)
        rho_ent_r = torch.zeros(n_ent, dim, dtype=torch.float64)
        rho_rel_l = (torch.randn(n_rel, dim, dtype=torch.float64) * 0.5).requires_grad_(True)
        rho_rel_r = (torch.randn(n_rel, dim, dtype=torch.float64) * 0.5).requires_grad_(True)
        params = {
            "rho_ent_l": rho_ent_l,
            "rho_ent_r": rho_ent_r,
            "rho_rel_l": rho_rel_l,
            "rho_rel_r": rho_rel_r,
        }
        kc_ids = torch.arange(n_kc)
        ex_ids = torch.arange(n_kc, n_kc + n_item)
        item_w = torch.full((n_item, n_kc), 1.0 / n_kc, dtype=torch.float64)
        ml_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        pk_ids = torch.tensor([[1, 1, 1]], dtype=torch.long)
        fr_ids = torch.tensor([[2, 2, 3]], dtype=torch.long)
        p_mat = torch.tensor([[0, 1], [1, 0], [2, 0]], dtype=torch.long)
        p_mask = torch.tensor([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        cfg = cogbox.CogBoxConfig(
            name="fd_asym_query", box_mode="asym_query_box", prereq_hop_weight=0.2, device="cpu"
        )

        def f():
            return cogbox.score_items_cogbox_torch(
                e, r, params, kc_ids, ex_ids, item_w, ml_ids, pk_ids, fr_ids,
                0, 1, cfg, p_mat, p_mask,
            ).sum()

        tensors = [e, r, rho_rel_l, rho_rel_r]
        grads = torch.autograd.grad(f(), tensors, allow_unused=True)
        analytic = [torch.zeros_like(t) if g is None else g for t, g in zip(tensors, grads)]
        for t_idx, t in enumerate(tensors):
            for flat_i in (0, 7, 19):
                idx = np.unravel_index(flat_i, t.shape)
                eps = 1e-6
                with torch.no_grad():
                    t[idx] += eps
                    up = float(f())
                    t[idx] -= 2 * eps
                    down = float(f())
                    t[idx] += eps
                fd = (up - down) / (2 * eps)
                self.assertAlmostEqual(fd, float(analytic[t_idx][idx]), delta=1e-4)

    def test_outside_weight_end_to_end_in_scorer(self) -> None:
        """outside_weight must scale exactly the outside branch of the full scorer."""
        dim = 5
        n_kc, n_rel = 3, 4
        e = torch.zeros(4, dim, dtype=torch.float64)
        e[3] = 10.0
        r = torch.zeros(n_rel, dim, dtype=torch.float64)
        params = {
            "rho_ent_l": torch.zeros(n_kc, dim, dtype=torch.float64),
            "rho_ent_r": torch.zeros(n_kc, dim, dtype=torch.float64),
            "rho_rel_l": torch.zeros(n_rel, dim, dtype=torch.float64),
            "rho_rel_r": torch.zeros(n_rel, dim, dtype=torch.float64),
        }
        kc_ids = torch.arange(n_kc)
        ex_ids = torch.tensor([3], dtype=torch.long)
        item_w = torch.full((1, n_kc), 1.0 / n_kc, dtype=torch.float64)
        ml_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        pk_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        fr_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        p_mat = torch.zeros((n_kc, 1), dtype=torch.long)
        p_mask = torch.zeros((n_kc, 1), dtype=torch.float64)

        def score(outside_weight: float, item_emb: torch.Tensor) -> torch.Tensor:
            cfg = cogbox.CogBoxConfig(
                name=f"outside_{outside_weight}", box_mode="asym_query_box",
                alpha_in=0.25, outside_weight=outside_weight,
                prereq_hop_weight=0.0, device="cpu",
            )
            return cogbox.score_items_cogbox_torch(
                item_emb, r, params, kc_ids, ex_ids, item_w, ml_ids, pk_ids, fr_ids,
                0, 1, cfg, p_mat, p_mask,
            )

        s1 = float(score(1.0, e)[0, 0])
        s2 = float(score(2.0, e)[0, 0])
        radius = float(cogbox.softplus_radius(torch.zeros(1, dtype=torch.float64), 0.004)[0])
        d_out = dim * (10.0 - radius)
        d_in = dim * radius
        unit = 12.0 - (d_out + 0.25 * d_in)
        expected1 = (1.0 + 0.35 + 0.35) * unit
        np.testing.assert_allclose(s1, expected1, atol=1e-10, rtol=0)
        np.testing.assert_allclose(s2 - s1, -(1.0 + 0.35 + 0.35) * d_out, atol=1e-10, rtol=0)

        e_grad = e.clone().requires_grad_(True)
        out = score(1.25, e_grad).sum()
        analytic = torch.autograd.grad(out, e_grad)[0]
        for col in (0, 2, 4):
            eps = 1e-6
            with torch.no_grad():
                e_grad[3, col] += eps
                up = float(score(1.25, e_grad).sum())
                e_grad[3, col] -= 2 * eps
                down = float(score(1.25, e_grad).sum())
                e_grad[3, col] += eps
            fd = (up - down) / (2 * eps)
            self.assertAlmostEqual(fd, float(analytic[3, col]), delta=1e-6)

    def test_out_q_strict_zero(self) -> None:
        torch.manual_seed(3)
        dim, n_kc, n_item = 5, 4, 3
        item_c = torch.randn(n_item, dim, dtype=torch.float64)
        zeros = torch.zeros(n_item, dim, dtype=torch.float64)
        w = torch.zeros(n_item, n_kc, dtype=torch.float64)
        w[:, 0] = 1.0
        w[:, 2] = 0.0
        centre = torch.randn(1, n_kc, dim, dtype=torch.float64)
        rad = torch.full((1, n_kc, dim), 0.2, dtype=torch.float64)
        cfg = cogbox.CogBoxConfig(name="outq", box_mode="sym_q2b", prereq_hop_weight=0.0, device="cpu")
        branch = {"ml": (centre, rad, rad), "pk": (centre, rad, rad), "fr": (centre, rad, rad)}
        base_total, _ = cogbox._score_pairs(item_c, zeros, zeros, w, branch, None, None, cfg)

        perturbed = centre.clone()
        perturbed[0, 3, :] += 1e3
        branch2 = {"ml": (perturbed, rad, rad), "pk": (perturbed, rad, rad), "fr": (perturbed, rad, rad)}
        after_total, _ = cogbox._score_pairs(item_c, zeros, zeros, w, branch2, None, None, cfg)
        self.assertTrue(torch.equal(base_total, after_total))

        sm = torch.randn(n_kc, n_item, dtype=torch.float64)
        diag = in_q_attribution_metrics(item_c, sm, base_total, w)
        self.assertEqual(diag["ml_out_q_corr_mean"], 0.0)

    def _smoke(self, mode: str) -> dict:
        cfg = cogbox.CogBoxConfig(
            name=f"smoke_{mode}", box_mode=mode, steps=4, align_num_negs=4, device="cpu"
        )
        ckpt, meta = cogbox.train_cogbox_gpu(_assets(), 42, cfg)
        for key, value in ckpt.items():
            self.assertTrue(np.isfinite(value).all(), f"{key} not finite in {mode}")
        self.assertGreater(meta["delta_std"], 1e-6)
        self.assertGreater(meta["delta_mean"], 0.0)
        return meta

    def test_smoke_sym_q2b(self) -> None:
        meta = self._smoke("sym_q2b")
        self.assertEqual(meta["asym_gap_mean"], 0.0)

    def test_smoke_asym_zpd_box(self) -> None:
        meta = self._smoke("asym_zpd_box")
        self.assertGreaterEqual(meta["asym_gap_mean"], 0.0)
        self.assertIsNotNone(meta["mean_contain_loss"])

    def test_smoke_asym_query_box(self) -> None:
        meta = self._smoke("asym_query_box")
        self.assertGreater(meta["delta_mean"], 0.0)
        self.assertGreater(meta["delta_std"], 1e-6)
        self.assertGreaterEqual(meta["asym_gap_mean"], 0.0)
        self.assertIsNotNone(meta["mean_contain_loss"])


# ---------------------------------------------------------------------------
# 4. CogFunc unit tests
# ---------------------------------------------------------------------------


class TestCogFuncUnits(unittest.TestCase):
    def test_basis_finite_gradients_at_bounds(self) -> None:
        v = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
        basis = cogfunc.chebyshev_basis(v, 16, "log20")
        self.assertEqual(basis.shape, (2, 16))
        np.testing.assert_allclose(basis.detach()[0, 0].item(), 1.0)
        np.testing.assert_allclose(basis.detach()[1].numpy(), np.ones(16), atol=1e-10)
        grad = torch.autograd.grad(basis.sum(), v)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue(torch.isfinite(basis).all())

    def test_unquantized_continuity(self) -> None:
        v = torch.tensor([0.731, 0.734], dtype=torch.float64)
        basis = cogfunc.chebyshev_basis(v, 16, "log20")
        self.assertGreater(float((basis[0] - basis[1]).norm()), 1e-5)
        # The two values live in the same 0.01 bin but must stay distinguishable.
        self.assertEqual(round(0.731, 2), round(0.734, 2))

    def test_wls_fit_shapes_and_quality(self) -> None:
        rng = np.random.default_rng(0)
        table = rng.normal(size=(101, 4)).astype(np.float32)
        counts = np.ones(101)
        C, cos = cogfunc.fit_chebyshev_coeffs(table, counts, 16, "linear")
        self.assertEqual(C.shape, (16, 4))
        self.assertEqual(C.dtype, np.float32)
        self.assertLessEqual(abs(cos), 1.0 + 1e-9)

    def test_family_sobolev_higher_order_ml_and_safe_pk(self) -> None:
        assets = _assets()
        _, r_base = model_arrays(42, assets.base.entity_rows)
        counts = cogfunc._state_counts(assets)

        base_cfg = cogfunc.CogFuncConfig(
            name="sob_base", func_mode="cheb_pure", cheb_order=32, device="cpu"
        )
        _, base_cos = cogfunc.warm_start_coeffs(r_base, counts, base_cfg)

        sob_cfg = cogfunc.CogFuncConfig(
            name="sob_custom", func_mode="cheb_pure", cheb_order=32,
            sobolev_weights=(0.02, 0.80, 0.10), device="cpu",
        )
        sob_coeffs, sob_cos = cogfunc.warm_start_coeffs(r_base, counts, sob_cfg)
        # A lighter Sobolev prior on the ml family must not hurt its WLS fit.
        self.assertGreaterEqual(sob_cos["ml"], base_cos["ml"] - 1e-6)
        self.assertEqual(sob_coeffs["ml"].shape, (32, r_base.shape[1]))

        low_cfg = cogfunc.CogFuncConfig(
            name="sob_low", func_mode="cheb_pure", cheb_order=32,
            sobolev_weights=(0.02, 0.20, 0.10), device="cpu",
        )
        ml_high_cfg = cogfunc.CogFuncConfig(
            name="sob_ml_high", func_mode="cheb_pure", cheb_order=32,
            sobolev_weights=(0.80, 0.20, 0.10), device="cpu",
        )
        low_coeffs, _ = cogfunc.warm_start_coeffs(r_base, counts, low_cfg)
        ml_high_coeffs, _ = cogfunc.warm_start_coeffs(r_base, counts, ml_high_cfg)
        self.assertGreater(float(np.linalg.norm(ml_high_coeffs["ml"] - low_coeffs["ml"])), 1e-3)
        self.assertGreater(float(np.linalg.norm(sob_coeffs["pk"] - low_coeffs["pk"])), 1e-3)

        dense = np.concatenate([np.linspace(0.0, 0.02, 41), np.linspace(0.02, 1.0, 100)[1:]])

        def roughness(coeffs: np.ndarray, family: int) -> float:
            basis = cogfunc.chebyshev_basis(
                torch.tensor(dense, dtype=torch.float64), 32, cogfunc._family_warp(family, sob_cfg)
            )
            d2 = basis[2:] - 2.0 * basis[1:-1] + basis[:-2]
            return float((d2 @ torch.tensor(coeffs, dtype=torch.float64)).norm())

        # A larger Sobolev weight must strictly smooth the dense second difference.
        self.assertLess(roughness(ml_high_coeffs["ml"], 0), roughness(low_coeffs["ml"], 0))
        self.assertLess(roughness(sob_coeffs["pk"], 1), roughness(low_coeffs["pk"], 1))

        # pk keeps the strong 0.80 prior, so its dense beta norm stays bounded.
        dense = np.concatenate([np.linspace(0.0, 0.02, 41), np.linspace(0.02, 1.0, 100)[1:]])
        basis = cogfunc.chebyshev_basis(
            torch.tensor(dense, dtype=torch.float64), 32, "log20"
        )
        pk_norms = (basis @ torch.tensor(sob_coeffs["pk"], dtype=torch.float64)).norm(dim=1)
        self.assertLess(float(pk_norms.max()), 0.85)

        pure_cfg = cogfunc.CogFuncConfig(
            name="sob_pure32", func_mode="cheb_pure", cheb_order=32,
            sobolev_weights=(0.02, 0.80, 0.10), steps=4, align_num_negs=4, device="cpu",
        )
        ckpt, meta = cogfunc.train_cogfunc_gpu(assets, 42, pure_cfg)
        for key, value in ckpt.items():
            self.assertTrue(np.isfinite(value).all(), f"{key} not finite in cheb_pure order=32")
        self.assertEqual(meta["sobolev_weights"], [0.02, 0.8, 0.1])
        self.assertEqual(meta["res_reg"], 0.0)
        self.assertIsNone(meta["mean_res_penalty"])
        self.assertLess(meta["beta_norm_init"]["pk"]["beta_norm_dense_max"], 0.85)

        res_cfg = cogfunc.CogFuncConfig(
            name="sob_res32", func_mode="cheb_residual_gated", cheb_order=32,
            sobolev_weights=(0.02, 0.80, 0.10), res_reg=0.01, steps=4,
            align_num_negs=4, device="cpu",
        )
        ckpt_res, meta_res = cogfunc.train_cogfunc_gpu(assets, 42, res_cfg)
        for key, value in ckpt_res.items():
            self.assertTrue(np.isfinite(value).all(), f"{key} not finite in residual order=32")
        self.assertIsNotNone(meta_res["mean_res_penalty"])
        self.assertGreater(meta_res["mean_res_penalty"], 0.0)
        self.assertEqual(meta_res["res_reg"], 0.01)

    def _fd_setup(self, mode: str, dim: int = 5, order: int = 4):
        torch.manual_seed(4)
        n_ent, n_rel, n_kc, n_item = 9, 6, 3, 3
        e = torch.randn(n_ent, dim, dtype=torch.float64, requires_grad=True)
        r = torch.randn(n_rel, dim, dtype=torch.float64, requires_grad=True)
        params = {
            "C_ml": (torch.randn(order, dim, dtype=torch.float64) * 0.05).requires_grad_(True),
            "C_pk": (torch.randn(order, dim, dtype=torch.float64) * 0.05).requires_grad_(True),
            "C_fr": (torch.randn(order, dim, dtype=torch.float64) * 0.05).requires_grad_(True),
            "C_gate_ml": torch.zeros(order, dim, dtype=torch.float64, requires_grad=True),
            "C_gate_pk": torch.zeros(order, dim, dtype=torch.float64, requires_grad=True),
            "C_gate_fr": torch.zeros(order, dim, dtype=torch.float64, requires_grad=True),
        }
        kc_ids = torch.arange(n_kc)
        ex_ids = torch.arange(n_kc, n_kc + n_item)
        item_w = torch.full((n_item, n_kc), 1.0 / n_kc, dtype=torch.float64)
        ml_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        pk_ids = torch.tensor([[1, 1, 1]], dtype=torch.long)
        fr_ids = torch.tensor([[2, 2, 3]], dtype=torch.long)
        ml_v = torch.tensor([[0.731, 0.2, 0.95]], dtype=torch.float64)
        pk_v = torch.tensor([[0.004, 0.31, 0.5]], dtype=torch.float64)
        fr_v = torch.tensor([[0.9, 0.55, 0.01]], dtype=torch.float64)
        p_mat = torch.tensor([[0, 1], [1, 0], [2, 0]], dtype=torch.long)
        p_mask = torch.tensor([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        cfg = cogfunc.CogFuncConfig(name="fd", func_mode=mode, cheb_order=order, device="cpu")
        args = (e, r, params, kc_ids, ex_ids, item_w, ml_ids, pk_ids, fr_ids, ml_v, pk_v, fr_v, 303, 305, cfg, p_mat, p_mask)

        def f():
            return cogfunc.score_items_cogfunc_torch(*args).sum()

        return e, r, params, f

    def test_score_fd_wrt_C_ml(self) -> None:
        e, r, params, f = self._fd_setup("cheb_pure")
        analytic = torch.autograd.grad(f(), [params["C_ml"]])[0]
        target = params["C_ml"]
        for idx in ((0, 0), (2, 3), (3, 1)):
            eps = 1e-6
            with torch.no_grad():
                target[idx] += eps
                up = float(f())
                target[idx] -= 2 * eps
                down = float(f())
                target[idx] += eps
            fd = (up - down) / (2 * eps)
            self.assertAlmostEqual(fd, float(analytic[idx]), delta=1e-4)

    def test_score_fd_wrt_C_gate_ml(self) -> None:
        e, r, params, f = self._fd_setup("cheb_gated")
        with torch.no_grad():
            params["C_gate_ml"].normal_(0.0, 0.3)
        analytic = torch.autograd.grad(f(), [params["C_gate_ml"]])[0]
        target = params["C_gate_ml"]
        for idx in ((0, 0), (1, 2), (3, 4)):
            eps = 1e-6
            with torch.no_grad():
                target[idx] += eps
                up = float(f())
                target[idx] -= 2 * eps
                down = float(f())
                target[idx] += eps
            fd = (up - down) / (2 * eps)
            self.assertAlmostEqual(fd, float(analytic[idx]), delta=1e-4)

    def test_score_fd_cheb_residual_gated_and_pk_fr(self) -> None:
        """Finite-difference gradients of the residual branch and gate coefficients."""
        torch.manual_seed(41)
        dim, order = 5, 4
        n_ent, n_rel, n_kc, n_item = 9, 310, 3, 3
        e = torch.randn(n_ent, dim, dtype=torch.float64, requires_grad=True)
        r = torch.randn(n_rel, dim, dtype=torch.float64, requires_grad=True)

        def coeff(scale: float) -> torch.Tensor:
            return (torch.randn(order, dim, dtype=torch.float64) * scale).requires_grad_(True)

        params = {
            "C_res_ml": coeff(0.05),
            "C_res_pk": coeff(0.05),
            "C_res_fr": coeff(0.05),
            "C_gate_ml": coeff(0.30),
            "C_gate_pk": coeff(0.30),
            "C_gate_fr": coeff(0.30),
        }
        kc_ids = torch.arange(n_kc)
        ex_ids = torch.arange(n_kc, n_kc + n_item)
        item_w = torch.full((n_item, n_kc), 1.0 / n_kc, dtype=torch.float64)
        ml_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        pk_ids = torch.tensor([[1, 1, 1]], dtype=torch.long)
        fr_ids = torch.tensor([[2, 2, 3]], dtype=torch.long)
        ml_v = torch.tensor([[0.731, 0.2, 0.95]], dtype=torch.float64)
        pk_v = torch.tensor([[0.004, 0.31, 0.5]], dtype=torch.float64)
        fr_v = torch.tensor([[0.9, 0.55, 0.01]], dtype=torch.float64)
        p_mat = torch.tensor([[0, 1], [1, 0], [2, 0]], dtype=torch.long)
        p_mask = torch.tensor([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        cfg = cogfunc.CogFuncConfig(
            name="fd_res", func_mode="cheb_residual_gated", cheb_order=order,
            prereq_hop_weight=0.0, device="cpu",
        )
        args = (
            e, r, params, kc_ids, ex_ids, item_w, ml_ids, pk_ids, fr_ids,
            ml_v, pk_v, fr_v, 303, 305, cfg, p_mat, p_mask,
        )

        def f() -> torch.Tensor:
            return cogfunc.score_items_cogfunc_torch(*args).sum()

        for key in ("C_res_ml", "C_res_pk", "C_res_fr", "C_gate_ml", "C_gate_pk", "C_gate_fr"):
            target = params[key]
            analytic = torch.autograd.grad(f(), [target], retain_graph=True)[0]
            for idx in ((0, 0), (1, 2), (2, 4)):
                eps = 1e-6
                with torch.no_grad():
                    target[idx] += eps
                    up = float(f())
                    target[idx] -= 2 * eps
                    down = float(f())
                    target[idx] += eps
                fd = (up - down) / (2 * eps)
                self.assertAlmostEqual(fd, float(analytic[idx]), delta=1e-4)

    def test_state_param_count(self) -> None:
        dim = 1000
        pure = cogfunc.CogFuncConfig(name="pure", func_mode="cheb_pure", cheb_order=16)
        gated = cogfunc.CogFuncConfig(name="gated", func_mode="cheb_gated", cheb_order=16)
        self.assertEqual(cogfunc._n_state_params(pure, dim), 48000)
        self.assertEqual(cogfunc._n_state_params(gated, dim), 96000)
        baseline = 303 * dim
        ratio = cogfunc._n_state_params(pure, dim) / baseline
        self.assertAlmostEqual((1.0 - ratio) * 100.0, 84.16, places=2)

    def test_out_q_strict_zero(self) -> None:
        torch.manual_seed(5)
        dim, n_kc, n_item = 5, 4, 3
        item_vec = torch.randn(n_item, dim, dtype=torch.float64)
        w = torch.zeros(n_item, n_kc, dtype=torch.float64)
        w[:, 1] = 1.0
        centre = torch.randn(1, n_kc, dim, dtype=torch.float64)
        cfg = cogfunc.CogFuncConfig(name="outq", func_mode="cheb_pure", prereq_hop_weight=0.0, device="cpu")
        base_total, _ = cogfunc._score_pairs(
            item_vec, w, centre, centre, centre, None, None, cfg
        )
        perturbed = centre.clone()
        perturbed[0, 0, :] += 1e3
        after_total, _ = cogfunc._score_pairs(
            item_vec, w, perturbed, perturbed, perturbed, None, None, cfg
        )
        self.assertTrue(torch.equal(base_total, after_total))
        sm = torch.randn(n_kc, n_item, dtype=torch.float64)
        diag = in_q_attribution_metrics(item_vec, sm, base_total, w)
        self.assertEqual(diag["ml_out_q_corr_mean"], 0.0)

    def _smoke(self, mode: str, order: int = 16) -> dict:
        cfg = cogfunc.CogFuncConfig(
            name=f"smoke_{mode}", func_mode=mode, cheb_order=order,
            steps=4, align_num_negs=4, device="cpu",
        )
        ckpt, meta = cogfunc.train_cogfunc_gpu(_assets(), 42, cfg)
        for key, value in ckpt.items():
            self.assertTrue(np.isfinite(value).all(), f"{key} not finite in {mode}")
        self.assertTrue(np.isfinite(meta["mean_base_loss"]))
        return meta

    def test_smoke_cheb_pure(self) -> None:
        meta = self._smoke("cheb_pure", order=16)
        self.assertEqual(meta["n_state_params"], 3 * 16 * 1000)
        self.assertEqual(meta["n_lookup_params"], 0)
        self.assertGreater(meta["cheb_init_wls_cos"]["ml"], 0.8)
        self.assertLess(meta["beta_norm_init"]["pk"]["beta_norm_dense_max"], 0.85)
        meta24 = self._smoke("cheb_pure", order=24)
        self.assertLess(meta24["beta_norm_init"]["pk"]["beta_norm_dense_max"], 0.85)

    def test_smoke_cheb_gated(self) -> None:
        meta = self._smoke("cheb_gated")
        self.assertEqual(meta["n_state_params"], 6 * 16 * 1000)
        self.assertGreaterEqual(meta["gamma_rms"], 0.0)

    def test_smoke_cheb_residual_gated(self) -> None:
        meta = self._smoke("cheb_residual_gated")
        self.assertEqual(meta["n_state_params"], 6 * 16 * 1000)
        self.assertEqual(meta["n_lookup_params"], 303 * 1000)

    def test_smoke_cheb_gated_cuda_if_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        cfg = cogfunc.CogFuncConfig(
            name="smoke_cheb_gated_cuda", func_mode="cheb_gated", cheb_order=16,
            steps=2, align_num_negs=4, device="cuda",
        )
        ckpt, meta = cogfunc.train_cogfunc_gpu(_assets(), 42, cfg)
        self.assertTrue(np.isfinite(ckpt["C_gate_ml"]).all())
        self.assertGreaterEqual(meta["gamma_rms"], 0.0)


class TestHyperCogUnits(unittest.TestCase):
    """Plan C: strict Q_i-internal conjunctive aggregation on Core_Bal035."""

    STEPS = 4

    @classmethod
    def setUpClass(cls) -> None:
        cls.assets = _assets()
        base = cls.assets.base
        cls.core_cfg = ArmConfig(
            name="HyperCogParityCore",
            rec_teacher="old",
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            w_ml=1.0,
            w_pk=0.35,
            w_fr=0.35,
            use_prereq_hop=True,
            prereq_hop_weight=0.20,
            steps=cls.STEPS,
            align_num_negs=4,
            struct_batch=64,
            device="cpu",
        )
        cls.e_np, cls.r_np, _ = train_arm_gpu(base, 42, cls.core_cfg)
        cls.pool = np.arange(16)
        p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
        cls.p_mat = torch.tensor(p_mat_np, dtype=torch.long)
        cls.p_mask = torch.tensor(p_mask_np, dtype=torch.float32)

    def test_linear_and_zero_lambda_match_core(self) -> None:
        base = self.assets.base
        e = torch.tensor(self.e_np, dtype=torch.float32)
        r = torch.tensor(self.r_np, dtype=torch.float32)
        kc_t = torch.tensor(base.kc_local, dtype=torch.long)
        ex_t = torch.tensor(base.ex_local[self.pool], dtype=torch.long)
        item_w = torch.tensor(base.w_content[self.pool], dtype=torch.float32)
        ml_t = torch.tensor(base.ml_valid[:2], dtype=torch.long)
        pk_t = torch.tensor(base.pk_valid[:2], dtype=torch.long)
        frkc_t = torch.tensor(base.frkc_valid[:2], dtype=torch.long)
        fr_t = torch.tensor(base.fr_valid[:2][:, self.pool], dtype=torch.long)

        core = score_items_q_grounded_torch(
            e, r, kc_t, ex_t, item_w, ml_t, pk_t, fr_t, frkc_t,
            base.rel_rec, base.rel_prereq, self.core_cfg, self.p_mat, self.p_mask,
        )
        for agg_mode, lam in (("linear", 0.0), ("softmin", 0.0)):
            cfg = hypercog.HyperCogConfig(
                name=f"parity_{agg_mode}", agg_mode=agg_mode, conj_lambda=lam, device="cpu"
            )
            mine = hypercog.score_items_hypercog_torch(
                e, r, kc_t, ex_t, item_w, ml_t, pk_t, frkc_t,
                base.rel_rec, base.rel_prereq, cfg, self.p_mat, self.p_mask,
            )
            np.testing.assert_allclose(mine.detach().numpy(), core.detach().numpy(), atol=1e-5, rtol=0)

    def test_single_kc_identity_and_conjunctive_bottleneck(self) -> None:
        single = torch.tensor([[2.0]], dtype=torch.float64)
        w_single = torch.tensor([[1.0]], dtype=torch.float64)
        self.assertAlmostEqual(
            float(hypercog.conjunctive_q_aggregate(single, w_single, 0.30, 1.5)), 2.0, places=12
        )

        per_kc = torch.tensor([[10.0, 2.0]], dtype=torch.float64)
        w = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
        tau, lam = 1.5, 0.30
        softmin = -tau * torch.log(0.5 * torch.exp(torch.tensor(-10.0 / tau)) + 0.5 * torch.exp(torch.tensor(-2.0 / tau)))
        expected = 0.7 * 6.0 + lam * float(softmin)
        out = float(hypercog.conjunctive_q_aggregate(per_kc, w, lam, tau))
        self.assertLess(float(softmin), 6.0)
        self.assertAlmostEqual(out, expected, places=6)

    def test_out_q_strict_zero_and_extreme_values(self) -> None:
        torch.manual_seed(7)
        dim, n_kc, n_item = 5, 4, 3
        item_vec = torch.randn(n_item, dim, dtype=torch.float64)
        w = torch.zeros(n_item, n_kc, dtype=torch.float64)
        w[:, 1] = 1.0
        centre = torch.randn(1, n_kc, dim, dtype=torch.float64)
        cfg = hypercog.HyperCogConfig(
            name="outq", agg_mode="softmin", prereq_hop_weight=0.0, device="cpu"
        )
        lam = 0.30
        base_total, _ = hypercog._score_pairs(item_vec, w, centre, centre, centre, None, None, cfg, lam)

        perturbed = centre.clone()
        perturbed[0, 0, :] = 1e5
        perturbed[0, 2, :] = -1e5
        perturbed[0, 3, :] = float("inf")
        after_total, _ = hypercog._score_pairs(
            item_vec, w, perturbed, perturbed, perturbed, None, None, cfg, lam
        )
        self.assertTrue(torch.equal(base_total, after_total))
        self.assertFalse(bool(torch.isnan(after_total).any()))

        sm = torch.randn(n_kc, n_item, dtype=torch.float64)
        diag = in_q_attribution_metrics(item_vec, sm, base_total, w)
        self.assertEqual(diag["ml_out_q_corr_mean"], 0.0)

    def test_score_fd_hypercog(self) -> None:
        torch.manual_seed(8)
        n_ent, n_rel, dim, n_kc, n_item = 9, 4, 5, 3, 4
        e = torch.randn(n_ent, dim, dtype=torch.float64, requires_grad=True)
        r = torch.randn(n_rel, dim, dtype=torch.float64, requires_grad=True)
        kc_ids = torch.arange(n_kc)
        ex_ids = torch.arange(n_kc, n_kc + n_item)
        item_w = torch.full((n_item, n_kc), 1.0 / n_kc, dtype=torch.float64)
        ml_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        pk_ids = torch.tensor([[1, 1, 1]], dtype=torch.long)
        fr_ids = torch.tensor([[2, 2, 3]], dtype=torch.long)
        p_mat = torch.tensor([[0, 1], [1, 0], [2, 0]], dtype=torch.long)
        p_mask = torch.tensor([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        cfg = hypercog.HyperCogConfig(
            name="fd", agg_mode="softmin_learnable", conj_lambda=0.20,
            conj_tau=1.5, prereq_hop_weight=0.2, device="cpu",
        )
        lam_logit = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)

        def f() -> torch.Tensor:
            return hypercog.score_items_hypercog_torch(
                e, r, kc_ids, ex_ids, item_w, ml_ids, pk_ids, fr_ids,
                0, 1, cfg, p_mat, p_mask, lam_logit=lam_logit,
            ).sum()

        analytic_e, analytic_lam = torch.autograd.grad(f(), [e, lam_logit])
        for flat_i in (0, 11, 23):
            idx = np.unravel_index(flat_i, e.shape)
            eps = 1e-6
            with torch.no_grad():
                e[idx] += eps
                up = float(f())
                e[idx] -= 2 * eps
                down = float(f())
                e[idx] += eps
            fd = (up - down) / (2 * eps)
            self.assertAlmostEqual(fd, float(analytic_e[idx]), delta=1e-4)

        eps = 1e-6
        with torch.no_grad():
            lam_logit += eps
            up = float(f())
            lam_logit -= 2 * eps
            down = float(f())
            lam_logit += eps
        self.assertAlmostEqual((up - down) / (2 * eps), float(analytic_lam), delta=1e-4)

    def test_learnable_lambda_moves_during_training(self) -> None:
        cfg = hypercog.HyperCogConfig(
            name="lambda_move", agg_mode="softmin_learnable", conj_lambda=0.30,
            align_weight=0.10, steps=3, align_num_negs=4, device="cpu",
        )
        _, meta = hypercog.train_hypercog_gpu(_assets(), 42, cfg)
        self.assertGreater(abs(meta["learned_conj_lambda"] - cfg.conj_lambda), 1e-6)

    def test_empty_q_row_returns_zero_without_nan(self) -> None:
        per_kc = torch.tensor(
            [[3.0, -2.0, 5.0, 0.5], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float64
        )
        w = torch.zeros((2, 4), dtype=torch.float64)
        w[1, 1] = 1.0
        out = hypercog.conjunctive_q_aggregate(per_kc, w, 0.30, 1.5)
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(float(out[0]), 0.0)
        self.assertAlmostEqual(float(out[1]), 1.0, places=12)

    def test_smoke_hypercog(self) -> None:
        for mode in ("softmin", "softmin_learnable"):
            cfg = hypercog.HyperCogConfig(
                name=f"smoke_{mode}", agg_mode=mode, steps=4, align_num_negs=4, device="cpu"
            )
            ckpt, meta = hypercog.train_hypercog_gpu(_assets(), 42, cfg)
            for key, value in ckpt.items():
                self.assertTrue(np.isfinite(value).all(), f"{key} not finite in {mode}")
            self.assertGreaterEqual(meta["learned_conj_lambda"], cfg.lam_min)
            self.assertLessEqual(meta["learned_conj_lambda"], cfg.lam_max)
            self.assertEqual(meta["n_state_params"], 303 * 1000)
            self.assertEqual(meta["n_extra_params"], 1 if mode == "softmin_learnable" else 0)


if __name__ == "__main__":
    unittest.main()
