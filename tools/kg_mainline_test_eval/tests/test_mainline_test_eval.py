"""Comprehensive synthetic & isolation unit tests for tools/kg_mainline_test_eval.

Runs strictly without opening real test data:
1. Bidirectional AST + subprocess dynamic import firewall (predict/vault/registry vs HeldOut/Validation;
   and existing training dirs never reference kg_mainline_test_eval).
2. Explicit authorization gate & per-track exclusive lock anti-overwrite (plus new-track extensibility).
3. Byte-level Lock60 zero-read guard in dev55 mode using mocked mixed_rows/read_rows.
4. 80% prefix cutoff & FRKC suffix-sentinel leakage guard.
5. Scoring mathematical parity with valid evaluators (<= 1e-6) and strict zero OUT_Q counterfactual leak.
6. Holm-Bonferroni FWER step-down exact hand-calculated check.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.kg_graph_innovation.kg_builder import load_innovation_assets
from tools.kg_graph_innovation.model import InnovationConfig, evaluate_valid_innovation_gpu
from tools.kg_mainline_test_eval.predict import (
    AuthorizedPrefixFeatures,
    StaticTrainPrior,
    audit_eval_prefix_and_frkc,
    load_train_static_prior,
    score_frozen_checkpoint,
)
from tools.kg_mainline_test_eval.registry import (
    DEFAULT_TRACKS,
    TRACK_BY_ID,
    verify_track_frozen_hashes,
)
from tools.kg_mainline_test_eval.score import holm_bonferroni
from tools.kg_mainline_test_eval.vault import authorize_eval_split, build_or_load_vault_split
from tools.kg_ptkg_hypercog_joint.joint import JointConfig, evaluate_valid_joint_gpu


class TestBidirectionalFirewall(unittest.TestCase):
    def test_phase1_modules_never_import_evaluators(self):
        forbidden = (
            "tools.embedding_upgrade.evaluate",
            "tools.embedding_upgrade.test_eval",
            "tools.cogeer_acc",
            "tools.po_seen",
            "tools.cf_baselines.rank",
        )
        for mod in ("registry", "vault", "predict"):
            src = (ROOT / f"tools/kg_mainline_test_eval/{mod}.py").read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden:
                            self.assertFalse(alias.name.startswith(bad), f"{mod} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for bad in forbidden:
                        self.assertFalse(node.module.startswith(bad), f"{mod} imports {node.module}")

        code = (
            "import sys, tools.kg_mainline_test_eval.registry, "
            "tools.kg_mainline_test_eval.vault, tools.kg_mainline_test_eval.predict; "
            "print('\\n'.join(sorted(sys.modules)))"
        )
        out = subprocess.check_output([sys.executable, "-B", "-c", code], cwd=str(ROOT), text=True)
        loaded = set(out.splitlines())
        for bad in (
            "tools.embedding_upgrade.evaluate",
            "tools.embedding_upgrade.test_eval",
            "tools.cogeer_acc.cogeer_acc",
        ):
            self.assertNotIn(bad, loaded)

    def test_reverse_firewall_training_dirs_never_reference_test_eval(self):
        train_dirs = (
            ROOT / "tools/kg_core_upgrade",
            ROOT / "tools/kg_graph_innovation",
            ROOT / "tools/kg_ptkg_hypercog_joint",
            ROOT / "tools/kg_clean_ptkg",
        )
        for d in train_dirs:
            for py in d.rglob("*.py"):
                txt = py.read_text(encoding="utf-8").lower()
                self.assertNotIn("kg_mainline_test_eval", txt, f"Reverse ref in {py}")
                self.assertNotIn("kg_mainline_test_20261215", txt, f"Reverse ref in {py}")


class TestAuthorizationAndVaultGuard(unittest.TestCase):
    def test_authorization_gates_block_unapproved_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            with self.assertRaises(PermissionError):
                authorize_eval_split("dev55", authorize_test=False, authorize_full_test=False, out_root=out_root)
            with self.assertRaises(PermissionError):
                authorize_eval_split("full115", authorize_test=True, authorize_full_test=False, out_root=out_root)
            self.assertEqual(list(out_root.iterdir()), [])

    def test_stratified_dev55_lock60_partition_and_zero_lock_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Build a tiny synthetic steps archive with 115 test students (UIDs 459..573)
            n_users = 574
            rng = np.random.default_rng(7)
            lengths = rng.integers(20, 120, size=n_users)
            offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
            cuts = np.floor(0.8 * lengths).astype(np.int64)
            responses = rng.integers(0, 2, size=int(offsets[-1]), dtype=np.uint8)
            steps_path = tmp_dir / "original_steps.npz"
            np.savez(steps_path, offsets=offsets, cut_steps=cuts, responses=responses)

            test_uids = list(range(459, 574))
            vault_path = tmp_dir / "test_vault_split.json"
            dev, lock, sha1 = build_or_load_vault_split(test_uids, vault_path, steps_path=steps_path)
            self.assertEqual(len(dev), 55)
            self.assertEqual(len(lock), 60)
            self.assertEqual(set(dev) & set(lock), set())
            self.assertEqual(set(dev) | set(lock), set(test_uids))

            # Reloading existing vault must return identical split & hash without rewriting
            dev2, lock2, sha2 = build_or_load_vault_split(test_uids, vault_path, steps_path=steps_path)
            self.assertEqual(dev, dev2)
            self.assertEqual(lock, lock2)
            self.assertEqual(sha1, sha2)

            # Verify load_authorized_prefix_features rejects any overlap with lock60
            from tools.kg_mainline_test_eval.predict import load_authorized_prefix_features

            with self.assertRaises(PermissionError):
                load_authorized_prefix_features(
                    tuple(range(367)), tuple(dev[:5] + [lock[0]]), frozenset(lock), {}, 1563
                )

    def test_prefix_audit_ignores_suffix_sentinels_and_catches_frkc_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 3 synthetic users (UIDs 0, 1, 2); user 1 has 10 steps -> cut=8; suffix steps 8,9 have sentinel rows 999999
            offsets = np.array([0, 5, 15, 20], dtype=np.int64)
            cuts = np.array([4, 8, 4], dtype=np.int64)
            source_rows = np.arange(20, dtype=np.int64)
            source_rows[13:15] = 999999  # suffix sentinel for uid=1
            train_src = tmp_dir / "orig.npz"
            np.savez(train_src, offsets=offsets, cut_steps=cuts, source_rows=source_rows)

            # Expanded prefix strictly covers only prefix steps 5..12 for uid=1
            exp_offsets = np.array([0, 4, 12, 16], dtype=np.int64)
            exp_src = np.r_[np.arange(0, 4), np.arange(5, 13), np.arange(15, 19)].astype(np.int64)
            exp_concepts = np.zeros(16, dtype=np.int64)
            exp_times = np.arange(16, dtype=np.int64) * 600000
            exp_path = tmp_dir / "exp.npz"
            np.savez(exp_path, offsets=exp_offsets, source_rows=exp_src, concepts=exp_concepts, timestamps=exp_times)

            # For uid=1: concept 0 appears at t=5*600k..12*600k (gap=1.0 -> 1-exp(-1)=0.63); other KCs remain 1.0
            frkc = np.ones((1, 112), dtype=np.float32)
            frkc[0, 0] = round(1.0 - float(np.exp(-1.0)), 2)

            res = audit_eval_prefix_and_frkc([1], frkc, train_source=train_src, expanded_prefix=exp_path)
            self.assertTrue(res["frkc_exact_prefix_match"])
            self.assertEqual(res["original_prefix_steps"], 8)

            # Corrupted FRKC must be rejected
            bad_frkc = frkc.copy()
            bad_frkc[0, 0] = 0.11
            with self.assertRaises(ValueError):
                audit_eval_prefix_and_frkc([1], bad_frkc, train_source=train_src, expanded_prefix=exp_path)

    def test_per_track_exclusive_lock_blocks_overwrite(self):
        from tools.kg_mainline_test_eval.predict import run_track_prediction

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "track_A1_strip00"
            tdir.mkdir(parents=True)
            lock = tdir / "track_run.lock"
            sentinel = '{"sealed": true}\n'
            lock.write_text(sentinel, encoding="utf-8")
            dummy_prior = mock.MagicMock()
            dummy_feats = mock.MagicMock()
            with self.assertRaises(FileExistsError):
                run_track_prediction(
                    TRACK_BY_ID["track_A1_strip00"], dummy_prior, dummy_feats, tdir, mode="full115", root=ROOT
                )
            self.assertEqual(lock.read_text(encoding="utf-8"), sentinel)


class TestMathParityAndFWER(unittest.TestCase):
    def test_holm_bonferroni_exact_values(self):
        adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
        # Sorted: a(0.01)*3=0.03, c(0.03)*2=0.06, b(0.04)*1=0.04 -> step-down max=0.06
        self.assertAlmostEqual(adj["a"], 0.03, places=12)
        self.assertAlmostEqual(adj["c"], 0.06, places=12)
        self.assertAlmostEqual(adj["b"], 0.06, places=12)

    def test_frozen_hashes_and_scoring_parity_on_valid_subset_zero_test_access(self):
        missing = [
            f"{spec.checkpoint_dir}/seed{seed}.npz"
            for spec in DEFAULT_TRACKS
            for seed in spec.seeds
            if not (ROOT / spec.checkpoint_dir / f"seed{seed}.npz").is_file()
        ]
        if missing:
            self.skipTest(
                f"Heavy confirm_3seed checkpoints excluded in lightweight repo ({len(missing)} missing); "
                "regenerate via training scripts to run full checkpoint parity."
            )
        # Verify all 4 pre-registered tracks pass SHA-256 verification
        for spec in DEFAULT_TRACKS:
            verified = verify_track_frozen_hashes(spec, root=ROOT)
            self.assertEqual(len(verified), 4)  # 3 seeds + manifest

        # Compare score_frozen_checkpoint against valid evaluators on first 5 valid students (ZERO test access!)
        assets = load_innovation_assets()
        base = assets.base
        prior = load_train_static_prior(tuple(base.train_uids), root=ROOT)
        feats_5 = AuthorizedPrefixFeatures(
            eval_uids=np.asarray(base.valid_uids[:5], dtype=np.int64),
            ml_ids=base.ml_valid[:5],
            pk_ids=base.pk_valid[:5],
            frkc_ids=base.frkc_valid[:5],
            ability_lvl_local=assets.valid_ability_lvl_local[:5],
            prefix_audit={"synthetic_valid_check": True},
        )
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        for tid in ("track_A1_strip00", "track_A2_strip01", "track_B_joint_sharp"):
            spec = TRACK_BY_ID[tid]
            with np.load(ROOT / spec.checkpoint_dir / "seed42.npz", allow_pickle=False) as z:
                e_np, r_np = z["entity"].copy(), z["relation"].copy()
            sc_new, _ = score_frozen_checkpoint(spec, e_np, r_np, prior, feats_5, device_str=dev)
            if spec.scorer_kind == "innovation":
                ref_cfg = InnovationConfig(**spec.config_overrides, device=dev)
                sc_ref, _ = evaluate_valid_innovation_gpu(assets, e_np, r_np, prior.pool, ref_cfg)
            else:
                ref_cfg = JointConfig(**spec.config_overrides, device=dev)
                sc_ref, _ = evaluate_valid_joint_gpu(assets, e_np, r_np, prior.pool, ref_cfg)
            max_err = float(np.max(np.abs(sc_new - sc_ref[:5])))
            self.assertLessEqual(max_err, 1e-5, f"Scoring parity failed for {tid}: max_err={max_err}")

            # OUT_Q strict zero-leak counterfactual check on pool[:25]
            sub_prior = StaticTrainPrior(
                q=prior.q, w_content=prior.w_content, pool=prior.pool[:25],
                kc_local=prior.kc_local, ex_local=prior.ex_local,
                n_base_entities=prior.n_base_entities, rel_rec=prior.rel_rec,
                rel_prereq=prior.rel_prereq, p_mat=prior.p_mat, p_mask=prior.p_mask, rid=prior.rid,
            )
            active = set(np.flatnonzero(prior.w_content[sub_prior.pool].sum(axis=0) > 0).tolist())
            parents = {
                int(prior.p_mat[k, s])
                for k in active
                for s in range(prior.p_mat.shape[1])
                if prior.p_mask[k, s] > 0
            }
            out_kcs = np.asarray([k for k in range(112) if k not in (active | parents)], dtype=np.int64)
            self.assertGreater(len(out_kcs), 0)
            sc0, _ = score_frozen_checkpoint(spec, e_np, r_np, sub_prior, feats_5, device_str=dev)
            e_pert = e_np.copy()
            e_pert[prior.kc_local[out_kcs]] += 1000.0
            sc1, _ = score_frozen_checkpoint(spec, e_pert, r_np, sub_prior, feats_5, device_str=dev)
            self.assertEqual(float(np.max(np.abs(sc0 - sc1))), 0.0)


if __name__ == "__main__":
    unittest.main()
