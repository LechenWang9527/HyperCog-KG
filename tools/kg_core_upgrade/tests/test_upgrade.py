"""Unit tests verifying isolation, gradient parity, OUT_Q invariance, and W_new quality."""
from __future__ import annotations

import unittest
from collections import deque

import numpy as np
import torch

from tools.embedding_upgrade.data import dictionary, model_arrays
from tools.embedding_upgrade.evaluate import Validation
from tools.embedding_upgrade.train import gradients as numpy_gradients
from tools.kg_core_upgrade.data import (
    N_ITEMS,
    N_KCS,
    compute_w_new_scores,
    load_upgrade_assets,
)
from tools.kg_core_upgrade.model import (
    ArmConfig,
    _build_prereq_parent_matrix,
    _transe_loss_torch,
    evaluate_valid_scores_gpu,
    score_items_q_grounded_torch,
)
from tools.rec_supervision_probe.data import load_all as load_probe_all
from tools.rec_supervision_probe.probe import build_events


class TestKgCoreUpgrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assets = load_upgrade_assets()

    def test_whitelist_isolation_and_dag_structure(self) -> None:
        a = self.assets
        eid = dictionary("entities.dict")
        self.assertEqual(len(a.train_uids), 367)
        self.assertEqual(len(a.valid_uids), 92)
        self.assertEqual(len(a.entity_rows), 367 + N_KCS + N_ITEMS)
        train_set = set(a.train_uids)
        for k, gid in eid.items():
            if k.startswith("uid"):
                uid = int(k[3:])
                if uid in train_set:
                    self.assertGreaterEqual(int(a.index[gid]), 0)
                else:
                    self.assertEqual(int(a.index[gid]), -1, f"Non-train {k} leaked into entity_rows")

        # Verify all rec triples match (uid, rec, ex) orientation and train-only scope
        train_locs = set(a.train_local_rows.tolist())
        active_set = set(a.w_new_active_items.tolist())
        self.assertEqual(len(a.old_rec_triples), 367 * 10)
        self.assertEqual(len(a.w_new_rec_triples), 367 * 10)
        for u_loc, r, ex_loc in a.old_rec_triples:
            self.assertEqual(int(r), a.rel_rec)
            self.assertEqual(int(a.type_code[int(u_loc)]), 2)
            self.assertEqual(int(a.type_code[int(ex_loc)]), 0)
        for u_loc, r, ex_loc in a.w_new_rec_triples:
            self.assertEqual(int(r), a.rel_rec)
            self.assertEqual(int(a.type_code[int(u_loc)]), 2)
            self.assertEqual(int(a.type_code[int(ex_loc)]), 0)
            self.assertIn(int(u_loc), train_locs)
            ex_id = int(a.ex_pos_from_local[int(ex_loc)])
            self.assertIn(ex_id, active_set)

        for name, mat in [
            ("w_v2_cos", a.w_v2_cos_triples),
            ("w_v2_fpkc", a.w_v2_fpkc_triples),
            ("w_v2_dem", a.w_v2_dem_triples),
            ("w_v3_h2", a.w_v3_h2_triples),
            ("w_v3_h3", a.w_v3_h3_triples),
            ("w_v3_h5", a.w_v3_h5_triples),
        ]:
            self.assertEqual(len(mat), 367 * 10)
            uniq_ex = {int(a.ex_pos_from_local[int(x)]) for _, _, x in mat}
            self.assertGreaterEqual(len(uniq_ex), 400, f"{name} collapsed onto {len(uniq_ex)} items")
            by_u = {}
            for u_loc, r, ex_loc in mat:
                self.assertEqual(int(r), a.rel_rec)
                self.assertEqual(int(a.type_code[int(u_loc)]), 2)
                self.assertEqual(int(a.type_code[int(ex_loc)]), 0)
                ex_id = int(a.ex_pos_from_local[int(ex_loc)])
                if name.startswith("w_v2"):
                    self.assertIn(ex_id, active_set)
                by_u.setdefault(int(u_loc), set()).add(ex_id)
            self.assertEqual(len(by_u), 367)
            self.assertTrue(all(len(s) == 10 for s in by_u.values()), f"Duplicate items per user in {name}")

        # Verify DAG has no cycles via Kahn topological sort
        indeg = {k: len(ps) for k, ps in a.prereq_parents.items()}
        nodes = set(a.prereq_parents.keys()) | set(a.prereq_children.keys())
        for n in nodes:
            indeg.setdefault(n, 0)
        q = deque([n for n in nodes if indeg[n] == 0])
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for ch in a.prereq_children.get(cur, []):
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    q.append(ch)
        self.assertEqual(visited, len(nodes), "Cycle detected in mined prerequisite graph")
        self.assertGreaterEqual(len(a.prereq_triples), 50)

    def test_transe_loss_and_grad_exact_parity(self) -> None:
        rng = np.random.default_rng(7)
        e_np = rng.normal(0, 0.2, size=(40, 16)).astype(np.float32)
        r_np = rng.normal(0, 0.2, size=(10, 16)).astype(np.float32)
        h = np.array([1, 3, 5, 7, 9], dtype=np.int64)
        rel = np.array([0, 2, 4, 1, 3], dtype=np.int64)
        t = np.array([11, 13, 15, 17, 19], dtype=np.int64)
        neg = rng.integers(0, 40, size=(5, 6), dtype=np.int64)
        w = np.array([0.4, 0.5, 0.2, 0.8, 0.6], dtype=np.float32)
        has_neg = np.array([True, True, False, True, True], dtype=bool)

        for mode in ("head", "tail"):
            np_loss, ge_np, gr_np = numpy_gradients(e_np.copy(), r_np.copy(), h, rel, t, neg, w, mode, has_negative=has_neg)
            e_t = torch.tensor(e_np, dtype=torch.float32, requires_grad=True)
            r_t = torch.tensor(r_np, dtype=torch.float32, requires_grad=True)
            th_loss = _transe_loss_torch(
                e_t, r_t,
                torch.tensor(h), torch.tensor(rel), torch.tensor(t),
                torch.tensor(neg), torch.tensor(w),
                mode=mode, has_negative=torch.tensor(has_neg),
            )
            th_loss.backward()
            self.assertAlmostEqual(float(th_loss.item()), np_loss, places=5)
            np.testing.assert_allclose(e_t.grad.numpy(), ge_np, atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(r_t.grad.numpy(), gr_np, atol=1e-5, rtol=1e-4)

    def test_valid_frozen_gpu_score_parity(self) -> None:
        a = self.assets
        v = Validation()
        e_s, r_s = model_arrays(42, a.entity_rows)
        # Pad 2 extra relation rows to match UpgradeAssets
        r_pad = np.vstack([r_s.astype(np.float32), np.zeros((2, r_s.shape[1]), dtype=np.float32)])
        cfg = ArmConfig(name="parity_test", query_mode="global112", forgetting_mode="legacy_cancel", device="cpu")
        scores_gpu, diag = evaluate_valid_scores_gpu(a, e_s.astype(np.float32), r_pad, v.pool, cfg)
        np.testing.assert_allclose(scores_gpu, v.old_scores[0], atol=1e-4, rtol=1e-4)
        self.assertLess(abs(diag["ml_in_q_corr_mean"]), 0.15)
        self.assertGreater(diag["ml_out_q_corr_mean"], 0.65)

    def test_out_q_invariance_and_gradient_parity(self) -> None:
        a = self.assets
        rng = np.random.default_rng(123)
        dim = 12
        e0 = rng.normal(0, 0.3, size=(len(a.entity_rows), dim)).astype(np.float64)
        r0 = rng.normal(0, 0.3, size=(a.n_relations, dim)).astype(np.float64)

        item_pos = int(np.flatnonzero(a.q.sum(axis=1) <= 4)[0])
        q_in = set(np.flatnonzero(a.q[item_pos]).tolist())
        parents_of_q = set()
        for k in q_in:
            parents_of_q.update(a.prereq_parents.get(k, []))
        outside_pure = [k for k in range(N_KCS) if k not in q_in and k not in parents_of_q]
        outside_all = [k for k in range(N_KCS) if k not in q_in]

        p_mat_np, p_mask_np = _build_prereq_parent_matrix(a)
        p_mat_t = torch.tensor(p_mat_np, dtype=torch.long)
        p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32)
        kc_local_t = torch.tensor(a.kc_local, dtype=torch.long)
        ex_local_t = torch.tensor(a.ex_local[[item_pos]], dtype=torch.long)
        ml_t = torch.tensor(a.ml_valid[:2], dtype=torch.long)
        pk_t = torch.tensor(a.pk_valid[:2], dtype=torch.long)
        fr_t = torch.tensor(a.fr_valid[:2, [item_pos]], dtype=torch.long)
        frkc_t = torch.tensor(a.frkc_valid[:2], dtype=torch.long)
        iw_t = torch.tensor(a.w_content[[item_pos]], dtype=torch.float32)

        for fmode, hop, wvals in [
            ("kc_anchor", False, (1.0, 1.0, 1.0)),
            ("per_kc_frkc", False, (1.0, 1.0, 1.0)),
            ("per_kc_frkc", True, (1.0, 0.45, 0.45)),
        ]:
            cfg = ArmConfig(
                name="inv_test",
                query_mode="q_content",
                forgetting_mode=fmode,
                w_ml=wvals[0],
                w_pk=wvals[1],
                w_fr=wvals[2],
                use_prereq_hop=hop,
                prereq_hop_weight=0.25,
                device="cpu",
            )
            e_t = torch.tensor(e0, dtype=torch.float32, requires_grad=True)
            r_t = torch.tensor(r0, dtype=torch.float32, requires_grad=True)
            base_s = score_items_q_grounded_torch(
                e_t, r_t, kc_local_t, ex_local_t, iw_t, ml_t, pk_t, fr_t, frkc_t,
                a.rel_rec, a.rel_prereq, cfg, p_mat_t, p_mask_t,
            )

            # Out-of-Q KC entity and student-state perturbation must produce exact 0.0 delta
            e_pert = e0.copy()
            pert_kcs = outside_pure if hop else outside_all
            e_pert[a.kc_local[pert_kcs]] += 3.5
            ml_alt = a.ml_valid[:2].copy()
            pk_alt = a.pk_valid[:2].copy()
            frkc_alt = a.frkc_valid[:2].copy()
            ml_alt[:, pert_kcs] = (ml_alt[:, pert_kcs] + 7) % 101
            pk_alt[:, pert_kcs] = 101 + ((pk_alt[:, pert_kcs] - 101 + 11) % 101)
            frkc_alt[:, pert_kcs] = 202 + ((frkc_alt[:, pert_kcs] - 202 + 13) % 101)
            pert_s = score_items_q_grounded_torch(
                torch.tensor(e_pert, dtype=torch.float32),
                torch.tensor(r0, dtype=torch.float32),
                kc_local_t, ex_local_t, iw_t,
                torch.tensor(ml_alt, dtype=torch.long),
                torch.tensor(pk_alt, dtype=torch.long),
                fr_t,
                torch.tensor(frkc_alt, dtype=torch.long),
                a.rel_rec, a.rel_prereq, cfg, p_mat_t, p_mask_t,
            )
            np.testing.assert_allclose(pert_s.detach().numpy(), base_s.detach().numpy(), atol=1e-6, rtol=0)

            # Finite-difference check on active indices of e
            e_f64 = torch.tensor(e0, dtype=torch.float64, requires_grad=True)
            r_f64 = torch.tensor(r0, dtype=torch.float64, requires_grad=True)
            iw_f64 = iw_t.to(torch.float64)
            p_mask_f64 = p_mask_t.to(torch.float64)
            s_sum = score_items_q_grounded_torch(
                e_f64, r_f64, kc_local_t, ex_local_t, iw_f64, ml_t, pk_t, fr_t, frkc_t,
                a.rel_rec, a.rel_prereq, cfg, p_mat_t, p_mask_f64,
            ).sum()
            s_sum.backward()
            eps = 1e-6
            probe_rows = [int(a.ex_local[item_pos]), int(a.kc_local[next(iter(q_in))])]
            for row in probe_rows:
                for col in (0, 5):
                    ep, em = e0.copy(), e0.copy()
                    ep[row, col] += eps
                    em[row, col] -= eps
                    fp = score_items_q_grounded_torch(
                        torch.tensor(ep, dtype=torch.float64), torch.tensor(r0, dtype=torch.float64),
                        kc_local_t, ex_local_t, iw_f64, ml_t, pk_t, fr_t, frkc_t,
                        a.rel_rec, a.rel_prereq, cfg, p_mat_t, p_mask_f64,
                    ).sum().item()
                    fm = score_items_q_grounded_torch(
                        torch.tensor(em, dtype=torch.float64), torch.tensor(r0, dtype=torch.float64),
                        kc_local_t, ex_local_t, iw_f64, ml_t, pk_t, fr_t, frkc_t,
                        a.rel_rec, a.rel_prereq, cfg, p_mat_t, p_mask_f64,
                    ).sum().item()
                    fd = (fp - fm) / (2.0 * eps)
                    self.assertAlmostEqual(float(e_f64.grad[row, col].item()), fd, places=4)

    def test_train_arm_2step_smoke(self) -> None:
        from tools.kg_core_upgrade.model import train_arm_gpu

        cfg = ArmConfig(
            name="smoke_2step",
            rec_teacher="w_v2_fpkc",
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            w_ml=1.0,
            w_pk=0.45,
            w_fr=0.45,
            use_prereq_hop=True,
            steps=2,
            device="cuda",
        )
        e_np, r_np, meta = train_arm_gpu(self.assets, 42, cfg)
        self.assertEqual(e_np.shape[0], len(self.assets.entity_rows))
        self.assertEqual(r_np.shape[0], self.assets.n_relations)
        self.assertTrue(np.isfinite(meta["mean_base_loss"]))

    def test_w_new_train_suffix_beats_old_w(self) -> None:
        a = self.assets
        data = load_probe_all()
        events = build_events(data)
        w_new_mat = compute_w_new_scores(
            a.q, a.w_content, a.train_mastery, a.train_demand, a.train_efr, a.prereq_parents
        )
        # Exact continuous "old W" teacher used by data.py: -((1 - cos_d) ** 2).
        wn = a.w_content / np.linalg.norm(a.w_content, axis=1, keepdims=True).clip(min=1e-12)
        pn = a.train_demand / np.linalg.norm(a.train_demand, axis=1, keepdims=True).clip(min=1e-12)
        cos_d = pn @ wn.T
        old_w_mat = -((1.0 - cos_d) ** 2)

        # Train-only within-student Bucket 1 (true improvement) vs Bucket 2 AUC on 367 train suffixes
        uid_to_idx = {u: i for i, u in enumerate(a.train_uids)}
        per_uid = {}
        for ev in events:
            if ev["bucket"] in (1, 2):
                per_uid.setdefault(ev["uid"], {1: [], 2: []})[ev["bucket"]].append(ev["item"])

        def pair_auc(mat: np.ndarray) -> float:
            pairs = []
            for uid, grp in per_uid.items():
                if grp[1] and grp[2]:
                    ui = uid_to_idx[uid]
                    s1 = mat[ui, grp[1]]
                    s2 = mat[ui, grp[2]]
                    diff = s1[:, None] - s2[None, :]
                    pairs.append(((diff > 0).astype(np.float64) + 0.5 * (diff == 0)).ravel())
            return float(np.concatenate(pairs).mean())

        w_new_auc = pair_auc(w_new_mat)
        old_w_auc = pair_auc(old_w_mat)
        self.assertGreater(w_new_auc, old_w_auc)
        self.assertGreater(w_new_auc, 0.60)


if __name__ == "__main__":
    unittest.main()
