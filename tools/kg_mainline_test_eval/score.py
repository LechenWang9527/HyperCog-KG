"""Phase 2: Frozen held-out evaluation, FWER correction, and read-only 22-baseline comparison.

Strictly separated from Phase 1 (predict.py):
- Only this module imports HeldOut / Validation / cogeer_acc.
- Never modifies or overwrites runs/kg_edu_baselines_20261124/test/ or runs/embedding_upgrade_test_20261124/.
- In dev55 mode, physically reads ONLY dev55 row indices via mixed_rows (zero access to lock60).
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from tools.cf_baselines.rank import aligned_top
from tools.cogeer_acc.cogeer_acc import evaluate as acc_eval
from tools.embedding_upgrade.data import ROOT, SEM, SOURCE, dictionary, history, mixed_rows
from tools.embedding_upgrade.evaluate import METRICS, PREFIX, Validation, average_ranks
from tools.embedding_upgrade.test_eval import (
    BOOTSTRAP_SEED,
    BOOTSTRAPS,
    CACHE,
    HeldOut,
    REFERENCE,
)
from tools.kg_core_architecture_ab.audit_posthoc import (
    bootstrap_ci,
    compute_dual_aopc_from_arrays,
    full_score_item,
    g_plus_sameq_picks,
    kge_only_rank_picks,
)
from tools.kg_core_upgrade.run_pilot import kge_plus_sameq_picks, raw_kge_picks, summarize_metrics
from tools.kg_edu_baselines.contracts import ALL_22_NAMES
from tools.kg_graph_innovation.kg_builder import REL_HAS_DIFF

from .predict import (
    AuthorizedPrefixFeatures,
    StaticTrainPrior,
    audit_eval_prefix_and_frkc,
    load_authorized_prefix_features,
    load_train_static_prior,
)
from .registry import TrackSpec, sha256_file
from .vault import AuthorizedSplit

EDU_22_TEST_DIR = ROOT / "runs/kg_edu_baselines_20261124/test"
C17_TEST_NPZ = ROOT / "runs/embedding_upgrade_test_20261124/test_results.npz"
PERM_SEED = 20261215
N_PERMS = 10000
K_DELS = (1, 2, 3)


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Exact step-down Holm-Bonferroni FWER-adjusted p-values."""
    if not pvals:
        return {}
    ordered = sorted(pvals.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(ordered)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (key, raw_p) in enumerate(ordered):
        cand = min(1.0, float(raw_p) * (m - rank_idx))
        running_max = max(running_max, cand)
        adjusted[key] = float(running_max)
    return {k: adjusted[k] for k in pvals}


def paired_sign_flip_pvalues(
    plus: np.ndarray, minus: np.ndarray, *, seed: int = PERM_SEED, n_perms: int = N_PERMS
) -> Dict[str, float]:
    """Two-sided paired sign-flip Monte Carlo permutation p-values per metric."""
    diff = np.asarray(plus, dtype=np.float64) - np.asarray(minus, dtype=np.float64)
    n_u = diff.shape[0]
    obs = np.abs(diff.mean(axis=0))
    rng = np.random.default_rng(seed)
    # Draw signs in chunks to keep memory modest
    exceed = np.zeros(len(METRICS), dtype=np.int64)
    chunk = 2000
    done = 0
    while done < n_perms:
        b = min(chunk, n_perms - done)
        signs = rng.choice((-1.0, 1.0), size=(b, n_u))
        perm_means = np.abs((signs @ diff) / float(n_u))
        exceed += (perm_means >= obs[None, :] - 1e-15).sum(axis=0)
        done += b
    return {m: float((exceed[i] + 1) / (n_perms + 1)) for i, m in enumerate(METRICS)}


def compare_with_pvals(v: Validation, plus: np.ndarray, minus: np.ndarray) -> Dict[str, Dict[str, object]]:
    """Combine 10k paired bootstrap 95% CI with two-sided paired sign-flip p-values."""
    base = v.compare(plus, minus)
    pvals = paired_sign_flip_pvalues(plus, minus)
    return {
        m: {
            "delta": base[m]["delta"],
            "ci95": base[m]["ci95"],
            "p_raw": pvals[m],
        }
        for m in METRICS
    }


def attach_holm_adjustments(
    comparisons_by_track: Dict[str, Dict[str, Dict[str, object]]],
    family_track_ids: Sequence[str],
) -> None:
    """Attach Holm-Bonferroni FWER-adjusted p-values across family_track_ids per metric in-place."""
    active = [tid for tid in family_track_ids if tid in comparisons_by_track]
    if not active:
        return
    for metric in METRICS:
        raw_map = {tid: float(comparisons_by_track[tid][metric]["p_raw"]) for tid in active}
        adj_map = holm_bonferroni(raw_map)
        for tid in active:
            comparisons_by_track[tid][metric]["p_holm"] = adj_map[tid]
            comparisons_by_track[tid][metric]["fwer_family_size"] = len(active)


class HeldOutSubset(Validation):
    """Frozen HeldOut evaluator restricted strictly to authorized subset rows (zero Lock60 reads)."""

    def __init__(self, train: Sequence[int], eval_uids: Sequence[int], forbidden_uids: frozenset[int]):
        eval_arr = np.asarray(eval_uids, dtype=np.int64)
        if set(eval_arr.tolist()) & set(forbidden_uids):
            raise PermissionError("HeldOutSubset received forbidden UID")
        self.uids = eval_arr

        # Read ONLY the UID header array from CACHE to locate row positions, then slice eval rows only
        with np.load(CACHE, allow_pickle=False) as z:
            all_test_uids = z["uids"].copy()
            self.pool = z["pool"].copy()
            self.classes = z["Q_class"].copy()
        uid_to_pos = {int(u): idx for idx, u in enumerate(all_test_uids.tolist())}
        row_idx = np.asarray([uid_to_pos[int(u)] for u in eval_arr.tolist()], dtype=np.int64)
        self.test_row_positions = row_idx

        g_sub = mixed_rows(CACHE, row_idx, "G_content")
        self.g_rank = average_ranks(np.round(g_sub, 12))
        self.priority = mixed_rows(CACHE, row_idx, "sameq_priority")
        # old_scores has shape (3, 115, 729); verify via all-rows-safe read only for full115, or slice per seed
        with np.load(CACHE, allow_pickle=False) as z:
            self.old_scores = z["control_P_L1_scores"][:, row_idx, :].copy()
        self.old_top = mixed_rows(CACHE, row_idx, PREFIX + "_Top20")
        self.old_stats = np.stack(
            [mixed_rows(CACHE, row_idx, PREFIX + "_" + m) for m in METRICS], axis=1
        )
        rpa_idx = mixed_rows(CACHE, row_idx, "rpa_reference_indices")
        np.testing.assert_array_equal(mixed_rows(REFERENCE, rpa_idx, "uids"), self.uids)
        self.j = mixed_rows(REFERENCE, rpa_idx, "J_seen")
        self.m = mixed_rows(SOURCE / "baseline_rasch/vectors.npy", self.uids)
        self.p = mixed_rows(SEM / "vectors/control.npy", self.uids)
        self.q = np.loadtxt(ROOT / "data/processed/kg4ex_algebra/Q.csv", delimiter=",", dtype=np.uint8)
        self.n, self.s, self.mean, self.df = history(list(train), eval_arr.tolist())
        self.draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, len(self.uids), size=(BOOTSTRAPS, len(self.uids))
        )
        # Anchor replay check on authorized subset
        np.testing.assert_array_equal(self.rank(self.old_scores), self.old_top)
        np.testing.assert_allclose(self.metric(self.old_top), self.old_stats, rtol=0, atol=1e-13)


def build_frozen_evaluator(split: AuthorizedSplit) -> Tuple[Validation, np.ndarray]:
    """Construct frozen evaluator and return (evaluator, row_positions_in_115_test)."""
    if split.mode == "full115":
        v = HeldOut(list(split.train_uids), list(split.eval_uids))
        np.testing.assert_array_equal(v.rank(v.old_scores), v.old_top)
        np.testing.assert_allclose(v.metric(v.old_top), v.old_stats, rtol=0, atol=1e-13)
        return v, np.arange(len(split.eval_uids), dtype=np.int64)
    v = HeldOutSubset(split.train_uids, split.eval_uids, split.forbidden_uids)
    return v, v.test_row_positions


def _compute_track_dual_aopc(
    spec: TrackSpec,
    e_np: np.ndarray,
    r_np: np.ndarray,
    prior: StaticTrainPrior,
    feats: AuthorizedPrefixFeatures,
    v: Validation,
    scores: np.ndarray,
    rng_seed: int,
    device_str: str = "cuda",
) -> Dict[str, object]:
    """Exact all-branch clean-support dual AOPC (w_content > 0) on test Top-10."""
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    has_parents = prior.p_mask.sum(axis=1) > 0
    pool_pos = {int(eid): i for i, eid in enumerate(v.pool.tolist())}
    top10 = raw_kge_picks(scores, v.pool)[:, :10]
    pool_idx = np.array([[pool_pos[int(it)] for it in row] for row in top10], dtype=np.int64)

    cfg = spec.config_overrides
    w_ml = float(cfg.get("w_ml", 1.0))
    w_pk = float(cfg.get("w_pk", 0.35))
    w_fr = float(cfg.get("w_fr", 0.35))
    w_hop = float(cfg.get("prereq_hop_weight", 0.20))
    w_zpd = float(cfg.get("zpd_branch_weight", 0.0))
    lam = float(cfg["conj_lambda"]) if cfg.get("agg_mode") == "softmin" else None
    tau = float(cfg["conj_tau"]) if cfg.get("agg_mode") == "softmin" else None

    with torch.no_grad():
        e = torch.tensor(e_np, dtype=torch.float32, device=device)
        r = torch.tensor(r_np, dtype=torch.float32, device=device)
        kc_emb = e[torch.tensor(prior.kc_local, dtype=torch.long, device=device)]
        p_mat = torch.tensor(prior.p_mat, dtype=torch.long, device=device)
        p_mask = torch.tensor(prior.p_mask, dtype=torch.float32, device=device)
        rec_v = r[prior.rel_rec]
        ml_t = torch.tensor(feats.ml_ids, dtype=torch.long, device=device)
        pk_t = torch.tensor(feats.pk_ids, dtype=torch.long, device=device)
        fr_t = torch.tensor(feats.frkc_ids, dtype=torch.long, device=device)
        ex_top = e[torch.tensor(prior.ex_local[v.pool[pool_idx]], dtype=torch.long, device=device)]

        aq = (kc_emb[None, :, :] + r[ml_t] + rec_v)[:, None, :, :]
        bq = (kc_emb[None, :, :] + r[pk_t] + rec_v)[:, None, :, :]
        fq = (kc_emb[None, :, :] + r[fr_t] + rec_v)[:, None, :, :]
        p_states = kc_emb[None, :, :] + r[ml_t] + r[prior.rel_prereq] + rec_v
        hq = ((p_states[:, p_mat, :] * p_mask[None, :, :, None]).sum(dim=2))[:, None, :, :]

        ex_q = ex_top[:, :, None, :]
        sm = 12.0 - (aq - ex_q).abs().sum(dim=-1)
        sp = 12.0 - (bq - ex_q).abs().sum(dim=-1)
        sf = 12.0 - (fq - ex_q).abs().sum(dim=-1)
        hop = (12.0 - (hq - ex_q).abs().sum(dim=-1)).cpu().numpy().astype(np.float64)
        vals = (w_ml * sm + w_pk * sp + w_fr * sf).cpu().numpy().astype(np.float64)

        if w_zpd > 0.0:
            ab_t = torch.tensor(feats.ability_lvl_local, dtype=torch.long, device=device)
            zpd_target = (e[ab_t] - r[REL_HAS_DIFF])[:, None, :]
            zpd_all = (12.0 - (zpd_target - ex_top).abs().sum(dim=-1)).cpu().numpy().astype(np.float64)
        else:
            zpd_all = np.zeros((len(v.uids), 10), dtype=np.float64)

    rng = np.random.default_rng(rng_seed)
    per_k: Dict[str, List[float]] = {
        f"{m}_k{k}": [] for m in ("top_del", "bot_lift", "rand_drop", "out_q_leak") for k in K_DELS
    }
    student_top = np.empty(len(v.uids), dtype=np.float64)
    student_bot = np.empty(len(v.uids), dtype=np.float64)
    max_recon_err = 0.0

    for u in range(len(v.uids)):
        w_u = prior.w_content[v.pool][pool_idx[u]].astype(np.float64)
        u_top, u_bot = [], []
        for j, p_idx in enumerate(pool_idx[u]):
            s_rec = full_score_item(
                vals[u, j], w_u[j], hop[u, j], zpd_all[u, j], has_parents, w_hop, w_zpd, lam, tau,
            )
            max_recon_err = max(max_recon_err, abs(s_rec - float(scores[u, p_idx])))
            res = compute_dual_aopc_from_arrays(
                vals[u, j], w_u[j], hop[u, j], zpd_all[u, j], has_parents, w_hop, w_zpd, rng, K_DELS, lam, tau,
            )
            for k in K_DELS:
                if k in res["top_del"]:
                    per_k[f"top_del_k{k}"].append(res["top_del"][k])
                    per_k[f"bot_lift_k{k}"].append(res["bot_lift"][k])
                    per_k[f"rand_drop_k{k}"].append(res["rand_drop"][k])
                    u_top.append(res["top_del"][k] - res["rand_drop"][k])
                    u_bot.append(res["bot_lift"][k] - res["rand_lift"][k])
                if k in res["out_q_leak"]:
                    per_k[f"out_q_leak_k{k}"].append(res["out_q_leak"][k])
        student_top[u] = float(np.mean(u_top)) if u_top else 0.0
        student_bot[u] = float(np.mean(u_bot)) if u_bot else 0.0

    top_mean = float(np.mean([x for k in K_DELS for x in per_k[f"top_del_k{k}"]]))
    bot_mean = float(np.mean([x for k in K_DELS for x in per_k[f"bot_lift_k{k}"]]))
    out_leak = max((max(per_k[f"out_q_leak_k{k}"], default=0.0) for k in K_DELS))
    return {
        "max_recon_err": float(max_recon_err),
        "max_out_q_leak": float(out_leak),
        "top_del_mean": top_mean,
        "bot_lift_mean": bot_mean,
        "bot_to_top_raw": float(bot_mean / max(top_mean, 1e-12)),
        "student_top_gain": student_top,
        "student_bot_gain": student_bot,
    }


def _repeat_rates(top20: np.ndarray, pool: np.ndarray, seen: np.ndarray) -> Tuple[float, float]:
    cols = np.searchsorted(pool, top20)
    chosen = seen[np.arange(len(top20))[:, None], cols]
    return float(chosen[:, :10].mean()), float(chosen.mean())


def _validate_top20(top20: np.ndarray, pool: np.ndarray, excluded: np.ndarray | None = None) -> None:
    cols = np.searchsorted(pool, top20)
    if np.any(cols >= len(pool)) or not np.array_equal(pool[cols], top20):
        raise ValueError("Top20 contains item outside pool_729")
    for row in top20:
        if len(set(row.tolist())) != 20:
            raise ValueError("Top20 contains duplicate item")
    if excluded is not None:
        if np.any(excluded[np.arange(len(top20))[:, None], cols]):
            raise ValueError("Unseen-only Top20 selected an excluded (seen) item")


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    header = ["model", "source", *METRICS, "repeat10", "repeat20", "students"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow([
                row["model"],
                row["source"],
                *(f"{row['metrics'][m]:.6f}" for m in METRICS),
                f"{row['repeat10']:.6f}",
                f"{row['repeat20']:.6f}",
                int(row["students"]),
            ])


def score_and_compare_tracks(
    specs: List[TrackSpec],
    split: AuthorizedSplit,
    mode_dir: Path,
    *,
    root: Path = ROOT,
    device_str: str = "cuda",
) -> Path:
    """Run Phase 2 frozen evaluation across all predicted tracks and build read-only comparison tables."""
    v, row_pos = build_frozen_evaluator(split)
    prior = load_train_static_prior(split.train_uids, root=root)
    np.testing.assert_array_equal(prior.pool, v.pool)
    feats = load_authorized_prefix_features(
        split.train_uids, split.eval_uids, split.forbidden_uids, prior.rid, prior.n_base_entities
    )

    # Load sealed 22-baseline test archives ONLY for authorized row_pos (zero Lock60 reads in dev55)
    edu_all_path = root / "runs/kg_edu_baselines_20261124/test/all-729.npz"
    edu_unseen_path = root / "runs/kg_edu_baselines_20261124/test/unseen-only.npz"
    seen_eval = mixed_rows(edu_unseen_path, row_pos, "excluded_mask").astype(bool)
    all_uids_edu = mixed_rows(edu_all_path, row_pos, "uids")
    np.testing.assert_array_equal(all_uids_edu, v.uids)

    # Verify exact replay of aligned against Codex-17 scores & sealed 22-row test archive
    with np.load(root / "runs/embedding_upgrade_test_20261124/test_results.npz", allow_pickle=False) as c17:
        np.testing.assert_array_equal(c17["uids"][row_pos], v.uids)
        aligned_scores_3s = c17["aligned_scores"][:, row_pos, :].copy()
    aligned_all_top = aligned_top(v, aligned_scores_3s, mask=None, k=20)
    aligned_unseen_top = aligned_top(v, aligned_scores_3s, mask=seen_eval, k=20)
    aligned_all_metrics = v.metric(aligned_all_top)
    aligned_unseen_metrics = v.metric(aligned_unseen_top)
    aligned_raw_metrics = v.metric(raw_kge_picks(aligned_scores_3s.mean(0), v.pool))

    sealed_aligned_all = mixed_rows(edu_all_path, row_pos, "aligned_metrics")
    sealed_aligned_unseen = mixed_rows(edu_unseen_path, row_pos, "aligned_metrics")
    np.testing.assert_allclose(aligned_all_metrics, sealed_aligned_all, rtol=0, atol=1e-13)
    np.testing.assert_allclose(aligned_unseen_metrics, sealed_aligned_unseen, rtol=0, atol=1e-13)

    g_plus_metrics = v.metric(g_plus_sameq_picks(v))

    # Load all 22 sealed baseline rows strictly on authorized row_pos
    sealed_22: Dict[str, Dict[str, Dict[str, object]]] = {"all-729": {}, "unseen-only": {}}
    for proto, path_npz in (("all-729", edu_all_path), ("unseen-only", edu_unseen_path)):
        for name in ALL_22_NAMES:
            m_arr = mixed_rows(path_npz, row_pos, f"{name}_metrics")
            if name == "Random":
                # Expected repeat under protocol
                r10 = float(seen_eval.mean()) if proto == "all-729" else 0.0
                r20 = r10
            else:
                t20 = mixed_rows(path_npz, row_pos, f"{name}_top20")
                r10, r20 = _repeat_rates(t20, v.pool, seen_eval)
                if proto == "unseen-only" and (r10 != 0.0 or r20 != 0.0):
                    raise ValueError(f"Non-zero repeat in sealed unseen-only row {name}")
            sealed_22[proto][name] = {
                "per_user": m_arr,
                "metrics": summarize_metrics(m_arr),
                "repeat10": r10,
                "repeat20": r20,
                "students": int(len(v.uids)),
            }

    # Evaluate each isolated track from its sealed predictions.npz
    track_results: Dict[str, Dict[str, object]] = {}
    track_raw_arr: Dict[str, np.ndarray] = {}
    track_all_arr: Dict[str, np.ndarray] = {}
    track_unseen_arr: Dict[str, np.ndarray] = {}

    for spec in specs:
        track_dir = mode_dir / "tracks" / spec.track_id
        pred_path = track_dir / "predictions.npz"
        manifest_path = track_dir / "track_manifest.json"
        if not pred_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Missing Phase 1 outputs for {spec.track_id} in {track_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if sha256_file(pred_path) != manifest["predictions_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {pred_path}")

        with np.load(pred_path, allow_pickle=False) as pz:
            np.testing.assert_array_equal(pz["uids"], v.uids)
            np.testing.assert_array_equal(pz["pool"], v.pool)
            scores_3s = pz["scores"].copy()

        raw_top = raw_kge_picks(scores_3s.mean(0), v.pool)
        sameq_top = kge_plus_sameq_picks(scores_3s.mean(0), v)
        kge_only_top = kge_only_rank_picks(scores_3s, v)
        full_all_top = aligned_top(v, scores_3s, mask=None, k=20)
        full_unseen_top = aligned_top(v, scores_3s, mask=seen_eval, k=20)

        _validate_top20(raw_top, v.pool)
        _validate_top20(full_all_top, v.pool)
        _validate_top20(full_unseen_top, v.pool, excluded=seen_eval)

        raw_m = v.metric(raw_top)
        sameq_m = v.metric(sameq_top)
        kge_only_m = v.metric(kge_only_top)
        full_all_m = v.metric(full_all_top)
        full_unseen_m = v.metric(full_unseen_top)

        r10_all, r20_all = _repeat_rates(full_all_top, v.pool, seen_eval)
        r10_unseen, r20_unseen = _repeat_rates(full_unseen_top, v.pool, seen_eval)
        if r10_unseen != 0.0 or r20_unseen != 0.0:
            raise AssertionError(f"Unseen-only repeat not zero for {spec.track_id}")

        # Single-seed & leave-one-out sensitivity
        single_seed = {}
        loo_seed = {}
        for idx, seed in enumerate(spec.seeds):
            s_top = aligned_top(v, scores_3s[idx : idx + 1], mask=None, k=20)
            l_idx = [j for j in range(len(spec.seeds)) if j != idx]
            l_top = aligned_top(v, scores_3s[l_idx], mask=None, k=20)
            single_seed[str(seed)] = summarize_metrics(v.metric(s_top))
            loo_seed[str(seed)] = summarize_metrics(v.metric(l_top))

        # Clean-support dual AOPC across all 3 seeds on test Top-10
        ckpt_dir = (root / spec.checkpoint_dir).resolve()
        aopc_list = []
        for idx, seed in enumerate(spec.seeds):
            with np.load(ckpt_dir / f"seed{seed}.npz", allow_pickle=False) as cz:
                e_np = cz["entity"].copy()
                r_np = cz["relation"].copy()
            aopc_list.append(
                _compute_track_dual_aopc(
                    spec, e_np, r_np, prior, feats, v, scores_3s[idx],
                    rng_seed=20261215 + seed, device_str=device_str,
                )
            )
        top_g = np.mean([a["student_top_gain"] for a in aopc_list], axis=0)
        bot_g = np.mean([a["student_bot_gain"] for a in aopc_list], axis=0)
        top_del_m = float(np.mean([a["top_del_mean"] for a in aopc_list]))
        bot_lift_m = float(np.mean([a["bot_lift_mean"] for a in aopc_list]))
        top_gm = float(top_g.mean())
        bot_gm = float(bot_g.mean())
        aopc_summary = {
            "max_recon_err": float(max(a["max_recon_err"] for a in aopc_list)),
            "max_out_q_leak": float(max(a["max_out_q_leak"] for a in aopc_list)),
            "top_del_mean": top_del_m,
            "bot_lift_mean": bot_lift_m,
            "bot_to_top_raw": float(bot_lift_m / max(top_del_m, 1e-12)),
            "top_gain_mean": top_gm,
            "top_gain_ci95": bootstrap_ci(top_g, v.draws),
            "bot_lift_gain_mean": bot_gm,
            "bot_lift_gain_ci95": bootstrap_ci(bot_g, v.draws),
            "bot_to_top_gain": float(bot_gm / max(top_gm, 1e-12)),
        }
        if aopc_summary["max_recon_err"] > 1e-4:
            raise AssertionError(f"AOPC reconstruction error too large for {spec.track_id}: {aopc_summary['max_recon_err']}")
        if aopc_summary["max_out_q_leak"] > 1e-12:
            raise AssertionError(f"OUT_Q leak detected for {spec.track_id}: {aopc_summary['max_out_q_leak']}")

        # Save per-track scored artifacts inside the track's own isolated folder
        scored_npz = track_dir / "scored.npz"
        np.savez_compressed(
            scored_npz,
            uids=v.uids,
            pool=v.pool,
            raw_top20=raw_top,
            raw_metrics=raw_m,
            full_all729_top20=full_all_top,
            full_all729_metrics=full_all_m,
            full_unseen_top20=full_unseen_top,
            full_unseen_metrics=full_unseen_m,
        )

        track_raw_arr[spec.track_id] = raw_m
        track_all_arr[spec.track_id] = full_all_m
        track_unseen_arr[spec.track_id] = full_unseen_m

        track_results[spec.track_id] = {
            "track_id": spec.track_id,
            "display_name": spec.display_name,
            "family": spec.family,
            "is_reference_anchor": spec.is_reference_anchor,
            "notes": spec.notes,
            "config_overrides": spec.config_overrides,
            "raw_kge": summarize_metrics(raw_m),
            "kge_sameq": summarize_metrics(sameq_m),
            "kge_only_rank": summarize_metrics(kge_only_m),
            "full_all729": {
                "metrics": summarize_metrics(full_all_m),
                "repeat10": r10_all,
                "repeat20": r20_all,
                "students": int(len(v.uids)),
            },
            "full_unseen": {
                "metrics": summarize_metrics(full_unseen_m),
                "repeat10": r10_unseen,
                "repeat20": r20_unseen,
                "students": int(len(v.uids)),
            },
            "single_seed_all729": single_seed,
            "leave_one_out_all729": loo_seed,
            "attribution": manifest["attribution_mean"],
            "clean_dual_aopc_3seed": aopc_summary,
            "delta_raw_vs_aligned": compare_with_pvals(v, raw_m, aligned_raw_metrics),
            "delta_all729_vs_aligned": compare_with_pvals(v, full_all_m, aligned_all_metrics),
            "delta_unseen_vs_aligned": compare_with_pvals(v, full_unseen_m, aligned_unseen_metrics),
        }

    # Compute deltas vs Core_Bal035 (when present) and pairwise deltas among candidate tracks
    has_core = "track_00_corebal035" in track_results
    candidate_ids = [s.track_id for s in specs if not s.is_reference_anchor]

    if has_core:
        c_raw = track_raw_arr["track_00_corebal035"]
        c_all = track_all_arr["track_00_corebal035"]
        c_uns = track_unseen_arr["track_00_corebal035"]
        for tid in track_results:
            track_results[tid]["delta_raw_vs_corebal035"] = compare_with_pvals(v, track_raw_arr[tid], c_raw)
            track_results[tid]["delta_all729_vs_corebal035"] = compare_with_pvals(v, track_all_arr[tid], c_all)
            track_results[tid]["delta_unseen_vs_corebal035"] = compare_with_pvals(v, track_unseen_arr[tid], c_uns)

    # Apply Holm-Bonferroni FWER adjustments across the primary candidate family (3 routes)
    attach_holm_adjustments(
        {tid: track_results[tid]["delta_all729_vs_aligned"] for tid in candidate_ids}, candidate_ids
    )
    attach_holm_adjustments(
        {tid: track_results[tid]["delta_unseen_vs_aligned"] for tid in candidate_ids}, candidate_ids
    )
    attach_holm_adjustments(
        {tid: track_results[tid]["delta_raw_vs_aligned"] for tid in candidate_ids}, candidate_ids
    )
    if has_core:
        attach_holm_adjustments(
            {tid: track_results[tid]["delta_all729_vs_corebal035"] for tid in candidate_ids}, candidate_ids
        )
        attach_holm_adjustments(
            {tid: track_results[tid]["delta_unseen_vs_corebal035"] for tid in candidate_ids}, candidate_ids
        )
        attach_holm_adjustments(
            {tid: track_results[tid]["delta_raw_vs_corebal035"] for tid in candidate_ids}, candidate_ids
        )

    # Direct pairwise comparisons among the 3 improvement routes
    pairwise: Dict[str, Dict[str, object]] = {}
    for i in range(len(candidate_ids)):
        for j in range(i + 1, len(candidate_ids)):
            a, b = candidate_ids[i], candidate_ids[j]
            key = f"{b}_minus_{a}"
            pairwise[key] = {
                "raw": compare_with_pvals(v, track_raw_arr[b], track_raw_arr[a]),
                "all729": compare_with_pvals(v, track_all_arr[b], track_all_arr[a]),
                "unseen": compare_with_pvals(v, track_unseen_arr[b], track_unseen_arr[a]),
            }

    # Write per-track summary JSONs inside their isolated track dirs
    for tid, res in track_results.items():
        (mode_dir / "tracks" / tid / "scored_summary.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    # Build read-only merged comparison tables (22 sealed baselines + new frozen tracks)
    comp_dir = mode_dir / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    for proto, track_field in (("all-729", "full_all729"), ("unseen-only", "full_unseen")):
        csv_rows: List[Dict[str, object]] = []
        for name in ALL_22_NAMES:
            r = sealed_22[proto][name]
            csv_rows.append({
                "model": name,
                "source": "sealed_22_20261125",
                "metrics": r["metrics"],
                "repeat10": r["repeat10"],
                "repeat20": r["repeat20"],
                "students": r["students"],
            })
        for spec in specs:
            r = track_results[spec.track_id][track_field]
            csv_rows.append({
                "model": spec.display_name,
                "source": f"mainline_{spec.track_id}",
                "metrics": r["metrics"],
                "repeat10": r["repeat10"],
                "repeat20": r["repeat20"],
                "students": r["students"],
            })
        _write_csv(comp_dir / f"{proto}.csv", csv_rows)

    summary_payload = {
        "mode": split.mode,
        "students": int(len(v.uids)),
        "forbidden_lock_students": int(len(split.forbidden_uids)),
        "pool_size": int(len(v.pool)),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAPS,
        "perm_seed": PERM_SEED,
        "perm_draws": N_PERMS,
        "fwer_method": "Holm-Bonferroni step-down across primary candidate tracks per metric",
        "primary_candidate_tracks": candidate_ids,
        "anchor_replays_verified": {
            "control_P_exact_atol_1e13": True,
            "aligned_all729_exact_atol_1e13": True,
            "aligned_unseen_exact_atol_1e13": True,
            "prefix_and_frkc_audit": feats.prefix_audit,
        },
        "references": {
            "g_content_sameq_all729": summarize_metrics(g_plus_metrics),
            "aligned_raw": summarize_metrics(aligned_raw_metrics),
            "aligned_all729": sealed_22["all-729"]["aligned"]["metrics"],
            "aligned_unseen": sealed_22["unseen-only"]["aligned"]["metrics"],
            "sealed_22_all729": {n: sealed_22["all-729"][n]["metrics"] for n in ALL_22_NAMES},
            "sealed_22_unseen": {n: sealed_22["unseen-only"][n]["metrics"] for n in ALL_22_NAMES},
        },
        "tracks": track_results,
        "pairwise_candidate_deltas": pairwise,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path = comp_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Append immutable evaluation ledger at out_root
    out_root = mode_dir.parent
    ledger_path = out_root / "test_evaluation_ledger.json"
    ledger = (
        json.loads(ledger_path.read_text(encoding="utf-8-sig"))
        if ledger_path.exists()
        else {"policy": "Immutable append-only test evaluation ledger; zero tuning feedback allowed.", "entries": []}
    )
    ledger["entries"].append({
        "round": len(ledger["entries"]) + 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": split.mode,
        "students": int(len(v.uids)),
        "tracks": [s.track_id for s in specs],
        "primary_candidates": candidate_ids,
        "summary_relpath": summary_path.relative_to(root).as_posix(),
        "summary_sha256": sha256_file(summary_path),
    })
    ledger_path.write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Hash all generated artifacts under out_root
    hashes = {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(out_root.rglob("*"))
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    (out_root / "artifact_hashes.json").write_text(
        json.dumps(hashes, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary_path
