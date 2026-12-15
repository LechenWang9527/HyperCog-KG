"""Pre-registered 2-arm 3-seed validation confirmation stripping ZPD 0.05 and 21 level anchors from PTKG_Unified.

Strict two-phase isolation on 367 train prefixes and 92 validation students (zero test/HeldOut access):
- Arm A (Strip_00_NoAnchors_NoZPD): PTKG_Unified with use_diff_anchors=False and zpd_branch_weight=0.0
  (keeps StratLap + denoised_covers + coreq/subset aux TransE pool + spectral smoothing; zero extra entities,
   zero scoring-formula modification).
- Arm B (Strip_01_KeepAnchors_NoZPD): PTKG_Unified with use_diff_anchors=True and zpd_branch_weight=0.0
  (keeps 21 difficulty/ability anchors as training-only graph edges; zero scoring-formula modification).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.embedding_upgrade.evaluate import Validation
from tools.kg_core_architecture_ab.audit_posthoc import (
    bootstrap_ci,
    compute_dual_aopc_from_arrays,
    full_score_item,
    g_plus_sameq_picks,
    kge_only_rank_picks,
)
from tools.kg_core_upgrade.model import _build_prereq_parent_matrix
from tools.kg_core_upgrade.run_pilot import kge_plus_sameq_picks, raw_kge_picks, summarize_metrics
from tools.kg_graph_innovation.kg_builder import (
    InnovationAssets,
    N_LVL_BINS,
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
from tools.rec_supervision_probe.data import load_all as load_probe_all
from tools.rec_supervision_probe.probe import build_events

DEFAULT_SEEDS = (42, 43, 44)
OUT_DIR = ROOT / "runs/kg_ptkg_strip_zpd_20261215"
K_DELS = (1, 2, 3)
ADEBAYO_SEED_BASE = 20261127
N_ADEBAYO_TRIALS = 20


def build_strip_systems() -> List[InnovationConfig]:
    """Build the 2 surgical ablation arms peeling ZPD 0.05 and 21 level anchors off PTKG_Unified."""
    mild_lap = dict(
        laplacian_weight=0.015,
        lap_ml_scale=0.5,
        lap_pk_scale=1.5,
        lap_fr_scale=0.5,
        lap_kcfr_scale=1.0,
        lap_lvl_scale=1.0,
    )
    shared = dict(
        rec_mode="old",
        use_denoised_covers=True,
        state_balance_mode="stratified_sqrt",
        use_coreq_edges=True,
        use_subset_edges=True,
        aux_struct_batch=32,
        aux_struct_weight=0.40,
        entity_lap_weight=0.03,
        entity_lap_batch=64,
        use_coreq_spectral=True,
        use_cog_peer_spectral=True,
        zpd_branch_weight=0.0,
        **mild_lap,
    )
    return [
        InnovationConfig(
            name="Strip_00_NoAnchors_NoZPD",
            use_diff_anchors=False,
            **shared,
        ),
        InnovationConfig(
            name="Strip_01_KeepAnchors_NoZPD",
            use_diff_anchors=True,
            **shared,
        ),
    ]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 16):
            digest.update(chunk)
    return digest.hexdigest()


def _initial_anchor_slice(seed: int, dim: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduce exact initial e_lvl and r_tail slices drawn in train_innovation_gpu."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126]))
    scale = 1.0 / np.sqrt(dim)
    _ = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)  # r_covers
    _ = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)  # r_prereq
    r_tail = rng.uniform(-scale, scale, size=(8, dim)).astype(np.float32)
    e_lvl = rng.uniform(-scale, scale, size=(N_LVL_BINS, dim)).astype(np.float32)
    return e_lvl, r_tail


def _load_saved_scores(paths: List[Path]) -> np.ndarray:
    arrs = []
    for path in paths:
        with np.load(path, allow_pickle=False) as payload:
            arrs.append(payload["scores"])
    return np.stack(arrs, axis=0)


def _batched_top10_per_kc(
    assets: InnovationAssets,
    e_np: np.ndarray,
    r_np: np.ndarray,
    cfg: InnovationConfig,
    top10_items: np.ndarray,
    pool_pos: Dict[int, int],
    pool: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized GPU per-KC arrays (92, 10, 112) & indices (92, 10) for fast clean AOPC."""
    base = assets.base
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    pool_idx = np.array([[pool_pos[int(it)] for it in row] for row in top10_items], dtype=np.int64)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)

    with torch.no_grad():
        e = torch.tensor(e_np, dtype=torch.float32, device=device)
        r = torch.tensor(r_np, dtype=torch.float32, device=device)
        kc_emb = e[torch.tensor(base.kc_local, dtype=torch.long, device=device)]
        p_mat = torch.tensor(p_mat_np, dtype=torch.long, device=device)
        p_mask = torch.tensor(p_mask_np, dtype=torch.float32, device=device)
        rec_v = r[base.rel_rec]
        ml_t = torch.tensor(base.ml_valid, dtype=torch.long, device=device)
        pk_t = torch.tensor(base.pk_valid, dtype=torch.long, device=device)
        fr_t = torch.tensor(base.frkc_valid, dtype=torch.long, device=device)
        ex_top = e[torch.tensor(base.ex_local[pool[pool_idx]], dtype=torch.long, device=device)]

        aq = (kc_emb[None, :, :] + r[ml_t] + rec_v)[:, None, :, :]
        bq = (kc_emb[None, :, :] + r[pk_t] + rec_v)[:, None, :, :]
        fq = (kc_emb[None, :, :] + r[fr_t] + rec_v)[:, None, :, :]
        p_states = kc_emb[None, :, :] + r[ml_t] + r[base.rel_prereq] + rec_v
        hq = ((p_states[:, p_mat, :] * p_mask[None, :, :, None]).sum(dim=2))[:, None, :, :]

        ex_q = ex_top[:, :, None, :]
        sm = 12.0 - (aq - ex_q).abs().sum(dim=-1)
        sp = 12.0 - (bq - ex_q).abs().sum(dim=-1)
        sf = 12.0 - (fq - ex_q).abs().sum(dim=-1)
        hop = 12.0 - (hq - ex_q).abs().sum(dim=-1)
        vals = cfg.w_ml * sm + cfg.w_pk * sp + cfg.w_fr * sf
    return vals.cpu().numpy().astype(np.float64), hop.cpu().numpy().astype(np.float64), pool_idx


def compute_clean_dual_aopc(
    assets: InnovationAssets,
    e_np: np.ndarray,
    r_np: np.ndarray,
    v: Validation,
    scores: np.ndarray,
    cfg: InnovationConfig,
    rng_seed: int,
) -> Dict[str, object]:
    """Clean-support dual AOPC (w_content > 0) with exact score reconstruction check."""
    assert cfg.zpd_branch_weight == 0.0, "This runner assumes zpd_branch_weight == 0.0"
    base = assets.base
    has_parents = _build_prereq_parent_matrix(base)[1].sum(axis=1) > 0
    pool_pos = {int(eid): i for i, eid in enumerate(v.pool.tolist())}
    top10 = raw_kge_picks(scores, v.pool)[:, :10]
    vals_all, hop_all, pool_idx = _batched_top10_per_kc(assets, e_np, r_np, cfg, top10, pool_pos, v.pool)
    rng = np.random.default_rng(rng_seed)

    per_k: Dict[str, List[float]] = {
        f"{m}_k{k}": [] for m in ("top_del", "bot_lift", "rand_drop", "out_q_leak") for k in K_DELS
    }
    student_top = np.empty(len(v.uids), dtype=np.float64)
    student_bot = np.empty(len(v.uids), dtype=np.float64)
    max_recon_err = 0.0

    for u in range(len(v.uids)):
        w_u = base.w_content[v.pool][pool_idx[u]].astype(np.float64)
        u_top, u_bot = [], []
        for j, p_idx in enumerate(pool_idx[u]):
            s_rec = full_score_item(
                vals_all[u, j], w_u[j], hop_all[u, j], 0.0, has_parents,
                float(cfg.prereq_hop_weight), 0.0, None, None,
            )
            max_recon_err = max(max_recon_err, abs(s_rec - float(scores[u, p_idx])))
            res = compute_dual_aopc_from_arrays(
                vals_all[u, j], w_u[j], hop_all[u, j], 0.0, has_parents,
                float(cfg.prereq_hop_weight), 0.0, rng, K_DELS, None, None,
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
        "top_del_mean": top_mean,
        "bot_lift_mean": bot_mean,
        "bot_to_top_raw": float(bot_mean / max(top_mean, 1e-12)),
        "max_out_q_leak": float(out_leak),
        "student_top_gain": student_top,
        "student_bot_gain": student_bot,
    }


def compute_b1_auc(
    assets: InnovationAssets, e_np: np.ndarray, r_np: np.ndarray, cfg: InnovationConfig, events
) -> float:
    """Suffix Bucket-1 vs Bucket-2 discrimination over 367 training students."""
    base = assets.base
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    with torch.no_grad():
        s_train = score_items_innovation_torch(
            e, r,
            torch.tensor(base.kc_local, dtype=torch.long, device=device),
            torch.tensor(base.ex_local, dtype=torch.long, device=device),
            torch.tensor(base.w_content, dtype=torch.float32, device=device),
            torch.tensor(base.ml_train, dtype=torch.long, device=device),
            torch.tensor(base.pk_train, dtype=torch.long, device=device),
            torch.tensor(base.frkc_train, dtype=torch.long, device=device),
            torch.tensor(assets.at_ability_triples[:, 2], dtype=torch.long, device=device),
            base.rel_rec, base.rel_prereq, cfg,
            torch.tensor(p_mat_np, dtype=torch.long, device=device),
            torch.tensor(p_mask_np, dtype=torch.float32, device=device),
        ).cpu().numpy()

    uid_to_idx = {u: i for i, u in enumerate(base.train_uids)}
    per_uid: Dict[int, Dict[int, List[int]]] = {}
    for ev in events:
        if ev["bucket"] in (1, 2):
            per_uid.setdefault(ev["uid"], {1: [], 2: []})[ev["bucket"]].append(ev["item"])
    pair_aucs = []
    for uid, grp in per_uid.items():
        if grp[1] and grp[2]:
            ui = uid_to_idx[uid]
            diff = s_train[ui, grp[1]][:, None] - s_train[ui, grp[2]][None, :]
            pair_aucs.append(((diff > 0).astype(np.float64) + 0.5 * (diff == 0)).ravel())
    return float(np.concatenate(pair_aucs).mean()) if pair_aucs else 0.5


def run_adebayo_20(
    assets: InnovationAssets, e_np: np.ndarray, r_np: np.ndarray, v: Validation, cfg: InnovationConfig
) -> Dict[str, float]:
    """20-trial relation permutation check on seed42 checkpoint."""
    raw_acc, raw_rpa, full_acc, top_gains = [], [], [], []
    for trial in range(N_ADEBAYO_TRIALS):
        rng = np.random.default_rng(np.random.SeedSequence([ADEBAYO_SEED_BASE, trial]))
        r_perm = r_np.copy()
        r_perm[:] = r_perm[rng.permutation(len(r_perm))]
        sc_p, _ = evaluate_valid_innovation_gpu(assets, e_np, r_perm, v.pool, cfg)
        rm = summarize_metrics(v.metric(raw_kge_picks(sc_p, v.pool)))
        fm = summarize_metrics(v.metric(v.rank(sc_p[None, ...])))
        aopc = compute_clean_dual_aopc(assets, e_np, r_perm, v, sc_p, cfg, rng_seed=ADEBAYO_SEED_BASE + trial)
        raw_acc.append(rm["ACC@10"])
        raw_rpa.append(rm["RPA@10"])
        full_acc.append(fm["ACC@10"])
        top_gains.append(float(aopc["student_top_gain"].mean()))
    return {
        "n_trials": N_ADEBAYO_TRIALS,
        "raw_acc10_mean": float(np.mean(raw_acc)),
        "raw_acc10_std": float(np.std(raw_acc, ddof=0)),
        "raw_rpa10_mean": float(np.mean(raw_rpa)),
        "raw_rpa10_std": float(np.std(raw_rpa, ddof=0)),
        "full_acc10_mean": float(np.mean(full_acc)),
        "full_acc10_std": float(np.std(full_acc, ddof=0)),
        "clean_aopc_top_gain_mean": float(np.mean(top_gains)),
        "clean_aopc_top_gain_std": float(np.std(top_gains, ddof=0)),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2-arm 3-seed confirmation stripping ZPD 0.05 & 21 level anchors.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--skip-adebayo", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    seeds = tuple(int(s) for s in args.seeds)
    systems = build_strip_systems()
    ref_paths = {
        "aligned": [ROOT / f"runs/embedding_upgrade_20261124/aligned/seed{s}/valid.npz" for s in seeds],
        "Core_Bal035": [ROOT / f"runs/kg_graph_innovation_20261127/confirm_3seed/Core_Bal035/seed{s}.npz" for s in seeds],
        "PTKG_Unified": [ROOT / f"runs/kg_graph_innovation_20261127/confirm_3seed/PTKG_Unified/seed{s}.npz" for s in seeds],
        "Clean_03_PurePTKG_CoreqPeer": [
            ROOT / f"runs/kg_clean_ptkg_20261210/confirm_3seed/Clean_03_PurePTKG_CoreqPeer/seed{s}.npz" for s in seeds
        ],
    }

    if args.dry_run:
        print(f"=== Strip-ZPD dry run: {len(systems)} systems x {len(seeds)} seeds ===")
        for cfg in systems:
            print(
                f"{cfg.name:30s} diffAnc={cfg.use_diff_anchors} zpdW={cfg.zpd_branch_weight:.2f} "
                f"auxB={cfg.aux_struct_batch} denCov={cfg.use_denoised_covers} "
                f"coreq={cfg.use_coreq_edges} sub={cfg.use_subset_edges}"
            )
        for name, plist in ref_paths.items():
            for p in plist:
                assert p.is_file(), f"Missing ref valid file: {p}"
            print(f"verified {len(plist)} valid reference files for {name}")
        print(f"output dir: {OUT_DIR}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    confirm_dir = OUT_DIR / "confirm_3seed"
    confirm_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: strictly train all (arm, seed) before instantiating Validation()
    assets = load_innovation_assets()
    n_base = len(assets.base.entity_rows)
    trained = []
    for cfg in systems:
        recs = []
        for seed in seeds:
            e_np, r_np, meta = train_innovation_gpu(assets, seed, cfg)
            e_lvl_init, r_tail_init = _initial_anchor_slice(seed, e_np.shape[1])
            meta["lvl_anchor_max_abs_delta"] = float(np.max(np.abs(e_np[n_base:] - e_lvl_init)))
            meta["has_diff_rel_max_abs_delta"] = float(
                np.max(np.abs(r_np[REL_HAS_DIFF] - r_tail_init[REL_HAS_DIFF - 407]))
            )
            meta["at_ability_rel_max_abs_delta"] = float(
                np.max(np.abs(r_np[REL_AT_ABILITY] - r_tail_init[REL_AT_ABILITY - 407]))
            )
            recs.append((seed, e_np, r_np, meta))
            print(
                f"[TRAIN {cfg.name:28s} seed={seed}] time={meta['train_seconds']:.1f}s "
                f"pkcCos={meta['pkc_adj_cos']:.4f} lvl_delta={meta['lvl_anchor_max_abs_delta']:.2e}",
                flush=True,
            )
        trained.append((cfg, recs))

    # Phase 2: frozen evaluation & audits
    v = Validation()
    probe_events = build_events(load_probe_all())
    g_plus_stats = v.metric(g_plus_sameq_picks(v))

    ref_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ref_summary: Dict[str, Dict[str, Dict[str, float]]] = {
        "g_content_sameq": {"full": summarize_metrics(g_plus_stats)}
    }
    for name, plist in ref_paths.items():
        sc3 = _load_saved_scores(plist)
        r_st = v.metric(raw_kge_picks(sc3.mean(0), v.pool))
        f_st = v.metric(v.rank(sc3))
        ref_stats[name] = (r_st, f_st)
        ref_summary[name] = {"raw": summarize_metrics(r_st), "full": summarize_metrics(f_st)}

    core_raw, core_full = ref_stats["Core_Bal035"]
    ptkg_raw, ptkg_full = ref_stats["PTKG_Unified"]
    clean_raw, clean_full = ref_stats["Clean_03_PurePTKG_CoreqPeer"]
    aligned_raw, aligned_full = ref_stats["aligned"]

    summary = {"seeds": list(seeds), "references": ref_summary, "systems": []}
    arm_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for cfg, recs in trained:
        sys_dir = confirm_dir / cfg.name
        sys_dir.mkdir(parents=True, exist_ok=True)
        scores_list, meta_list, diag_list, aopc_list, b1_list = [], [], [], [], []
        for seed, e_np, r_np, meta in recs:
            sc, diag = evaluate_valid_innovation_gpu(assets, e_np, r_np, v.pool, cfg)
            raw_s = v.metric(raw_kge_picks(sc, v.pool))
            full_s = v.metric(v.rank(sc[None, ...]))
            np.savez_compressed(
                sys_dir / f"seed{seed}.npz",
                entity=e_np, relation=r_np, scores=sc, raw_stats=raw_s, full_stats=full_s,
            )
            scores_list.append(sc)
            meta_list.append(meta)
            diag_list.append(diag)
            aopc_list.append(compute_clean_dual_aopc(assets, e_np, r_np, v, sc, cfg, rng_seed=20261126 + seed))
            b1_list.append(compute_b1_auc(assets, e_np, r_np, cfg, probe_events))

        sc3 = np.stack(scores_list, axis=0)
        raw_s = v.metric(raw_kge_picks(sc3.mean(0), v.pool))
        sameq_s = v.metric(kge_plus_sameq_picks(sc3.mean(0), v))
        kge_only_s = v.metric(kge_only_rank_picks(sc3, v))
        full_s = v.metric(v.rank(sc3))
        arm_stats[cfg.name] = (raw_s, full_s)

        top_g = np.mean([a["student_top_gain"] for a in aopc_list], axis=0)
        bot_g = np.mean([a["student_bot_gain"] for a in aopc_list], axis=0)
        top_del_m = float(np.mean([a["top_del_mean"] for a in aopc_list]))
        bot_lift_m = float(np.mean([a["bot_lift_mean"] for a in aopc_list]))
        top_gm = float(top_g.mean())
        bot_gm = float(bot_g.mean())
        adebayo = None if args.skip_adebayo else run_adebayo_20(assets, recs[0][1], recs[0][2], v, cfg)

        entry = {
            "name": cfg.name,
            "config": asdict(cfg),
            "train_meta_per_seed": meta_list,
            "pkc_adj_cos_mean": float(np.mean([m["pkc_adj_cos"] for m in meta_list])),
            "lvl_anchor_max_abs_delta_across_seeds": float(max(m["lvl_anchor_max_abs_delta"] for m in meta_list)),
            "raw_kge_3seed_mean_score": summarize_metrics(raw_s),
            "kge_sameq_3seed_mean_score": summarize_metrics(sameq_s),
            "kge_only_rank_3seed_ensemble": summarize_metrics(kge_only_s),
            "full_pipeline_3seed_ensemble": summarize_metrics(full_s),
            "delta_full_vs_corebal035": v.compare(full_s, core_full),
            "delta_raw_vs_corebal035": v.compare(raw_s, core_raw),
            "delta_full_vs_ptkg_unified": v.compare(full_s, ptkg_full),
            "delta_raw_vs_ptkg_unified": v.compare(raw_s, ptkg_raw),
            "delta_full_vs_clean03": v.compare(full_s, clean_full),
            "delta_raw_vs_clean03": v.compare(raw_s, clean_raw),
            "delta_full_vs_aligned": v.compare(full_s, aligned_full),
            "delta_raw_vs_aligned": v.compare(raw_s, aligned_raw),
            "attribution": {
                "ml_in_q_corr_mean": float(np.mean([d["ml_in_q_corr_mean"] for d in diag_list])),
                "ml_out_q_corr_mean": 0.0,
                "ml_in_q_var_share": float(np.mean([d["ml_in_q_var_share"] for d in diag_list])),
            },
            "clean_dual_aopc_3seed": {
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
            },
            "train_suffix_b1_auc_mean": float(np.mean(b1_list)),
            "adebayo_20_seed42": adebayo,
        }
        summary["systems"].append(entry)
        fr, rf = entry["full_pipeline_3seed_ensemble"], entry["raw_kge_3seed_mean_score"]
        df, dr = entry["delta_full_vs_corebal035"], entry["delta_raw_vs_corebal035"]
        duf, dur = entry["delta_full_vs_ptkg_unified"], entry["delta_raw_vs_ptkg_unified"]
        print(
            f"[{cfg.name:28s}] FULL=({fr['ACC@10']:.4f}/{fr['ACC@20']:.4f}|{fr['RPA@10']:.4f}/{fr['RPA@20']:.4f}) "
            f"RAW=({rf['ACC@10']:.4f}/{rf['ACC@20']:.4f}|{rf['RPA@10']:.4f}/{rf['RPA@20']:.4f}) "
            f"vsCore FULL=({df['ACC@10']['delta']:+.4f}/{df['ACC@20']['delta']:+.4f}|{df['RPA@10']['delta']:+.4f}/{df['RPA@20']['delta']:+.4f}) "
            f"vsCore RAW=({dr['ACC@10']['delta']:+.4f}/{dr['ACC@20']['delta']:+.4f}|{dr['RPA@10']['delta']:+.4f}/{dr['RPA@20']['delta']:+.4f}) "
            f"vsPTKG FULL=({duf['ACC@10']['delta']:+.4f}/{duf['ACC@20']['delta']:+.4f}|{duf['RPA@10']['delta']:+.4f}/{duf['RPA@20']['delta']:+.4f}) "
            f"vsPTKG RAW=({dur['ACC@10']['delta']:+.4f}/{dur['ACC@20']['delta']:+.4f}|{dur['RPA@10']['delta']:+.4f}/{dur['RPA@20']['delta']:+.4f})",
            flush=True,
        )

    if "Strip_00_NoAnchors_NoZPD" in arm_stats and "Strip_01_KeepAnchors_NoZPD" in arm_stats:
        s0_r, s0_f = arm_stats["Strip_00_NoAnchors_NoZPD"]
        s1_r, s1_f = arm_stats["Strip_01_KeepAnchors_NoZPD"]
        summary["direct_strip01_minus_strip00"] = {
            "raw": v.compare(s1_r, s0_r),
            "full": v.compare(s1_f, s0_f),
        }

    out_json = OUT_DIR / "confirm_3seed_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    hashes = {
        str(p.relative_to(ROOT)).replace("\\", "/"): _sha256_file(p)
        for p in sorted(OUT_DIR.rglob("*"))
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    (OUT_DIR / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Saved Strip-ZPD confirmation summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()

