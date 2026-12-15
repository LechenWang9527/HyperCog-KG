"""3-seed (42, 43, 44) validation confirmation for minimal PurePTKG (1563x306)."""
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
from tools.kg_clean_ptkg.clean_ptkg import (
    CleanPTKGConfig,
    evaluate_valid_clean_ptkg_gpu,
    to_arm_config,
    train_clean_ptkg_gpu,
)
from tools.kg_core_architecture_ab.audit_posthoc import (
    bootstrap_ci,
    compute_dual_aopc_from_arrays,
    full_score_item,
    g_plus_sameq_picks,
    kge_only_rank_picks,
)
from tools.kg_core_upgrade.model import _build_prereq_parent_matrix, score_items_q_grounded_torch
from tools.kg_core_upgrade.run_pilot import kge_plus_sameq_picks, raw_kge_picks, summarize_metrics
from tools.kg_graph_innovation.kg_builder import InnovationAssets, load_innovation_assets
from tools.rec_supervision_probe.data import load_all as load_probe_all
from tools.rec_supervision_probe.probe import build_events

DEFAULT_SEEDS = (42, 43, 44)
OUT_DIR = ROOT / "runs/kg_clean_ptkg_20261210"
K_DELS = (1, 2, 3)
ADEBAYO_SEED_BASE = 20261127
N_ADEBAYO_TRIALS = 20


def build_clean_systems() -> List[CleanPTKGConfig]:
    """Minimal graph-only progression cleanly isolated from ZPD & SoftMin."""
    smooth = dict(
        state_balance_mode="stratified_sqrt",
        laplacian_weight=0.015,
        lap_ml_scale=0.5,
        lap_pk_scale=1.5,
        lap_fr_scale=0.5,
        use_denoised_covers=True,
    )
    return [
        CleanPTKGConfig(name="Clean_00_CoreBal035"),
        CleanPTKGConfig(name="Clean_01_StratLap_DenCov", **smooth),
        CleanPTKGConfig(
            name="Clean_02_PurePTKG_CoreqOnly",
            entity_lap_weight=0.03,
            entity_lap_batch=64,
            use_coreq_spectral=True,
            **smooth,
        ),
        CleanPTKGConfig(
            name="Clean_03_PurePTKG_CoreqPeer",
            entity_lap_weight=0.03,
            entity_lap_batch=64,
            use_coreq_spectral=True,
            use_cog_peer_spectral=True,
            **smooth,
        ),
    ]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 16):
            digest.update(chunk)
    return digest.hexdigest()


def _load_saved_scores(group: str, seeds: Tuple[int, ...]) -> np.ndarray:
    arrs = []
    for seed in seeds:
        with np.load(ROOT / f"runs/embedding_upgrade_20261124/{group}/seed{seed}/valid.npz", allow_pickle=False) as z:
            arrs.append(z["scores"])
    return np.stack(arrs, axis=0)


def _batched_top10_per_kc(
    assets: InnovationAssets,
    e_np: np.ndarray,
    r_np: np.ndarray,
    cfg: CleanPTKGConfig,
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
        ex_top = e[torch.tensor(base.ex_local[pool[pool_idx]], dtype=torch.long, device=device)]  # (U, 10, D)

        aq = (kc_emb[None, :, :] + r[ml_t] + rec_v)[:, None, :, :]      # (U, 1, 112, D)
        bq = (kc_emb[None, :, :] + r[pk_t] + rec_v)[:, None, :, :]
        fq = (kc_emb[None, :, :] + r[fr_t] + rec_v)[:, None, :, :]
        p_states = kc_emb[None, :, :] + r[ml_t] + r[base.rel_prereq] + rec_v
        hq = ((p_states[:, p_mat, :] * p_mask[None, :, :, None]).sum(dim=2))[:, None, :, :]

        ex_q = ex_top[:, :, None, :]                                     # (U, 10, 1, D)
        sm = 12.0 - (aq - ex_q).abs().sum(dim=-1)                        # (U, 10, 112)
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
    cfg: CleanPTKGConfig,
    rng_seed: int,
) -> Dict[str, object]:
    """Fast vectorized per-KC prep + clean-support dual AOPC (w_content > 0)."""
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


def compute_b1_auc(assets: InnovationAssets, e_np: np.ndarray, r_np: np.ndarray, cfg: CleanPTKGConfig, events) -> float:
    base = assets.base
    arm_cfg = to_arm_config(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    with torch.no_grad():
        s_train = score_items_q_grounded_torch(
            e, r,
            torch.tensor(base.kc_local, dtype=torch.long, device=device),
            torch.tensor(base.ex_local, dtype=torch.long, device=device),
            torch.tensor(base.w_content, dtype=torch.float32, device=device),
            torch.tensor(base.ml_train, dtype=torch.long, device=device),
            torch.tensor(base.pk_train, dtype=torch.long, device=device),
            torch.tensor(base.fr_train, dtype=torch.long, device=device),
            torch.tensor(base.frkc_train, dtype=torch.long, device=device),
            base.rel_rec, base.rel_prereq, arm_cfg,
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
    assets: InnovationAssets, e_np: np.ndarray, r_np: np.ndarray, v: Validation, cfg: CleanPTKGConfig
) -> Dict[str, float]:
    raw_acc, raw_rpa, full_acc, top_gains = [], [], [], []
    for trial in range(N_ADEBAYO_TRIALS):
        rng = np.random.default_rng(np.random.SeedSequence([ADEBAYO_SEED_BASE, trial]))
        r_perm = r_np.copy()
        r_perm[:] = r_perm[rng.permutation(len(r_perm))]
        sc_p, _ = evaluate_valid_clean_ptkg_gpu(assets, e_np, r_perm, v.pool, cfg)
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
    p = argparse.ArgumentParser(description="Minimal 4-arm 3-seed confirmation for PurePTKG.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--skip-adebayo", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    seeds = tuple(int(s) for s in args.seeds)
    systems = build_clean_systems()
    if args.dry_run:
        print(f"=== PurePTKG dry run: {len(systems)} systems x {len(seeds)} seeds (1563x306) ===")
        for cfg in systems:
            print(f"{cfg.name:30s} bal={cfg.state_balance_mode:15s} lap={cfg.laplacian_weight:.3f} den={cfg.use_denoised_covers} spec_coreq={cfg.use_coreq_spectral} spec_peer={cfg.use_cog_peer_spectral}")
        checked = 0
        for g in ("aligned", "uniform"):
            for s in DEFAULT_SEEDS:
                p = ROOT / f"runs/embedding_upgrade_20261124/{g}/seed{s}/valid.npz"
                assert p.is_file(), f"Missing: {p}"
                checked += 1
        print(f"verified {checked} reference valid.npz paths")
        print(f"output dir: {OUT_DIR}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    confirm_dir = OUT_DIR / "confirm_3seed"
    confirm_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: train all (system, seed) before instantiating Validation()
    assets = load_innovation_assets()
    trained = []
    for cfg in systems:
        recs = []
        for seed in seeds:
            e_np, r_np, meta = train_clean_ptkg_gpu(assets, seed, cfg)
            recs.append((seed, e_np, r_np, meta))
        trained.append((cfg, recs))

    # Phase 2: frozen evaluation & audits
    v = Validation()
    probe_events = build_events(load_probe_all())
    aligned_3s = _load_saved_scores("aligned", seeds)
    aligned_raw = v.metric(raw_kge_picks(aligned_3s.mean(0), v.pool))
    aligned_full = v.metric(v.rank(aligned_3s))
    g_plus_stats = v.metric(g_plus_sameq_picks(v))

    scored = []
    cache_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for cfg, recs in trained:
        sys_dir = confirm_dir / cfg.name
        sys_dir.mkdir(parents=True, exist_ok=True)
        scores_list, meta_list, diag_list, aopc_list, b1_list = [], [], [], [], []
        for seed, e_np, r_np, meta in recs:
            sc, diag = evaluate_valid_clean_ptkg_gpu(assets, e_np, r_np, v.pool, cfg)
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
        cache_stats[cfg.name] = (raw_s, full_s)

        top_g = np.mean([a["student_top_gain"] for a in aopc_list], axis=0)
        bot_g = np.mean([a["student_bot_gain"] for a in aopc_list], axis=0)
        adebayo = None if args.skip_adebayo else run_adebayo_20(assets, recs[0][1], recs[0][2], v, cfg)
        scored.append((cfg, raw_s, sameq_s, kge_only_s, full_s, meta_list, diag_list, aopc_list, top_g, bot_g, b1_list, adebayo))

    core_raw, core_full = cache_stats["Clean_00_CoreBal035"]
    summary = {
        "seeds": list(seeds),
        "references": {
            "g_content_sameq": summarize_metrics(g_plus_stats),
            "aligned_raw": summarize_metrics(aligned_raw),
            "aligned_full": summarize_metrics(aligned_full),
        },
        "systems": [],
    }
    for cfg, raw_s, sameq_s, kge_only_s, full_s, metas, diags, aopcs, top_g, bot_g, b1s, ad in scored:
        top_del_m = float(np.mean([a["top_del_mean"] for a in aopcs]))
        bot_lift_m = float(np.mean([a["bot_lift_mean"] for a in aopcs]))
        top_gm = float(top_g.mean())
        bot_gm = float(bot_g.mean())
        entry = {
            "name": cfg.name,
            "config": asdict(cfg),
            "train_meta_per_seed": metas,
            "pkc_adj_cos_mean": float(np.mean([m["pkc_adj_cos"] for m in metas])),
            "raw_kge_3seed_mean_score": summarize_metrics(raw_s),
            "kge_sameq_3seed_mean_score": summarize_metrics(sameq_s),
            "kge_only_rank_3seed_ensemble": summarize_metrics(kge_only_s),
            "full_pipeline_3seed_ensemble": summarize_metrics(full_s),
            "delta_full_vs_aligned": v.compare(full_s, aligned_full),
            "delta_raw_vs_aligned": v.compare(raw_s, aligned_raw),
            "delta_full_vs_corebal035": v.compare(full_s, core_full),
            "delta_raw_vs_corebal035": v.compare(raw_s, core_raw),
            "attribution": {
                "ml_in_q_corr_mean": float(np.mean([d["ml_in_q_corr_mean"] for d in diags])),
                "ml_out_q_corr_mean": 0.0,
                "ml_in_q_var_share": float(np.mean([d["ml_in_q_var_share"] for d in diags])),
            },
            "clean_dual_aopc_3seed": {
                "max_recon_err": float(max(a["max_recon_err"] for a in aopcs)),
                "max_out_q_leak": float(max(a["max_out_q_leak"] for a in aopcs)),
                "top_del_mean": top_del_m,
                "bot_lift_mean": bot_lift_m,
                "bot_to_top_raw": float(bot_lift_m / max(top_del_m, 1e-12)),
                "top_gain_mean": top_gm,
                "top_gain_ci95": bootstrap_ci(top_g, v.draws),
                "bot_lift_gain_mean": bot_gm,
                "bot_lift_gain_ci95": bootstrap_ci(bot_g, v.draws),
                "bot_to_top_gain": float(bot_gm / max(top_gm, 1e-12)),
            },
            "train_suffix_b1_auc_mean": float(np.mean(b1s)),
            "adebayo_20_seed42": ad,
        }
        summary["systems"].append(entry)
        fr, rf = entry["full_pipeline_3seed_ensemble"], entry["raw_kge_3seed_mean_score"]
        df, dr = entry["delta_full_vs_corebal035"], entry["delta_raw_vs_corebal035"]
        print(
            f"[{cfg.name:28s}] FULL=({fr['ACC@10']:.4f}/{fr['ACC@20']:.4f}|{fr['RPA@10']:.4f}/{fr['RPA@20']:.4f}) "
            f"RAW=({rf['ACC@10']:.4f}/{rf['ACC@20']:.4f}|{rf['RPA@10']:.4f}/{rf['RPA@20']:.4f}) "
            f"dFULL=({df['ACC@10']['delta']:+.4f}/{df['ACC@20']['delta']:+.4f}|{df['RPA@10']['delta']:+.4f}/{df['RPA@20']['delta']:+.4f}) "
            f"dRAW=({dr['ACC@10']['delta']:+.4f}/{dr['ACC@20']['delta']:+.4f}|{dr['RPA@10']['delta']:+.4f}/{dr['RPA@20']['delta']:+.4f}) "
            f"pkcCos={entry['pkc_adj_cos_mean']:.3f}",
            flush=True,
        )

    out_json = OUT_DIR / "confirm_3seed_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    hashes = {
        str(p.relative_to(ROOT)).replace("\\", "/"): _sha256_file(p)
        for p in sorted(OUT_DIR.rglob("*"))
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    (OUT_DIR / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Saved PurePTKG confirmation summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
