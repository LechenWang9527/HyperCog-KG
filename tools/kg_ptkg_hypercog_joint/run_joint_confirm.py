"""Pre-registered 5-arm 3-seed validation confirmation for PTKG_Unified + HyperCog.

Follows a strict two-phase isolation design:
- Phase 1: train all (arm, seed) systems on the 367 training prefixes without
  instantiating Validation() or touching held-out/test artifacts.
- Phase 2: instantiate the frozen Validation() chain and evaluate all 4 ranking
  endpoints, 10k paired bootstrap deltas, clean-support dual AOPC, B1_AUC(367),
  and 20-trial Adebayo relation permutation on seed42.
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

from tools.embedding_upgrade.evaluate import METRICS, Validation
from tools.kg_core_architecture_ab.audit_posthoc import (
    bootstrap_ci,
    compute_dual_aopc_from_arrays,
    full_score_item,
    g_plus_sameq_picks,
    kge_only_rank_picks,
)
from tools.kg_core_upgrade.model import _build_prereq_parent_matrix
from tools.kg_core_upgrade.run_pilot import kge_plus_sameq_picks, raw_kge_picks, summarize_metrics
from tools.kg_graph_innovation.kg_builder import InnovationAssets, REL_HAS_DIFF, load_innovation_assets
from tools.kg_ptkg_hypercog_joint.joint import (
    JointConfig,
    evaluate_valid_joint_gpu,
    score_items_joint_torch,
    train_joint_gpu,
)
from tools.rec_supervision_probe.data import load_all as load_probe_all
from tools.rec_supervision_probe.probe import build_events

DEFAULT_SEEDS = (42, 43, 44)
OUT_DIR = ROOT / "runs/kg_ptkg_hypercog_joint_20261208"
K_DELS = (1, 2, 3)
ADEBAYO_SEED_BASE = 20261127
N_ADEBAYO_TRIALS = 20


def build_joint_systems() -> List[JointConfig]:
    """Pre-registered 5-arm matrix in the shared 1584/415 dictionary universe."""
    mild_lap = dict(
        laplacian_weight=0.015,
        lap_ml_scale=0.5,
        lap_pk_scale=1.5,
        lap_fr_scale=0.5,
        lap_kcfr_scale=1.0,
        lap_lvl_scale=1.0,
    )
    ptkg_unified = dict(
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
        use_diff_anchors=True,
        zpd_branch_weight=0.05,
        **mild_lap,
    )
    return [
        JointConfig(
            name="Joint_00_CoreBal035",
            agg_mode="linear",
            conj_lambda=0.0,
        ),
        JointConfig(
            name="Joint_01_HyperCog_SharpL045",
            agg_mode="softmin",
            conj_lambda=0.45,
            conj_tau=0.8,
        ),
        JointConfig(
            name="Joint_02_PTKG_Unified",
            agg_mode="linear",
            conj_lambda=0.0,
            **ptkg_unified,
        ),
        JointConfig(
            name="Joint_03_Joint_L030",
            agg_mode="softmin",
            conj_lambda=0.30,
            conj_tau=1.5,
            **ptkg_unified,
        ),
        JointConfig(
            name="Joint_04_Joint_SharpL045",
            agg_mode="softmin",
            conj_lambda=0.45,
            conj_tau=0.8,
            **ptkg_unified,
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
        path = ROOT / f"runs/embedding_upgrade_20261124/{group}/seed{seed}/valid.npz"
        with np.load(path, allow_pickle=False) as payload:
            arrs.append(payload["scores"])
    return np.stack(arrs, axis=0)


def _compute_joint_per_kc_arrays(
    assets: InnovationAssets,
    e_np: np.ndarray,
    r_np: np.ndarray,
    cfg: JointConfig,
    user: int,
    item_pool_positions: np.ndarray,
    pool: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-KC values (M, 112), hop matrix (M, 112), and ZPD scalar (M,)."""
    base = assets.base
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        e = torch.tensor(e_np, dtype=torch.float32, device=device)
        r = torch.tensor(r_np, dtype=torch.float32, device=device)
        kc_emb = e[torch.tensor(base.kc_local, dtype=torch.long, device=device)]
        ex_c = e[torch.tensor(base.ex_local[pool[item_pool_positions]], dtype=torch.long, device=device)]
        ml_ids = torch.tensor(base.ml_valid[user], dtype=torch.long, device=device)
        pk_ids = torch.tensor(base.pk_valid[user], dtype=torch.long, device=device)
        fr_src = assets.kcfr_valid_rel if cfg.kcfr_mode == "dedicated" else base.frkc_valid
        fr_ids = torch.tensor(fr_src[user], dtype=torch.long, device=device)
        p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
        p_mat = torch.tensor(p_mat_np, dtype=torch.long, device=device)
        p_mask = torch.tensor(p_mask_np, dtype=torch.float32, device=device)
        rec_v = r[base.rel_rec]

        def _sm(vec: torch.Tensor) -> torch.Tensor:
            return 12.0 - (vec[:, None, :] - ex_c[None, :, :]).abs().sum(dim=-1)

        sm = _sm(kc_emb + r[ml_ids] + rec_v).T
        sp = _sm(kc_emb + r[pk_ids] + rec_v).T
        sf = _sm(kc_emb + r[fr_ids] + rec_v).T
        parent_states = kc_emb + r[ml_ids] + r[base.rel_prereq] + rec_v
        pq_k = (parent_states[p_mat] * p_mask[:, :, None]).sum(dim=1)
        hop = _sm(pq_k).T
        vals = cfg.w_ml * sm + cfg.w_pk * sp + cfg.w_fr * sf
        if cfg.zpd_branch_weight > 0:
            zpd_target = e[int(assets.valid_ability_lvl_local[user])] - r[REL_HAS_DIFF]
            zpd = (12.0 - (zpd_target[None, :] - ex_c).abs().sum(dim=-1)).cpu().numpy().astype(np.float64)
        else:
            zpd = np.zeros((len(item_pool_positions),), dtype=np.float64)
    return vals.cpu().numpy().astype(np.float64), hop.cpu().numpy().astype(np.float64), zpd


def compute_clean_dual_aopc(
    assets: InnovationAssets,
    e_np: np.ndarray,
    r_np: np.ndarray,
    v: Validation,
    scores: np.ndarray,
    cfg: JointConfig,
    rng_seed: int,
) -> Dict[str, object]:
    """All-branch dual AOPC (top deletion + bottleneck lift) on w_content > 0."""
    base = assets.base
    has_parents = _build_prereq_parent_matrix(base)[1].sum(axis=1) > 0
    pool_pos = {int(eid): i for i, eid in enumerate(v.pool.tolist())}
    top10 = raw_kge_picks(scores, v.pool)[:, :10]
    lam = float(cfg.conj_lambda) if cfg.agg_mode == "softmin" else None
    tau = float(cfg.conj_tau) if cfg.agg_mode == "softmin" else None
    rng = np.random.default_rng(rng_seed)

    per_k: Dict[str, List[float]] = {
        f"{m}_k{k}": [] for m in ("top_del", "bot_lift", "rand_drop", "out_q_leak") for k in K_DELS
    }
    student_top = np.empty(len(v.uids), dtype=np.float64)
    student_bot = np.empty(len(v.uids), dtype=np.float64)
    max_recon_err = 0.0

    for u in range(len(v.uids)):
        idxs = np.asarray([pool_pos[int(it)] for it in top10[u]], dtype=np.int64)
        vals, hop, zpd = _compute_joint_per_kc_arrays(assets, e_np, r_np, cfg, u, idxs, v.pool)
        w = base.w_content[v.pool][idxs].astype(np.float64)
        u_top, u_bot = [], []
        for j, p_idx in enumerate(idxs):
            s_rec = full_score_item(
                vals[j], w[j], hop[j], zpd[j], has_parents,
                float(cfg.prereq_hop_weight), float(cfg.zpd_branch_weight), lam, tau,
            )
            max_recon_err = max(max_recon_err, abs(s_rec - float(scores[u, p_idx])))
            res = compute_dual_aopc_from_arrays(
                vals[j], w[j], hop[j], zpd[j], has_parents,
                float(cfg.prereq_hop_weight), float(cfg.zpd_branch_weight),
                rng, K_DELS, lam, tau,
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
    rand_mean = float(np.mean([x for k in K_DELS for x in per_k[f"rand_drop_k{k}"]]))
    out_leak = max((max(per_k[f"out_q_leak_k{k}"], default=0.0) for k in K_DELS))
    return {
        "max_recon_err": float(max_recon_err),
        "top_del_mean": top_mean,
        "bot_lift_mean": bot_mean,
        "rand_drop_mean": rand_mean,
        "bot_to_top_ratio": float(bot_mean / max(top_mean, 1e-12)),
        "max_out_q_leak": float(out_leak),
        "student_top_gain": student_top,
        "student_bot_gain": student_bot,
    }


def compute_b1_auc(assets: InnovationAssets, e_np: np.ndarray, r_np: np.ndarray, cfg: JointConfig, events) -> float:
    """Suffix Bucket-1 vs Bucket-2 discrimination over 367 training students."""
    base = assets.base
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_all_t = torch.tensor(base.ex_local, dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content, dtype=torch.float32, device=device)
    frkc_np = assets.kcfr_train_rel if cfg.kcfr_mode == "dedicated" else base.frkc_train
    ability_t = torch.tensor(assets.at_ability_triples[:, 2], dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)

    with torch.no_grad():
        s_train = score_items_joint_torch(
            e, r, kc_local_t, ex_all_t, item_w_t,
            torch.tensor(base.ml_train, dtype=torch.long, device=device),
            torch.tensor(base.pk_train, dtype=torch.long, device=device),
            torch.tensor(frkc_np, dtype=torch.long, device=device),
            ability_t, base.rel_rec, base.rel_prereq, cfg,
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
    assets: InnovationAssets, e_np: np.ndarray, r_np: np.ndarray, v: Validation, cfg: JointConfig
) -> Dict[str, float]:
    """20-trial relation permutation check on seed42 checkpoint."""
    raw_acc, raw_rpa, full_acc, top_gains = [], [], [], []
    for trial in range(N_ADEBAYO_TRIALS):
        rng = np.random.default_rng(np.random.SeedSequence([ADEBAYO_SEED_BASE, trial]))
        r_perm = r_np.copy()
        r_perm[:] = r_perm[rng.permutation(len(r_perm))]
        sc_p, _ = evaluate_valid_joint_gpu(assets, e_np, r_perm, v.pool, cfg)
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
    parser = argparse.ArgumentParser(description="Pre-registered PTKG_Unified + HyperCog joint confirmation.")
    parser.add_argument("--dry-run", action="store_true", help="Print matrix & verify paths without training.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--skip-adebayo", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    seeds = tuple(int(s) for s in args.seeds)
    systems = build_joint_systems()
    if args.dry_run:
        print(f"=== joint confirmation dry run: {len(systems)} systems x {len(seeds)} seeds ===")
        for cfg in systems:
            print(f"{cfg.name:30s} agg={cfg.agg_mode:7s} lam={cfg.conj_lambda:.2f} tau={cfg.conj_tau:.2f} zpd={cfg.zpd_branch_weight:.2f}")
        checked = 0
        for group in ("aligned", "uniform"):
            for seed in DEFAULT_SEEDS:
                p = ROOT / f"runs/embedding_upgrade_20261124/{group}/seed{seed}/valid.npz"
                assert p.is_file(), f"Missing reference valid.npz: {p}"
                checked += 1
        print(f"verified {checked} historical reference paths")
        print(f"output dir: {OUT_DIR}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    confirm_dir = OUT_DIR / "confirm_3seed"
    confirm_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: load train/valid assets & train every (system, seed) before Validation() exists.
    assets = load_innovation_assets()
    trained = []
    for cfg in systems:
        sys_dir = confirm_dir / cfg.name
        sys_dir.mkdir(parents=True, exist_ok=True)
        seed_records = []
        for seed in seeds:
            e_np, r_np, meta = train_joint_gpu(assets, seed, cfg)
            seed_records.append((seed, e_np, r_np, meta))
        trained.append((cfg, seed_records))

    # Phase 2: construct frozen Validation() chain and run full scoring + audits.
    v = Validation()
    probe_events = build_events(load_probe_all())

    aligned_3s = _load_saved_scores("aligned", seeds)
    uniform_3s = _load_saved_scores("uniform", seeds)
    aligned_raw = v.metric(raw_kge_picks(aligned_3s.mean(0), v.pool))
    aligned_full = v.metric(v.rank(aligned_3s))
    uniform_full = v.metric(v.rank(uniform_3s))
    g_plus_stats = v.metric(g_plus_sameq_picks(v))

    scored_systems = []
    cache_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for cfg, seed_records in trained:
        sys_dir = confirm_dir / cfg.name
        scores_list, meta_list = [], []
        aopc_seeds, b1_list, diag_list = [], [], []
        for seed, e_np, r_np, meta in seed_records:
            scores, diag = evaluate_valid_joint_gpu(assets, e_np, r_np, v.pool, cfg)
            raw_s = v.metric(raw_kge_picks(scores, v.pool))
            full_s = v.metric(v.rank(scores[None, ...]))
            np.savez_compressed(
                sys_dir / f"seed{seed}.npz",
                entity=e_np, relation=r_np, scores=scores, raw_stats=raw_s, full_stats=full_s,
            )
            scores_list.append(scores)
            meta_list.append(meta)
            diag_list.append(diag)
            aopc_seeds.append(compute_clean_dual_aopc(assets, e_np, r_np, v, scores, cfg, rng_seed=20261126 + seed))
            b1_list.append(compute_b1_auc(assets, e_np, r_np, cfg, probe_events))

        sc3 = np.stack(scores_list, axis=0)
        raw_stats = v.metric(raw_kge_picks(sc3.mean(0), v.pool))
        sameq_stats = v.metric(kge_plus_sameq_picks(sc3.mean(0), v))
        kge_only_stats = v.metric(kge_only_rank_picks(sc3, v))
        full_stats = v.metric(v.rank(sc3))
        cache_stats[cfg.name] = (raw_stats, full_stats)

        top_gain_3s = np.mean([a["student_top_gain"] for a in aopc_seeds], axis=0)
        bot_gain_3s = np.mean([a["student_bot_gain"] for a in aopc_seeds], axis=0)
        top_del_mean = float(np.mean([a["top_del_mean"] for a in aopc_seeds]))
        bot_lift_mean = float(np.mean([a["bot_lift_mean"] for a in aopc_seeds]))
        adebayo = (
            None
            if args.skip_adebayo
            else run_adebayo_20(assets, seed_records[0][1], seed_records[0][2], v, cfg)
        )

        scored_systems.append((
            cfg, raw_stats, sameq_stats, kge_only_stats, full_stats,
            meta_list, diag_list, aopc_seeds, top_gain_3s, bot_gain_3s,
            top_del_mean, bot_lift_mean, b1_list, adebayo,
        ))

    core_raw, core_full = cache_stats["Joint_00_CoreBal035"]
    hyp_raw, hyp_full = cache_stats["Joint_01_HyperCog_SharpL045"]
    pt_raw, pt_full = cache_stats["Joint_02_PTKG_Unified"]

    summary = {
        "seeds": list(seeds),
        "references": {
            "g_content_sameq": summarize_metrics(g_plus_stats),
            "uniform_full": summarize_metrics(uniform_full),
            "aligned_raw": summarize_metrics(aligned_raw),
            "aligned_full": summarize_metrics(aligned_full),
        },
        "systems": [],
    }
    for (
        cfg, raw_s, sameq_s, kge_only_s, full_s,
        meta_list, diag_list, aopc_seeds, top_g, bot_g,
        top_del_m, bot_lift_m, b1_list, adebayo,
    ) in scored_systems:
        entry = {
            "name": cfg.name,
            "config": asdict(cfg),
            "train_meta_per_seed": meta_list,
            "pkc_adj_cos_mean": float(np.mean([m["pkc_adj_cos"] for m in meta_list])),
            "raw_kge_3seed_mean_score": summarize_metrics(raw_s),
            "kge_sameq_3seed_mean_score": summarize_metrics(sameq_s),
            "kge_only_rank_3seed_ensemble": summarize_metrics(kge_only_s),
            "full_pipeline_3seed_ensemble": summarize_metrics(full_s),
            "delta_full_vs_aligned": v.compare(full_s, aligned_full),
            "delta_raw_vs_aligned": v.compare(raw_s, aligned_raw),
            "delta_full_vs_corebal035": v.compare(full_s, core_full),
            "delta_raw_vs_corebal035": v.compare(raw_s, core_raw),
            "delta_full_vs_hypercog": v.compare(full_s, hyp_full),
            "delta_raw_vs_hypercog": v.compare(raw_s, hyp_raw),
            "delta_full_vs_ptkg_unified": v.compare(full_s, pt_full),
            "delta_raw_vs_ptkg_unified": v.compare(raw_s, pt_raw),
            "attribution": {
                "ml_in_q_corr_mean": float(np.mean([d["ml_in_q_corr_mean"] for d in diag_list])),
                "ml_out_q_corr_mean": 0.0,
                "ml_in_q_var_share": float(np.mean([d["ml_in_q_var_share"] for d in diag_list])),
            },
            "clean_dual_aopc_3seed": {
                "max_recon_err": float(max(a["max_recon_err"] for a in aopc_seeds)),
                "max_out_q_leak": float(max(a["max_out_q_leak"] for a in aopc_seeds)),
                "top_del_mean": top_del_m,
                "bot_lift_mean": bot_lift_m,
                "bot_to_top_ratio": float(bot_lift_m / max(top_del_m, 1e-12)),
                "top_gain_mean": float(top_g.mean()),
                "top_gain_ci95": bootstrap_ci(top_g, v.draws),
                "bot_lift_gain_mean": float(bot_g.mean()),
                "bot_lift_gain_ci95": bootstrap_ci(bot_g, v.draws),
            },
            "train_suffix_b1_auc_mean": float(np.mean(b1_list)),
            "adebayo_20_seed42": adebayo,
        }
        summary["systems"].append(entry)
        fr, rf = entry["full_pipeline_3seed_ensemble"], entry["raw_kge_3seed_mean_score"]
        df = entry["delta_full_vs_corebal035"]
        dr = entry["delta_raw_vs_corebal035"]
        print(
            f"[{cfg.name:30s}] FULL=({fr['ACC@10']:.4f}/{fr['ACC@20']:.4f} | {fr['RPA@10']:.4f}/{fr['RPA@20']:.4f}) "
            f"RAW=({rf['ACC@10']:.4f}/{rf['ACC@20']:.4f} | {rf['RPA@10']:.4f}/{rf['RPA@20']:.4f}) "
            f"dCoreFULL_ACC10/20=({df['ACC@10']['delta']:+.4f}/{df['ACC@20']['delta']:+.4f}) "
            f"dCoreRAW_RPA10/20=({dr['RPA@10']['delta']:+.4f}/{dr['RPA@20']['delta']:+.4f})",
            flush=True,
        )

    summary_path = OUT_DIR / "confirm_3seed_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    hashes = {
        str(p.relative_to(ROOT)).replace("\\", "/"): _sha256_file(p)
        for p in sorted(OUT_DIR.rglob("*"))
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    (OUT_DIR / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Saved joint confirmation summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
