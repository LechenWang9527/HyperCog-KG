"""3-seed (42, 43, 44) confirmation, 10,000-bootstrap CIs, and non-circular faithfulness audits."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.embedding_upgrade.evaluate import METRICS, Validation
from tools.kg_core_upgrade.data import UpgradeAssets, load_upgrade_assets
from tools.kg_core_upgrade.model import ArmConfig, evaluate_valid_scores_gpu, train_arm_gpu
from tools.kg_core_upgrade.run_pilot import (
    compute_train_suffix_bucket_auc,
    kge_plus_sameq_picks,
    raw_kge_picks,
    summarize_metrics,
)
from tools.rec_supervision_probe.data import load_all as load_probe_all
from tools.rec_supervision_probe.probe import build_events

SEEDS = (42, 43, 44)
OUT_DIR = ROOT / "runs/kg_core_upgrade_20261126"


def build_confirm_arms() -> List[ArmConfig]:
    return [
        ArmConfig(
            name="Control_384_8neg",
            rec_teacher="old", use_covers_edges=False, use_prereq_edges=False,
            query_mode="global112", forgetting_mode="legacy_cancel",
            steps=384, align_num_negs=8,
        ),
        ArmConfig(
            name="Core_Bal035",
            rec_teacher="old", use_covers_edges=True, use_prereq_edges=True,
            query_mode="q_content", forgetting_mode="per_kc_frkc",
            w_ml=1.0, w_pk=0.35, w_fr=0.35,
            use_prereq_hop=True, prereq_hop_weight=0.20,
            steps=384, align_num_negs=8, struct_batch=64,
        ),
        ArmConfig(
            name="SoftPrereq_Bal040",
            rec_teacher="old", rec_reweight_prereq=True,
            use_covers_edges=True, use_prereq_edges=True,
            query_mode="q_content", forgetting_mode="per_kc_frkc",
            w_ml=1.0, w_pk=0.40, w_fr=0.40,
            use_prereq_hop=True, prereq_hop_weight=0.20,
            steps=384, align_num_negs=8, struct_batch=64,
        ),
        ArmConfig(
            name="Hybrid8_2_Bal040",
            rec_teacher="w_v3_h2", rec_reweight_prereq=True,
            use_covers_edges=True, use_prereq_edges=True,
            query_mode="q_content", forgetting_mode="per_kc_frkc",
            w_ml=1.0, w_pk=0.40, w_fr=0.40,
            use_prereq_hop=True, prereq_hop_weight=0.20,
            steps=384, align_num_negs=8, struct_batch=64,
        ),
        ArmConfig(
            name="Hybrid5_5_Bal040",
            rec_teacher="w_v3_h5", rec_reweight_prereq=True,
            use_covers_edges=True, use_prereq_edges=True,
            query_mode="q_content", forgetting_mode="per_kc_frkc",
            w_ml=1.0, w_pk=0.40, w_fr=0.40,
            use_prereq_hop=True, prereq_hop_weight=0.20,
            steps=384, align_num_negs=8, struct_batch=64,
        ),
    ]


def load_saved_3seed_scores(group: str) -> np.ndarray:
    arrs = []
    for s in SEEDS:
        with np.load(ROOT / f"runs/embedding_upgrade_20261124/{group}/seed{s}/valid.npz", allow_pickle=False) as z:
            arrs.append(z["scores"])
    return np.stack(arrs, axis=0)


def compute_monotonic_aopc(
    assets: UpgradeAssets,
    e_np: np.ndarray,
    r_np: np.ndarray,
    v: Validation,
    scores: np.ndarray,
    cfg: ArmConfig,
) -> Dict[str, float]:
    """Deletion comprehensiveness across k=1,2,3 KCs plus random IN_Q & OUT_Q controls."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    kc_emb = e[torch.tensor(assets.kc_local, dtype=torch.long, device=device)]
    ex_pool = e[torch.tensor(assets.ex_local[v.pool], dtype=torch.long, device=device)]
    ml_t = torch.tensor(assets.ml_valid, dtype=torch.long, device=device)
    pk_t = torch.tensor(assets.pk_valid, dtype=torch.long, device=device)
    frkc_t = torch.tensor(assets.frkc_valid, dtype=torch.long, device=device)
    rec_v = r[assets.rel_rec]

    if cfg.query_mode == "q_content":
        item_w = assets.w_content[v.pool]
    elif cfg.query_mode == "q_uniform":
        item_w = assets.q_norm[v.pool]
    else:
        item_w = np.full((len(v.pool), 112), 1.0 / 112.0, dtype=np.float32)

    q_mask = assets.q[v.pool] > 0
    pool_pos = {int(eid): i for i, eid in enumerate(v.pool.tolist())}
    rng = np.random.default_rng(20261126)
    top10 = raw_kge_picks(scores, v.pool)[:, :10]

    per_k_top = {1: [], 2: [], 3: []}
    per_k_rand = {1: [], 2: [], 3: []}
    per_k_out = {1: [], 2: [], 3: []}

    with torch.no_grad():
        for u in range(len(assets.valid_uids)):
            aq = (kc_emb + r[ml_t[u]]) + rec_v
            bq = (kc_emb + r[pk_t[u]]) + rec_v
            fq = (kc_emb + r[frkc_t[u]]) + rec_v
            idxs = [pool_pos[int(it)] for it in top10[u]]
            ex_u = ex_pool[idxs]
            sm = (12.0 - (aq[:, None, :] - ex_u[None, :, :]).abs().sum(dim=-1)).T
            sp = (12.0 - (bq[:, None, :] - ex_u[None, :, :]).abs().sum(dim=-1)).T
            per_kc = cfg.w_ml * sm + cfg.w_pk * sp
            if cfg.forgetting_mode == "per_kc_frkc":
                sf = (12.0 - (fq[:, None, :] - ex_u[None, :, :]).abs().sum(dim=-1)).T
                per_kc = per_kc + cfg.w_fr * sf
            per_kc_np = per_kc.cpu().numpy()

            for row_j, p_idx in enumerate(idxs):
                in_kcs = np.flatnonzero(q_mask[p_idx])
                out_kcs = np.flatnonzero(~q_mask[p_idx])
                w_row = item_w[p_idx]
                vals = per_kc_np[row_j]
                s_full = float(np.dot(w_row, vals))
                order_desc = in_kcs[np.argsort(-vals[in_kcs], kind="stable")]
                for k_del in (1, 2, 3):
                    if len(in_kcs) <= k_del:
                        continue
                    w_t = w_row.copy()
                    w_t[order_desc[:k_del]] = 0.0
                    w_t /= max(float(w_t.sum()), 1e-12)
                    per_k_top[k_del].append(s_full - float(np.dot(w_t, vals)))

                    r_in = rng.choice(in_kcs, k_del, replace=False)
                    w_ri = w_row.copy()
                    w_ri[r_in] = 0.0
                    w_ri /= max(float(w_ri.sum()), 1e-12)
                    per_k_rand[k_del].append(s_full - float(np.dot(w_ri, vals)))

                    if len(out_kcs) >= k_del:
                        r_out = rng.choice(out_kcs, k_del, replace=False)
                        w_ro = w_row.copy()
                        w_ro[r_out] = 0.0
                        w_ro /= max(float(w_ro.sum()), 1e-12)
                        per_k_out[k_del].append(abs(s_full - float(np.dot(w_ro, vals))))

    return {
        f"comp_top_k{k}": float(np.mean(per_k_top[k])) for k in (1, 2, 3)
    } | {
        f"comp_rand_k{k}": float(np.mean(per_k_rand[k])) for k in (1, 2, 3)
    } | {
        f"comp_gain_k{k}": float(np.mean(per_k_top[k]) - np.mean(per_k_rand[k])) for k in (1, 2, 3)
    } | {
        f"out_q_leak_k{k}": float(np.mean(per_k_out[k])) for k in (1, 2, 3)
    } | {
        "aopc_top_mean": float(np.mean([np.mean(per_k_top[k]) for k in (1, 2, 3)])),
        "aopc_gain_mean": float(np.mean([np.mean(per_k_top[k]) - np.mean(per_k_rand[k]) for k in (1, 2, 3)])),
    }


def compute_prereq_sensitivity(assets: UpgradeAssets, v: Validation, scores: np.ndarray) -> float:
    """Mean within-student correlation between KGE scores and DAG prerequisite readiness on 92 valid."""
    q_norm = assets.q_norm
    pr_kc = np.empty_like(assets.valid_mastery, dtype=np.float64)
    for k in range(112):
        ps = assets.prereq_parents.get(k)
        pr_kc[:, k] = assets.valid_mastery[:, ps].mean(axis=1) if ps else assets.valid_mastery[:, k]
    pr_valid_pool = (pr_kc @ q_norm[v.pool].T)  # (92, 729)
    corrs = [float(np.corrcoef(scores[u], pr_valid_pool[u])[0, 1]) for u in range(len(v.uids))]
    return float(np.mean(corrs))


def run_adebayo_sanity(
    assets: UpgradeAssets, e_np: np.ndarray, r_np: np.ndarray, v: Validation, cfg: ArmConfig
) -> Dict[str, float]:
    """Permute relation vectors randomly while keeping entity embeddings & Q weights fixed."""
    rng = np.random.default_rng(20261126)
    r_perm = r_np.copy()
    perm = rng.permutation(len(r_perm))
    r_perm[:] = r_perm[perm]
    sc_rand, diag_rand = evaluate_valid_scores_gpu(assets, e_np, r_perm, v.pool, cfg)
    raw_rand = summarize_metrics(v.metric(raw_kge_picks(sc_rand, v.pool)))
    aopc_rand = compute_monotonic_aopc(assets, e_np, r_perm, v, sc_rand, cfg)
    return {
        "raw_acc10": raw_rand["ACC@10"],
        "raw_rpa10": raw_rand["RPA@10"],
        "ml_in_q_corr": diag_rand["ml_in_q_corr_mean"],
        "aopc_gain_mean": aopc_rand["aopc_gain_mean"],
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    confirm_dir = OUT_DIR / "confirm_3seed"
    confirm_dir.mkdir(parents=True, exist_ok=True)

    assets = load_upgrade_assets()

    # Phase 1: train every (system, seed) first and keep the checkpoints in
    # memory.  No Validation() object exists while the training loop runs.
    trained = []
    for cfg in build_confirm_arms():
        seed_triples = []
        for seed in SEEDS:
            e_np, r_np, meta = train_arm_gpu(assets, seed, cfg)
            seed_triples.append((e_np, r_np, meta))
        trained.append((cfg, seed_triples))

    # Phase 2: construct the frozen validation chain and run every audit.
    v = Validation()
    probe_events = build_events(load_probe_all())

    # Frozen, uniform, and aligned 3-seed baseline references on 92 valid
    frozen_scores3 = v.old_scores  # (3, 92, 729)
    uniform_scores3 = load_saved_3seed_scores("uniform")
    aligned_scores3 = load_saved_3seed_scores("aligned")

    refs = {}
    ref_raw_stats = {}
    ref_full_stats = {}
    for label, sc3 in [("frozen", frozen_scores3), ("uniform", uniform_scores3), ("aligned", aligned_scores3)]:
        raw_st = v.metric(raw_kge_picks(sc3.mean(0), v.pool))
        full_st = v.metric(v.rank(sc3))
        per_seed_raw = [summarize_metrics(v.metric(raw_kge_picks(sc3[i], v.pool))) for i in range(3)]
        per_seed_full = [summarize_metrics(v.metric(v.rank(sc3[i][None, ...]))) for i in range(3)]
        ref_raw_stats[label] = raw_st
        ref_full_stats[label] = full_st
        refs[label] = {
            "raw_kge_3seed_mean_score": summarize_metrics(raw_st),
            "full_pipeline_3seed_ensemble": summarize_metrics(full_st),
            "per_seed_raw_mean": {m: float(np.mean([d[m] for d in per_seed_raw])) for m in METRICS},
            "per_seed_full_mean": {m: float(np.mean([d[m] for d in per_seed_full])) for m in METRICS},
        }

    out = {"references": refs, "systems": []}
    ctrl_raw_st = None
    ctrl_full_st = None

    for cfg, seed_triples in trained:
        arm_dir = confirm_dir / cfg.name
        arm_dir.mkdir(parents=True, exist_ok=True)
        seed_scores, seed_diags, seed_aopc, seed_b1, seed_pr, seed_metas = [], [], [], [], [], []
        seed42_e, seed42_r = None, None

        for seed, (e_np, r_np, meta) in zip(SEEDS, seed_triples):
            sc, diag = evaluate_valid_scores_gpu(assets, e_np, r_np, v.pool, cfg)
            aopc = compute_monotonic_aopc(assets, e_np, r_np, v, sc, cfg)
            pr_corr = compute_prereq_sensitivity(assets, v, sc)
            b1_auc = compute_train_suffix_bucket_auc(assets, e_np, r_np, cfg, probe_events)

            np.savez_compressed(
                arm_dir / f"seed{seed}.npz",
                scores=sc,
                entity=e_np,
                relation=r_np,
                raw_stats=v.metric(raw_kge_picks(sc, v.pool)),
                full_stats=v.metric(v.rank(sc[None, ...])),
            )
            seed_scores.append(sc)
            seed_diags.append(diag)
            seed_aopc.append(aopc)
            seed_b1.append(b1_auc)
            seed_pr.append(pr_corr)
            seed_metas.append(meta)
            if seed == 42:
                seed42_e, seed42_r = e_np, r_np

        sc3 = np.stack(seed_scores, axis=0)
        raw_st = v.metric(raw_kge_picks(sc3.mean(0), v.pool))
        sameq_st = v.metric(kge_plus_sameq_picks(sc3.mean(0), v))
        full_st = v.metric(v.rank(sc3))
        if cfg.name == "Control_384_8neg":
            ctrl_raw_st = raw_st
            ctrl_full_st = full_st

        adebayo = run_adebayo_sanity(assets, seed42_e, seed42_r, v, cfg)
        per_seed_full = [summarize_metrics(v.metric(v.rank(sc3[i][None, ...]))) for i in range(3)]
        per_seed_raw = [summarize_metrics(v.metric(raw_kge_picks(sc3[i], v.pool))) for i in range(3)]

        sys_entry = {
            "name": cfg.name,
            "config": cfg.__dict__,
            "train_meta_per_seed": seed_metas,
            "raw_kge_3seed_mean_score": summarize_metrics(raw_st),
            "kge_sameq_3seed_mean_score": summarize_metrics(sameq_st),
            "full_pipeline_3seed_ensemble": summarize_metrics(full_st),
            "per_seed_raw": per_seed_raw,
            "per_seed_full": per_seed_full,
            "delta_raw_vs_frozen": v.compare(raw_st, ref_raw_stats["frozen"]),
            "delta_raw_vs_aligned": v.compare(raw_st, ref_raw_stats["aligned"]),
            "delta_full_vs_frozen": v.compare(full_st, ref_full_stats["frozen"]),
            "delta_full_vs_uniform": v.compare(full_st, ref_full_stats["uniform"]),
            "delta_full_vs_aligned": v.compare(full_st, ref_full_stats["aligned"]),
            "delta_full_vs_ctrl384": v.compare(full_st, ctrl_full_st) if ctrl_full_st is not None else None,
            "delta_raw_vs_ctrl384": v.compare(raw_st, ctrl_raw_st) if ctrl_raw_st is not None else None,
            "attribution_3seed_mean": {
                k: float(np.mean([d[k] for d in seed_diags])) for k in seed_diags[0]
            },
            "faithfulness_aopc_3seed_mean": {
                k: float(np.mean([d[k] for d in seed_aopc])) for k in seed_aopc[0]
            },
            "prereq_readiness_corr_3seed_mean": float(np.mean(seed_pr)),
            "train_suffix_b1_auc_3seed_mean": float(np.mean(seed_b1)),
            "adebayo_permuted_rel_seed42": adebayo,
        }
        out["systems"].append(sys_entry)
        fk = sys_entry["full_pipeline_3seed_ensemble"]
        rk = sys_entry["raw_kge_3seed_mean_score"]
        da = sys_entry["delta_full_vs_aligned"]
        print(
            f"[3-SEED {cfg.name:18s}] RAW({rk['ACC@10']:.4f}/{rk['ACC@20']:.4f} | {rk['RPA@10']:.4f}/{rk['RPA@20']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['ACC@20']:.4f} | {fk['RPA@10']:.4f}/{fk['RPA@20']:.4f}) "
            f"dAligned=({da['ACC@10']['delta']:+.4f}, {da['RPA@10']['delta']:+.4f}) "
            f"IN_Q={sys_entry['attribution_3seed_mean']['ml_in_q_corr_mean']:+.3f} "
            f"AOPC={sys_entry['faithfulness_aopc_3seed_mean']['aopc_gain_mean']:+.3f} "
            f"PrCorr={sys_entry['prereq_readiness_corr_3seed_mean']:+.3f}",
            flush=True,
        )

    summary_path = OUT_DIR / "confirm_3seed_summary.json"
    summary_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Save SHA-256 artifact manifest
    hashes = {}
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file() and p.name != "artifact_hashes.json":
            hashes[str(p.relative_to(OUT_DIR)).replace("\\", "/")] = sha256_file(p)
    (OUT_DIR / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Saved 3-seed confirmation summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
