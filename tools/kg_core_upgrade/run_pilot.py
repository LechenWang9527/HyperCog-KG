"""Seed-42 ablation pilot (92 valid) + faithfulness & convergence diagnostics."""
from __future__ import annotations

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
from tools.kg_core_upgrade.data import UpgradeAssets, load_upgrade_assets
from tools.kg_core_upgrade.model import (
    ArmConfig,
    _build_prereq_parent_matrix,
    evaluate_valid_scores_gpu,
    train_arm_gpu,
)
from tools.rec_supervision_probe.data import load_all as load_probe_all
from tools.rec_supervision_probe.probe import build_events

OUT_DIR = ROOT / "runs/kg_core_upgrade_20261126"


def raw_kge_picks(scores: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Rank purely by descending KGE score, tie-breaking by ascending item_id."""
    ids = np.broadcast_to(pool, scores.shape)
    order = np.lexsort((ids, -scores), axis=-1)[:, :20]
    return pool[order]


def kge_plus_sameq_picks(scores: np.ndarray, v: Validation) -> np.ndarray:
    """Apply only same-Q priority reranking on top of pure KGE ranking (no G_content)."""
    ids = np.broadcast_to(v.pool, scores.shape)
    orders = np.lexsort((ids, -scores), axis=-1)
    values = []
    for u, order in enumerate(orders):
        strict = np.argsort(order)
        members = {}
        for c in np.unique(v.classes[order[:20]]):
            group = np.flatnonzero(v.classes == c)
            find = np.lexsort((v.pool[group], strict[group], -v.priority[u, group]))
            members[c] = iter(v.pool[group[find]])
        values.append([next(members[v.classes[old]]) for old in order[:20]])
    return np.asarray(values, dtype=np.int64)


def compute_deletion_faithfulness(
    assets: UpgradeAssets,
    e_np: np.ndarray,
    r_np: np.ndarray,
    v: Validation,
    scores: np.ndarray,
    cfg: ArmConfig,
) -> Dict[str, float]:
    """Non-circular KC deletion faithfulness on Raw-KGE Top-10 picks across 92 valid."""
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
    q_mask = assets.q[v.pool] > 0  # (729, 112)
    pool_pos = {int(eid): i for i, eid in enumerate(v.pool.tolist())}
    rng = np.random.default_rng(20261126)

    top10 = raw_kge_picks(scores, v.pool)[:, :10]
    drops_top_in = []
    drops_rand_in = []
    drops_rand_out = []

    with torch.no_grad():
        for u in range(len(assets.valid_uids)):
            aq = (kc_emb + r[ml_t[u]]) + rec_v
            bq = (kc_emb + r[pk_t[u]]) + rec_v
            fq = (kc_emb + r[frkc_t[u]]) + rec_v if cfg.forgetting_mode == "per_kc_frkc" else None
            idxs = [pool_pos[int(it)] for it in top10[u]]
            ex_u = ex_pool[idxs]  # (10, D)
            sm = 12.0 - (aq[:, None, :] - ex_u[None, :, :]).abs().sum(dim=-1)  # (112, 10)
            sp = 12.0 - (bq[:, None, :] - ex_u[None, :, :]).abs().sum(dim=-1)
            per_kc = (sm + sp).T  # (10, 112)
            if fq is not None:
                sf = 12.0 - (fq[:, None, :] - ex_u[None, :, :]).abs().sum(dim=-1)
                per_kc = per_kc + sf.T
            contrib = (per_kc.cpu().numpy()) * item_w[idxs]  # (10, 112)

            for row_j, p_idx in enumerate(idxs):
                in_kcs = np.flatnonzero(q_mask[p_idx])
                out_kcs = np.flatnonzero(~q_mask[p_idx])
                k_del = min(3, max(1, len(in_kcs) // 2))
                c_row = contrib[row_j]
                top_k = in_kcs[np.argsort(-c_row[in_kcs])[:k_del]]
                drops_top_in.append(float(c_row[top_k].sum()))
                if len(in_kcs) >= k_del:
                    rand_in = rng.choice(in_kcs, k_del, replace=False)
                    drops_rand_in.append(float(c_row[rand_in].sum()))
                if len(out_kcs) >= k_del:
                    rand_out = rng.choice(out_kcs, k_del, replace=False)
                    drops_rand_out.append(float(c_row[rand_out].sum()))

    mean_top = float(np.mean(drops_top_in))
    mean_rand_in = float(np.mean(drops_rand_in))
    mean_rand_out = float(np.mean(drops_rand_out))
    return {
        "fid_top_in_q_drop": mean_top,
        "fid_rand_in_q_drop": mean_rand_in,
        "fid_rand_out_q_drop": mean_rand_out,
        "fid_in_minus_rand": mean_top - mean_rand_in,
    }


def compute_train_suffix_bucket_auc(
    assets: UpgradeAssets,
    e_np: np.ndarray,
    r_np: np.ndarray,
    cfg: ArmConfig,
    events: list,
) -> float:
    """Audit whether 367-train learned KGE scores rank true Bucket 1 > Bucket 2."""
    from tools.kg_core_upgrade.model import score_items_q_grounded_torch

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    kc_local_t = torch.tensor(assets.kc_local, dtype=torch.long, device=device)
    ex_all_t = torch.tensor(assets.ex_local, dtype=torch.long, device=device)
    item_w = assets.w_content if cfg.query_mode == "q_content" else assets.q_norm
    item_w_t = torch.tensor(item_w, dtype=torch.float32, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(assets)

    with torch.no_grad():
        s_train = score_items_q_grounded_torch(
            e, r, kc_local_t, ex_all_t, item_w_t,
            torch.tensor(assets.ml_train, dtype=torch.long, device=device),
            torch.tensor(assets.pk_train, dtype=torch.long, device=device),
            torch.tensor(assets.fr_train, dtype=torch.long, device=device),
            torch.tensor(assets.frkc_train, dtype=torch.long, device=device),
            assets.rel_rec, assets.rel_prereq, cfg,
            torch.tensor(p_mat_np, dtype=torch.long, device=device),
            torch.tensor(p_mask_np, dtype=torch.float32, device=device),
        ).cpu().numpy()

    uid_to_idx = {u: i for i, u in enumerate(assets.train_uids)}
    per_uid: Dict[int, Dict[int, List[int]]] = {}
    for ev in events:
        if ev["bucket"] in (1, 2):
            per_uid.setdefault(ev["uid"], {1: [], 2: []})[ev["bucket"]].append(ev["item"])
    pair_aucs = []
    macro_aucs = []
    for uid, grp in per_uid.items():
        if grp[1] and grp[2]:
            ui = uid_to_idx[uid]
            diff = s_train[ui, grp[1]][:, None] - s_train[ui, grp[2]][None, :]
            mat = ((diff > 0).astype(np.float64) + 0.5 * (diff == 0)).ravel()
            pair_aucs.append(mat)
            macro_aucs.append(float(mat.mean()))
    return float(np.concatenate(pair_aucs).mean()) if pair_aucs else 0.5


def summarize_metrics(arr: np.ndarray) -> Dict[str, float]:
    return {m: float(arr[:, i].mean()) for i, m in enumerate(METRICS)}


def build_pilot_arms() -> List[ArmConfig]:
    return [
        ArmConfig(
            name="Control_aligned",
            use_w_new_rec=False,
            use_covers_edges=False,
            use_prereq_edges=False,
            query_mode="global112",
            forgetting_mode="legacy_cancel",
            steps=256,
        ),
        ArmConfig(
            name="Arm1_Wnew_only",
            use_w_new_rec=True,
            use_covers_edges=False,
            use_prereq_edges=True,
            query_mode="global112",
            forgetting_mode="legacy_cancel",
            steps=256,
        ),
        ArmConfig(
            name="Arm2_Q_uniform",
            use_w_new_rec=False,
            use_covers_edges=True,
            use_prereq_edges=False,
            query_mode="q_uniform",
            forgetting_mode="kc_anchor",
            steps=256,
        ),
        ArmConfig(
            name="Arm3_Q_content",
            use_w_new_rec=False,
            use_covers_edges=True,
            use_prereq_edges=False,
            query_mode="q_content",
            forgetting_mode="kc_anchor",
            steps=256,
        ),
        ArmConfig(
            name="Arm4_Q_content_frkc",
            use_w_new_rec=False,
            use_covers_edges=True,
            use_prereq_edges=False,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            steps=256,
        ),
        ArmConfig(
            name="Arm5_Joint_Core",
            use_w_new_rec=True,
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            steps=256,
        ),
        ArmConfig(
            name="Arm6_Joint_PrereqHop",
            use_w_new_rec=True,
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            use_prereq_hop=True,
            prereq_hop_weight=0.25,
            steps=256,
        ),
        ArmConfig(
            name="Arm7_Joint_Core_512_8neg",
            use_w_new_rec=True,
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            steps=512,
            align_num_negs=8,
            struct_batch=64,
        ),
        ArmConfig(
            name="Arm8_Joint_Hop_512_8neg",
            use_w_new_rec=True,
            use_covers_edges=True,
            use_prereq_edges=True,
            query_mode="q_content",
            forgetting_mode="per_kc_frkc",
            use_prereq_hop=True,
            prereq_hop_weight=0.25,
            steps=512,
            align_num_negs=8,
            struct_batch=64,
        ),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pilot_dir = OUT_DIR / "pilot_seed42"
    pilot_dir.mkdir(parents=True, exist_ok=True)

    assets = load_upgrade_assets()
    v = Validation()
    probe_events = build_events(load_probe_all())

    # Exact frozen seed42 baseline reference
    frozen_raw = v.metric(raw_kge_picks(v.old_scores[0], v.pool))
    frozen_full = v.metric(v.rank(v.old_scores[0][None, ...]))

    # Official saved aligned seed42 baseline reference
    with np.load(ROOT / "runs/embedding_upgrade_20261124/aligned/seed42/valid.npz", allow_pickle=False) as az:
        aligned_ref_scores = az["scores"]
    aligned_ref_raw = v.metric(raw_kge_picks(aligned_ref_scores, v.pool))
    aligned_ref_full = v.metric(v.rank(aligned_ref_scores[None, ...]))

    results = {
        "references": {
            "frozen_seed42_raw": summarize_metrics(frozen_raw),
            "frozen_seed42_full": summarize_metrics(frozen_full),
            "aligned_saved_seed42_raw": summarize_metrics(aligned_ref_raw),
            "aligned_saved_seed42_full": summarize_metrics(aligned_ref_full),
        },
        "arms": [],
    }

    ctrl_full = None
    ctrl_raw = None

    for cfg in build_pilot_arms():
        e_np, r_np, train_meta = train_arm_gpu(assets, 42, cfg)
        scores, diag = evaluate_valid_scores_gpu(assets, e_np, r_np, v.pool, cfg)

        raw_stats = v.metric(raw_kge_picks(scores, v.pool))
        sameq_stats = v.metric(kge_plus_sameq_picks(scores, v))
        full_stats = v.metric(v.rank(scores[None, ...]))

        if cfg.name == "Control_aligned":
            ctrl_full = full_stats
            ctrl_raw = raw_stats

        fid = compute_deletion_faithfulness(assets, e_np, r_np, v, scores, cfg)
        b1_auc = compute_train_suffix_bucket_auc(assets, e_np, r_np, cfg, probe_events)

        arm_dir = pilot_dir / cfg.name
        arm_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            arm_dir / "valid_seed42.npz",
            scores=scores,
            raw_stats=raw_stats,
            sameq_stats=sameq_stats,
            full_stats=full_stats,
        )

        entry = {
            "name": cfg.name,
            "train": train_meta,
            "raw_kge": summarize_metrics(raw_stats),
            "kge_sameq": summarize_metrics(sameq_stats),
            "full_pipeline": summarize_metrics(full_stats),
            "delta_raw_vs_aligned_saved": v.compare(raw_stats, aligned_ref_raw),
            "delta_full_vs_aligned_saved": v.compare(full_stats, aligned_ref_full),
            "delta_full_vs_control_replay": v.compare(full_stats, ctrl_full) if ctrl_full is not None else None,
            "attribution": diag,
            "faithfulness": fid,
            "train_suffix_b1_vs_b2_auc": b1_auc,
        }
        results["arms"].append(entry)
        rk, fk = entry["raw_kge"], entry["full_pipeline"]
        print(
            f"[{cfg.name:26s}] RAW({rk['ACC@10']:.4f}/{rk['RPA@10']:.4f}) "
            f"SAMEQ({entry['kge_sameq']['ACC@10']:.4f}/{entry['kge_sameq']['RPA@10']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['RPA@10']:.4f}) "
            f"IN_Q={diag['ml_in_q_corr_mean']:+.3f} B1_AUC={b1_auc:.3f} "
            f"({train_meta['train_seconds']:.1f}s)",
            flush=True,
        )

    out_json = OUT_DIR / "pilot_seed42_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved pilot summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
