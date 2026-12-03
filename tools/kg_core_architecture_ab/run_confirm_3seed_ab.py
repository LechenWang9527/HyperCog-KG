"""Full 3-seed (42, 43, 44) confirmation of the six Round-3 architecture finalists.

This script mirrors ``tools/kg_graph_innovation/run_confirm_3seed.py``: it reports
the 10k paired bootstrap CIs of the frozen validation chain, the non-circular AOPC
deletion faithfulness, the train-suffix Bucket-1 > Bucket-2 AUC on 367 training
students, and the Adebayo relation-randomization sanity check.

Only the 92 authorized validation students and the 367 authorized training
prefixes are scored.  The 115-student test split, held-out panels and every
ranking / evaluation module outside the frozen validation chain stay untouched.
"""
from __future__ import annotations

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
from tools.kg_core_architecture_ab.cogbox import (
    CogBoxConfig,
    box_distance,
    entity_box,
    evaluate_cogbox_valid_gpu,
    score_items_cogbox_torch,
    state_query_boxes,
    train_cogbox_gpu,
)
from tools.kg_core_architecture_ab.cogfunc import (
    CogFuncConfig,
    _branch_vector,
    _tail_rel,
    evaluate_cogfunc_valid_gpu,
    score_items_cogfunc_torch,
    train_cogfunc_gpu,
)
from tools.kg_core_architecture_ab.common import load_ab_assets
from tools.kg_core_architecture_ab.hypercog import (
    HyperCogConfig,
    conjunctive_q_aggregate,
    current_lambda,
    evaluate_hypercog_valid_gpu,
    score_items_hypercog_torch,
    train_hypercog_gpu,
)
from tools.kg_core_upgrade.model import _build_prereq_parent_matrix
from tools.kg_core_upgrade.run_pilot import kge_plus_sameq_picks, raw_kge_picks, summarize_metrics
from tools.rec_supervision_probe.data import load_all as load_probe_all
from tools.rec_supervision_probe.probe import build_events

SEEDS = (42, 43, 44)
OUT_DIR = ROOT / "runs/kg_core_architecture_ab_20261127"
CONFIRM_DIR = OUT_DIR / "confirm_3seed"
SUMMARY_PATH = OUT_DIR / "confirm_3seed_summary.json"
HASH_PATH = OUT_DIR / "artifact_hashes.json"


def build_confirm_systems() -> List[Tuple[str, str, object]]:
    """(name, family, config) in run order; the baseline comes first."""
    balance = dict(
        w_ml=1.0,
        w_pk=0.35,
        w_fr=0.35,
        prereq_hop_weight=0.20,
        steps=384,
        device="cuda",
    )
    return [
        (
            "Confirm_00_CoreBal035_Baseline",
            "hyper",
            HyperCogConfig(name="Confirm_00_CoreBal035_Baseline", agg_mode="linear", **balance),
        ),
        (
            "Confirm_01_PlanA_CogBox_AsymQuery_D004",
            "box",
            CogBoxConfig(
                name="Confirm_01_PlanA_CogBox_AsymQuery_D004",
                box_mode="asym_query_box",
                delta_init=0.004,
                alpha_in=0.25,
                outside_weight=1.0,
                box_lr=0.003,
                vol_reg_weight=0.005,
                prereq_contain_weight=0.0,
                **balance,
            ),
        ),
        (
            "Confirm_02_PlanB_CogFunc_ChebPure_M32",
            "func",
            CogFuncConfig(
                name="Confirm_02_PlanB_CogFunc_ChebPure_M32",
                func_mode="cheb_pure",
                cheb_order=32,
                sobolev_weights=(0.02, 0.80, 0.10),
                func_lr=1e-4,
                **balance,
            ),
        ),
        (
            "Confirm_03_PlanB_CogFunc_ResGated_Active",
            "func",
            CogFuncConfig(
                name="Confirm_03_PlanB_CogFunc_ResGated_Active",
                func_mode="cheb_residual_gated",
                cheb_order=16,
                func_lr=5e-4,
                gate_scale=0.35,
                gate_reg=0.0005,
                res_reg=0.02,
                **balance,
            ),
        ),
        (
            "Confirm_04_PlanC_HyperCog_SoftMin_L030",
            "hyper",
            HyperCogConfig(
                name="Confirm_04_PlanC_HyperCog_SoftMin_L030",
                agg_mode="softmin",
                conj_lambda=0.30,
                conj_tau=1.5,
                **balance,
            ),
        ),
        (
            "Confirm_05_PlanC_HyperCog_SoftMin_SharpL045",
            "hyper",
            HyperCogConfig(
                name="Confirm_05_PlanC_HyperCog_SoftMin_SharpL045",
                agg_mode="softmin",
                conj_lambda=0.45,
                conj_tau=0.8,
                **balance,
            ),
        ),
    ]


def load_saved_3seed_scores(group: str) -> np.ndarray:
    arrs = []
    for seed in SEEDS:
        path = ROOT / f"runs/embedding_upgrade_20261124/{group}/seed{seed}/valid.npz"
        with np.load(path, allow_pickle=False) as payload:
            arrs.append(payload["scores"])
    return np.stack(arrs, axis=0)


def _system_device(cfg) -> torch.device:
    return torch.device(cfg.device if torch.cuda.is_available() else "cpu")


def _load_params(ckpt: dict, device: torch.device) -> Dict[str, torch.Tensor]:
    keys = ("rho_", "C_")
    return {
        key: torch.tensor(value, dtype=torch.float32, device=device)
        for key, value in ckpt.items()
        if key.startswith(keys)
    }


def _train_system(assets, seed: int, family: str, cfg):
    if family == "box":
        return train_cogbox_gpu(assets, seed, cfg)
    if family == "func":
        return train_cogfunc_gpu(assets, seed, cfg)
    return train_hypercog_gpu(assets, seed, cfg)


def _evaluate_system(assets, ckpt: dict, family: str, cfg, pool: np.ndarray):
    if family == "box":
        return evaluate_cogbox_valid_gpu(assets, ckpt, pool, cfg)
    if family == "func":
        return evaluate_cogfunc_valid_gpu(assets, ckpt, pool, cfg)
    return evaluate_hypercog_valid_gpu(assets, ckpt, pool, cfg)


def _per_kc_composite_top10(
    assets,
    ckpt: dict,
    family: str,
    cfg,
    scores: np.ndarray,
    v: Validation,
) -> np.ndarray:
    """Per-KC composite tensor ``(92, 10, 112)`` for each student's Raw-KGE Top-10."""
    base = assets.base
    device = _system_device(cfg)
    e = torch.tensor(ckpt["entity"], dtype=torch.float32, device=device)
    r = torch.tensor(ckpt["relation"], dtype=torch.float32, device=device)
    params = _load_params(ckpt, device)

    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_pool_local = base.ex_local[v.pool]
    ml_t = torch.tensor(base.ml_valid, dtype=torch.long, device=device)
    pk_t = torch.tensor(base.pk_valid, dtype=torch.long, device=device)
    frkc_t = torch.tensor(base.frkc_valid, dtype=torch.long, device=device)
    ml_cont_t = torch.tensor(base.valid_mastery, dtype=torch.float32, device=device)
    pk_cont_t = torch.tensor(base.valid_demand, dtype=torch.float32, device=device)
    frkc_cont_t = torch.tensor(assets.valid_frkc_cont, dtype=torch.float32, device=device)
    kc_e = e[kc_local_t]
    rec_v = _tail_rel(r, base.rel_rec, cfg) if family == "func" else r[base.rel_rec]

    pool_pos = {int(eid): i for i, eid in enumerate(v.pool.tolist())}
    top10 = raw_kge_picks(scores, v.pool)[:, :10]
    out = np.empty((len(base.valid_uids), 10, 112), dtype=np.float64)

    with torch.no_grad():
        for u in range(len(base.valid_uids)):
            idxs = np.asarray([pool_pos[int(it)] for it in top10[u]], dtype=np.int64)
            ex_ids = torch.tensor(ex_pool_local[idxs], dtype=torch.long, device=device)
            ex_c = e[ex_ids]

            if family == "box":
                aq = state_query_boxes(e, r, params, kc_local_t, ml_t[u][None, :], (base.rel_rec,), cfg)
                bq = state_query_boxes(e, r, params, kc_local_t, pk_t[u][None, :], (base.rel_rec,), cfg)
                fq = state_query_boxes(e, r, params, kc_local_t, frkc_t[u][None, :], (base.rel_rec,), cfg)
                item_dl, item_dr = entity_box(e, params, ex_ids, cfg)

                def _sm(q) -> torch.Tensor:
                    return 12.0 - box_distance(
                        ex_c[:, None, :], item_dl[:, None, :], item_dr[:, None, :],
                        q[0][0][None, :, :], q[1][0][None, :, :], q[2][0][None, :, :],
                        cfg.box_mode, cfg.alpha_in, cfg.outside_weight,
                    )

                sm, sp, sf = _sm(aq), _sm(bq), _sm(fq)          # (10, 112)
            elif family == "func":
                def _vec(rel_ids, values, group: int) -> torch.Tensor:
                    return _branch_vector(kc_e, rel_ids, values, group, params, r, cfg) + _tail_rel(
                        r, base.rel_rec, cfg
                    )

                def _sm(vec: torch.Tensor) -> torch.Tensor:
                    return 12.0 - (vec[:, None, :] - ex_c[None, :, :]).abs().sum(dim=-1)

                sm = _sm(_vec(ml_t[u], ml_cont_t[u], 0)).T
                sp = _sm(_vec(pk_t[u], pk_cont_t[u], 1)).T
                sf = _sm(_vec(frkc_t[u], frkc_cont_t[u], 2)).T
            else:
                def _sm(vec: torch.Tensor) -> torch.Tensor:
                    return 12.0 - (vec[:, None, :] - ex_c[None, :, :]).abs().sum(dim=-1)

                sm = _sm(kc_e + r[ml_t[u]] + rec_v).T
                sp = _sm(kc_e + r[pk_t[u]] + rec_v).T
                sf = _sm(kc_e + r[frkc_t[u]] + rec_v).T

            composite = cfg.w_ml * sm + cfg.w_pk * sp + cfg.w_fr * sf  # (10, 112)
            out[u] = composite.cpu().numpy()
    return out


def _aggregate_values(
    vals: np.ndarray,
    weights: np.ndarray,
    family: str,
    cfg,
    lam_val,
    device: torch.device,
) -> float:
    """Exact arm aggregation: softmin for nonlinear HyperCog, weighted sum otherwise."""
    if float(np.sum(weights)) <= 1e-12:
        return 0.0
    if family == "hyper" and cfg.agg_mode != "linear":
        vals_t = torch.tensor(vals[None, :], dtype=torch.float32, device=device)
        w_t = torch.tensor(weights[None, :], dtype=torch.float32, device=device)
        return float(conjunctive_q_aggregate(vals_t, w_t, lam_val, cfg.conj_tau).item())
    return float(np.dot(weights, vals))


def compute_monotonic_aopc_ab(
    assets,
    ckpt: dict,
    family: str,
    cfg,
    v: Validation,
    scores: np.ndarray,
) -> Dict[str, float]:
    """Deletion comprehensiveness across k=1,2,3 KCs plus random IN_Q & OUT_Q controls."""
    base = assets.base
    device = _system_device(cfg)
    per_kc = _per_kc_composite_top10(assets, ckpt, family, cfg, scores, v)

    item_w = base.w_content[v.pool]
    q_mask = base.q[v.pool] > 0
    pool_pos = {int(eid): i for i, eid in enumerate(v.pool.tolist())}
    top10 = raw_kge_picks(scores, v.pool)[:, :10]
    rng = np.random.default_rng(20261127)

    lam_logit = None
    lam_val = None
    if family == "hyper":
        if cfg.agg_mode == "softmin_learnable" and "lam_logit" in ckpt:
            lam_logit = torch.tensor(
                float(np.asarray(ckpt["lam_logit"]).reshape(-1)[0]),
                dtype=torch.float32,
                device=device,
            )
        lam_val = current_lambda(lam_logit, cfg)

    per_k_top = {1: [], 2: [], 3: []}
    per_k_rand = {1: [], 2: [], 3: []}
    per_k_out = {1: [], 2: [], 3: []}

    for u in range(len(base.valid_uids)):
        idxs = [pool_pos[int(it)] for it in top10[u]]
        for row_j, p_idx in enumerate(idxs):
            in_kcs = np.flatnonzero(q_mask[p_idx])
            out_kcs = np.flatnonzero(~q_mask[p_idx])
            w_row = item_w[p_idx]
            vals = per_kc[u, row_j]
            s_full = _aggregate_values(vals, w_row, family, cfg, lam_val, device)
            order_desc = in_kcs[np.argsort(-vals[in_kcs], kind="stable")]

            for k_del in (1, 2, 3):
                if len(in_kcs) <= k_del:
                    continue

                w_t = w_row.copy()
                w_t[order_desc[:k_del]] = 0.0
                w_t /= max(float(w_t.sum()), 1e-12)
                s_top = _aggregate_values(vals, w_t, family, cfg, lam_val, device)
                per_k_top[k_del].append(s_full - s_top)

                r_in = rng.choice(in_kcs, k_del, replace=False)
                w_ri = w_row.copy()
                w_ri[r_in] = 0.0
                w_ri /= max(float(w_ri.sum()), 1e-12)
                s_rand = _aggregate_values(vals, w_ri, family, cfg, lam_val, device)
                per_k_rand[k_del].append(s_full - s_rand)

                if len(out_kcs) >= k_del:
                    r_out = rng.choice(out_kcs, k_del, replace=False)
                    w_ro = w_row.copy()
                    w_ro[r_out] = 0.0
                    w_ro /= max(float(w_ro.sum()), 1e-12)
                    s_out = _aggregate_values(vals, w_ro, family, cfg, lam_val, device)
                    per_k_out[k_del].append(abs(s_full - s_out))

    def _mean_or_zero(values) -> float:
        return float(np.mean(values)) if len(values) else 0.0

    top = {k: _mean_or_zero(per_k_top[k]) for k in (1, 2, 3)}
    rand = {k: _mean_or_zero(per_k_rand[k]) for k in (1, 2, 3)}
    gain = {k: top[k] - rand[k] for k in (1, 2, 3)}
    return (
        {f"comp_top_k{k}": top[k] for k in (1, 2, 3)}
        | {f"comp_rand_k{k}": rand[k] for k in (1, 2, 3)}
        | {f"comp_gain_k{k}": gain[k] for k in (1, 2, 3)}
        | {f"out_q_leak_k{k}": _mean_or_zero(per_k_out[k]) for k in (1, 2, 3)}
        | {
            "aopc_top_mean": float(np.mean([top[k] for k in (1, 2, 3)])),
            "aopc_gain_mean": float(np.mean([gain[k] for k in (1, 2, 3)])),
        }
    )


def compute_train_suffix_bucket_auc_ab(
    assets,
    ckpt: dict,
    family: str,
    cfg,
    events: list,
) -> float:
    """Macro/pair AUC of Bucket 1 over Bucket 2 on the 367 train prefixes."""
    base = assets.base
    device = _system_device(cfg)
    e = torch.tensor(ckpt["entity"], dtype=torch.float32, device=device)
    r = torch.tensor(ckpt["relation"], dtype=torch.float32, device=device)
    params = _load_params(ckpt, device)
    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_all_t = torch.tensor(base.ex_local, dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content, dtype=torch.float32, device=device)
    ml_train_t = torch.tensor(base.ml_train, dtype=torch.long, device=device)
    pk_train_t = torch.tensor(base.pk_train, dtype=torch.long, device=device)
    frkc_train_t = torch.tensor(base.frkc_train, dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    p_mat_t = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32, device=device)

    with torch.no_grad():
        if family == "box":
            s_train = score_items_cogbox_torch(
                e, r, params, kc_local_t, ex_all_t, item_w_t,
                ml_train_t, pk_train_t, frkc_train_t,
                base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
            )
        elif family == "func":
            ml_cont_t = torch.tensor(base.train_mastery, dtype=torch.float32, device=device)
            pk_cont_t = torch.tensor(base.train_demand, dtype=torch.float32, device=device)
            frkc_cont_t = torch.tensor(assets.train_frkc_cont, dtype=torch.float32, device=device)
            s_train = score_items_cogfunc_torch(
                e, r, params, kc_local_t, ex_all_t, item_w_t,
                ml_train_t, pk_train_t, frkc_train_t,
                ml_cont_t, pk_cont_t, frkc_cont_t,
                base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
            )
        else:
            lam_logit = None
            if cfg.agg_mode == "softmin_learnable" and "lam_logit" in ckpt:
                lam_logit = torch.tensor(
                    float(np.asarray(ckpt["lam_logit"]).reshape(-1)[0]),
                    dtype=torch.float32,
                    device=device,
                )
            s_train = score_items_hypercog_torch(
                e, r, kc_local_t, ex_all_t, item_w_t,
                ml_train_t, pk_train_t, frkc_train_t,
                base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
                lam_logit=lam_logit,
            )
    s_train = s_train.cpu().numpy()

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
            mat = ((diff > 0).astype(np.float64) + 0.5 * (diff == 0)).ravel()
            pair_aucs.append(mat)
    return float(np.concatenate(pair_aucs).mean()) if pair_aucs else 0.5


def run_adebayo_sanity_ab(assets, ckpt: dict, family: str, cfg, v: Validation) -> Dict[str, float]:
    """Permute learned relation/functional parameters while keeping entities fixed."""
    rng = np.random.default_rng(20261127)
    ckpt_rand = dict(ckpt)

    relation = np.array(ckpt["relation"], dtype=np.float32, copy=True)
    rel_perm = rng.permutation(len(relation))
    relation[:] = relation[rel_perm]
    ckpt_rand["relation"] = relation

    if family == "box":
        for key in ("rho_rel_delta", "rho_rel_l", "rho_rel_r"):
            if key in ckpt_rand:
                arr = np.array(ckpt_rand[key], dtype=np.float32, copy=True)
                arr[:] = arr[rel_perm]
                ckpt_rand[key] = arr

    if family == "func":
        # Permute feature columns (and family relation coefficients) because T_k(1) == 1
        # makes pure degree-axis row permutation invariant at mastery v = 1.0.
        for key in sorted(ckpt_rand):
            if key.startswith("C_"):
                table = np.array(ckpt_rand[key], dtype=np.float32, copy=True)
                dim_perm = rng.permutation(table.shape[1])
                ckpt_rand[key] = table[:, dim_perm]
        if len(relation) == 3:
            ckpt_rand["relation"] = relation[:, rng.permutation(relation.shape[1])]

    scores_rand, diag_rand = _evaluate_system(assets, ckpt_rand, family, cfg, v.pool)
    raw_rand = summarize_metrics(v.metric(raw_kge_picks(scores_rand, v.pool)))
    aopc_rand = compute_monotonic_aopc_ab(assets, ckpt_rand, family, cfg, v, scores_rand)
    return {
        "raw_acc10": raw_rand["ACC@10"],
        "raw_rpa10": raw_rand["RPA@10"],
        "ml_in_q_corr": diag_rand["ml_in_q_corr_mean"],
        "aopc_gain_mean": aopc_rand["aopc_gain_mean"],
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 16):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_paths() -> List[Path]:
    paths = [
        ROOT / "runs/semantic_fpkc_20261113/stability/valid/results.npz",
        ROOT / "runs/pkc_step_set_20261029/student_split.json",
        ROOT / "runs/cogeer_cms_fpkc_20261102/original_steps.npz",
        ROOT / "runs/cogeer_cms_fpkc_20261102/forgetting_prefix.npz",
        ROOT / "runs/semantic_fpkc_20261113/graphs/control/entities.dict",
        ROOT / "runs/kg_edu_baselines_20261124/inputs/pool_729.json",
        ROOT / "data/processed/kg4ex_algebra/Q.csv",
    ]
    for group in ("uniform", "aligned"):
        for seed in SEEDS:
            paths.append(ROOT / f"runs/embedding_upgrade_20261124/{group}/seed{seed}/valid.npz")
    return paths


def _print_dry_run() -> None:
    print("=== confirm 3-seed dry run: 6 systems x 3 seeds ===", flush=True)
    for name, family, cfg in build_confirm_systems():
        mode = getattr(cfg, "box_mode", None) or getattr(cfg, "func_mode", None) or cfg.agg_mode
        print(f"{name:44s} family={family:5s} mode={mode}", flush=True)
    missing = [str(p) for p in _reference_paths() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing historical reference paths:\n" + "\n".join(missing))
    print(f"verified {len(_reference_paths())} historical reference paths", flush=True)
    print(f"output dir: {OUT_DIR}", flush=True)


def _write_artifact_hashes() -> int:
    hashes: Dict[str, str] = {}
    if CONFIRM_DIR.exists():
        for path in sorted(CONFIRM_DIR.rglob("*")):
            if path.is_file():
                hashes[str(path.relative_to(OUT_DIR)).replace("\\", "/")] = sha256_file(path)
    for path in sorted(OUT_DIR.glob("*_summary.json")):
        if path.name != HASH_PATH.name:
            hashes[path.name] = sha256_file(path)
    HASH_PATH.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return len(hashes)


def main() -> None:
    if "--dry-run" in sys.argv:
        _print_dry_run()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIRM_DIR.mkdir(parents=True, exist_ok=True)

    assets = load_ab_assets()

    # Phase 1: train every (system, seed) first and keep the checkpoints in
    # memory.  No Validation() object exists while the training loop runs.
    trained: List[Tuple[str, str, object, List[Tuple[dict, dict]]]] = []
    for name, family, cfg in build_confirm_systems():
        seed_ckpts: List[Tuple[dict, dict]] = []
        for seed in SEEDS:
            ckpt, meta = _train_system(assets, seed, family, cfg)
            seed_ckpts.append((ckpt, meta))
        trained.append((name, family, cfg, seed_ckpts))

    # Phase 2: construct the frozen validation chain and run every audit.
    v = Validation()
    probe_events = build_events(load_probe_all())

    frozen_scores3 = v.old_scores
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

    out = {
        "asset_stats": {
            "train_students": len(assets.train_uids),
            "valid_students": len(assets.valid_uids),
            "kcs": int(assets.base.q.shape[1]),
            "items": int(assets.base.q.shape[0]),
            "entities": int(assets.n_entities),
            "relations": int(assets.n_relations),
        },
        "references": refs,
        "systems": [],
    }
    core_raw_st = None
    core_full_st = None

    for name, family, cfg, seed_ckpts in trained:
        arm_dir = CONFIRM_DIR / name
        arm_dir.mkdir(parents=True, exist_ok=True)
        seed_scores, seed_diags, seed_aopc, seed_b1, seed_metas = [], [], [], [], []
        seed42_ckpt = None

        for seed, (ckpt, meta) in zip(SEEDS, seed_ckpts):
            sc, diag = _evaluate_system(assets, ckpt, family, cfg, v.pool)
            aopc = compute_monotonic_aopc_ab(assets, ckpt, family, cfg, v, sc)
            b1_auc = compute_train_suffix_bucket_auc_ab(assets, ckpt, family, cfg, probe_events)

            np.savez_compressed(
                arm_dir / f"seed{seed}.npz",
                scores=sc,
                raw_stats=v.metric(raw_kge_picks(sc, v.pool)),
                full_stats=v.metric(v.rank(sc[None, ...])),
                **{key: value for key, value in ckpt.items()},
            )
            seed_scores.append(sc)
            seed_diags.append(diag)
            seed_aopc.append(aopc)
            seed_b1.append(b1_auc)
            seed_metas.append(meta)
            if seed == 42:
                seed42_ckpt = ckpt

        sc3 = np.stack(seed_scores, axis=0)
        raw_st = v.metric(raw_kge_picks(sc3.mean(0), v.pool))
        sameq_st = v.metric(kge_plus_sameq_picks(sc3.mean(0), v))
        full_st = v.metric(v.rank(sc3))
        if name == "Confirm_00_CoreBal035_Baseline":
            core_raw_st = raw_st
            core_full_st = full_st

        adebayo = run_adebayo_sanity_ab(assets, seed42_ckpt, family, cfg, v)
        per_seed_full = [summarize_metrics(v.metric(v.rank(sc3[i][None, ...]))) for i in range(3)]
        per_seed_raw = [summarize_metrics(v.metric(raw_kge_picks(sc3[i], v.pool))) for i in range(3)]

        sys_entry = {
            "name": name,
            "family": family,
            "config": cfg.__dict__,
            "train_meta_per_seed": seed_metas,
            "raw_kge_3seed_mean_score": summarize_metrics(raw_st),
            "kge_sameq_3seed_mean_score": summarize_metrics(sameq_st),
            "full_pipeline_3seed_ensemble": summarize_metrics(full_st),
            "per_seed_raw": per_seed_raw,
            "per_seed_full": per_seed_full,
            "delta_raw_vs_frozen": v.compare(raw_st, ref_raw_stats["frozen"]),
            "delta_raw_vs_aligned": v.compare(raw_st, ref_raw_stats["aligned"]),
            "delta_raw_vs_corebal035": v.compare(raw_st, core_raw_st) if core_raw_st is not None else None,
            "delta_full_vs_frozen": v.compare(full_st, ref_full_stats["frozen"]),
            "delta_full_vs_uniform": v.compare(full_st, ref_full_stats["uniform"]),
            "delta_full_vs_aligned": v.compare(full_st, ref_full_stats["aligned"]),
            "delta_full_vs_corebal035": v.compare(full_st, core_full_st) if core_full_st is not None else None,
            "attribution_3seed_mean": {k: float(np.mean([d[k] for d in seed_diags])) for k in seed_diags[0]},
            "faithfulness_aopc_3seed_mean": {
                k: float(np.mean([d[k] for d in seed_aopc])) for k in seed_aopc[0]
            },
            "train_suffix_b1_auc_3seed_mean": float(np.mean(seed_b1)),
            "adebayo_permuted_seed42": adebayo,
        }
        out["systems"].append(sys_entry)

        fk = sys_entry["full_pipeline_3seed_ensemble"]
        rk = sys_entry["raw_kge_3seed_mean_score"]
        dc = sys_entry["delta_full_vs_corebal035"]
        dr = sys_entry["delta_raw_vs_corebal035"]
        print(
            f"[3-SEED {name:42s}] RAW({rk['ACC@10']:.4f}/{rk['ACC@20']:.4f} | "
            f"{rk['RPA@10']:.4f}/{rk['RPA@20']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['ACC@20']:.4f} | {fk['RPA@10']:.4f}/{fk['RPA@20']:.4f}) "
            f"dCoreFULL=({dc['ACC@10']['delta']:+.4f}/{dc['ACC@20']['delta']:+.4f}|"
            f"{dc['RPA@10']['delta']:+.4f}/{dc['RPA@20']['delta']:+.4f}) "
            f"dCoreRAW=({dr['ACC@10']['delta']:+.4f}/{dr['RPA@10']['delta']:+.4f}) "
            f"IN_Q={sys_entry['attribution_3seed_mean']['ml_in_q_corr_mean']:+.3f} "
            f"AOPC={sys_entry['faithfulness_aopc_3seed_mean']['aopc_gain_mean']:+.3f} "
            f"B1AUC={sys_entry['train_suffix_b1_auc_3seed_mean']:.3f}",
            flush=True,
        )

    SUMMARY_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    n_hashed = _write_artifact_hashes()
    print(f"Saved 3-seed confirmation summary to {SUMMARY_PATH} ({n_hashed} files hashed)", flush=True)


if __name__ == "__main__":
    main()
