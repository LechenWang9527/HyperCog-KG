"""Tier-1B post-hoc diagnostics for the 3-seed confirmation checkpoints.

This module is **read-only** with respect to every frozen artifact.  It never
trains a model and it never touches the 115-student test split or any held-out
panel.  It recomputes, from the already saved ``confirm_3seed`` checkpoints:

A. endpoint baselines and full 4-metric 10k paired bootstrap deltas;
B. exact full-branch score reconstruction and dual (top / bottleneck) AOPC
   on the clean active support ``w_content > 0``;
C. a unified 20-trial relation-permutation (Adebayo) audit plus two root-cause
   probes for the previously observed anomalies.

Every number written to ``posthoc_audit_summary.json`` is recomputed here; the
SHA-256 manifest in ``posthoc_audit_hashes.json`` covers all inputs and outputs.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.cogeer_acc.cogeer_acc import evaluate as cogeer_acc_evaluate
from tools.embedding_upgrade.evaluate import METRICS, Validation
from tools.kg_core_architecture_ab.cogbox import (
    CogBoxConfig,
    box_distance,
    entity_box,
    evaluate_cogbox_valid_gpu,
    hop_query_boxes,
    state_query_boxes,
)
from tools.kg_core_architecture_ab.cogfunc import (
    CogFuncConfig,
    _branch_vector,
    _parent_mean,
    _tail_rel,
    evaluate_cogfunc_valid_gpu,
)
from tools.kg_core_architecture_ab.common import load_ab_assets
from tools.kg_core_architecture_ab.hypercog import (
    HyperCogConfig,
    conjunctive_q_aggregate,
    current_lambda,
    evaluate_hypercog_valid_gpu,
)
from tools.kg_core_upgrade.model import _build_prereq_parent_matrix
from tools.kg_graph_innovation.kg_builder import (
    REL_HAS_DIFF,
    InnovationAssets,
    load_innovation_assets,
)
from tools.kg_graph_innovation.model import (
    InnovationConfig,
    evaluate_valid_innovation_gpu,
)

SEEDS = (42, 43, 44)
AB_OUT = ROOT / "runs/kg_core_architecture_ab_20261127"
GI_OUT = ROOT / "runs/kg_graph_innovation_20261127"
OUT_DIR = AB_OUT / "posthoc_audit"
SUMMARY_PATH = OUT_DIR / "posthoc_audit_summary.json"
HASH_PATH = OUT_DIR / "posthoc_audit_hashes.json"
ABILITY_SEED = 20261127
N_PERM_TRIALS = 20
N_PROBE1_EXTRA = 5
K_DELS = (1, 2, 3)
N_KCS = 112
N_ITEMS = 1084

# DS-19 audit table values for the "G_content + same-Q, no KGE" endpoint.  They
# are recorded for cross-checking; the frozen G_content / sameq_priority chain
# in this workspace is recomputed and reported alongside.
DS19_G_PLUS_SAMEQ_REFERENCE = {
    "ACC@10": 0.827581,
    "ACC@20": 0.819797,
    "RPA@10": 0.347642,
    "RPA@20": 0.331005,
}


# ---------------------------------------------------------------------------
# Basic pick helpers
# ---------------------------------------------------------------------------


def raw_kge_picks(scores: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Top-20 purely by descending KGE score, tie-break ascending item id."""
    ids = np.broadcast_to(pool, scores.shape)
    order = np.lexsort((ids, -scores), axis=-1)[:, :20]
    return pool[order]


def g_only_raw_picks(v: Validation) -> np.ndarray:
    """Top-20 purely by ``v.g_rank`` ascending, tie-break ascending item id."""
    ids = np.broadcast_to(v.pool, v.g_rank.shape)
    order = np.lexsort((ids, v.g_rank), axis=-1)[:, :20]
    return v.pool[order]


def _sameq_rerank(order: np.ndarray, v: Validation, k: int = 20) -> np.ndarray:
    """Frozen same-Q rerank on the first ``k`` positions of ``order``."""
    values = []
    for u, row in enumerate(order):
        strict = np.argsort(row)
        members: Dict[int, Iterable[int]] = {}
        for c in np.unique(v.classes[row[:k]]):
            group = np.flatnonzero(v.classes == c)
            find = np.lexsort((v.pool[group], strict[group], -v.priority[u, group]))
            members[int(c)] = iter(v.pool[group[find]])
        values.append([next(members[int(v.classes[old])]) for old in row[:k]])
    return np.asarray(values, dtype=np.int64)


def g_plus_sameq_picks(v: Validation) -> np.ndarray:
    """G-only coarse order followed by the frozen same-Q rerank.

    The coarse order is ``(v.g_rank, v.pool)`` ascending; ``v.pool`` is sorted,
    so the tie-break is ascending item id.  The top-20 is then reranked through
    ``v.classes`` / ``-v.priority`` exactly like ``Validation.rank``.
    """
    ids = np.broadcast_to(v.pool, v.g_rank.shape)
    order = np.lexsort((ids, v.g_rank), axis=-1)
    return _sameq_rerank(order, v)


def kge_only_rank_picks(scores3: np.ndarray, v: Validation) -> np.ndarray:
    """3-seed median/mean rank fusion without G_content and without same-Q."""
    rank = np.argsort(
        np.argsort(-scores3, axis=-1, kind="stable"), axis=-1, kind="stable"
    )
    ids = np.broadcast_to(v.pool, rank.shape)
    coarse = np.lexsort((ids, rank), axis=-1)
    r = np.argsort(coarse, axis=-1)
    avg = r.mean(0)
    fused = np.lexsort(
        (np.broadcast_to(v.pool, avg.shape), avg, np.median(r, axis=0)), axis=-1
    )
    return v.pool[fused[:, :20]]


def summarize_metric_array(values: np.ndarray) -> Dict[str, float]:
    return {m: float(values[:, i].mean()) for i, m in enumerate(METRICS)}


# ---------------------------------------------------------------------------
# Pure full-branch scoring / AOPC (shared by the audit and its unit tests)
# ---------------------------------------------------------------------------


def conjunctive_q_aggregate_np(
    per_kc: np.ndarray, weights: np.ndarray, conj_lambda: float, conj_tau: float
) -> float:
    """Numpy mirror of :func:`hypercog.conjunctive_q_aggregate` for one row."""
    per_kc = np.asarray(per_kc, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    pos = weights > 0
    if not np.any(pos):
        return 0.0
    w_safe = np.where(pos, weights, 0.0)
    safe = np.where(pos, per_kc, 0.0)
    w_norm = w_safe / max(float(w_safe.sum()), 1e-12)
    mean_score = float(np.dot(w_norm, safe))
    scaled = np.where(pos, -safe / conj_tau, -np.inf)
    max_s = float(scaled.max())
    terms = np.where(pos, w_norm * np.exp(np.where(pos, scaled - max_s, -np.inf)), 0.0)
    softmin = -conj_tau * (max_s + np.log(max(float(terms.sum()), 1e-30)))
    return float((1.0 - conj_lambda) * mean_score + conj_lambda * softmin)


def full_score_item(
    vals: np.ndarray,
    w_row: np.ndarray,
    s_hop: np.ndarray,
    s_zpd: float,
    has_parents: np.ndarray,
    prereq_hop_weight: float,
    zpd_branch_weight: float,
    conj_lambda: Optional[float] = None,
    conj_tau: Optional[float] = None,
) -> float:
    """Exact full-branch item score used by every audited arm.

    ``vals`` is the per-KC composite ``w_ml*sm + w_pk*sp + w_fr*sf``.  The
    main term is a weighted mean for linear arms and the strict Q-internal
    conjunction for nonlinear HyperCog.  The prerequisite hop and the KG ZPD
    branch are added exactly as in the corresponding scorer.
    """
    vals = np.asarray(vals, dtype=np.float64)
    w_row = np.asarray(w_row, dtype=np.float64)
    total = max(float(w_row.sum()), 1e-12)
    if total <= 1e-12:
        return 0.0
    if conj_lambda is None:
        main = float(np.dot(w_row / total, vals))
    else:
        main = conjunctive_q_aggregate_np(vals, w_row, float(conj_lambda), float(conj_tau))
    if prereq_hop_weight > 0.0:
        w_pr = w_row * np.asarray(has_parents, dtype=np.float64)
        denom = float(w_pr.sum())
        if denom > 0.0:
            main += prereq_hop_weight * float(np.dot(w_pr, np.asarray(s_hop, dtype=np.float64)) / max(denom, 1e-8))
    if zpd_branch_weight > 0.0:
        main += zpd_branch_weight * float(s_zpd)
    return float(main)


def compute_dual_aopc_from_arrays(
    vals: np.ndarray,
    w_row: np.ndarray,
    s_hop: np.ndarray,
    s_zpd: float,
    has_parents: np.ndarray,
    prereq_hop_weight: float,
    zpd_branch_weight: float,
    rng: np.random.Generator,
    k_dels: Sequence[int] = K_DELS,
    conj_lambda: Optional[float] = None,
    conj_tau: Optional[float] = None,
) -> Dict[str, Dict[int, float]]:
    """Dual (top vs bottleneck) deletion AOPC for one (student, item) row.

    ``active_kcs`` is the clean support ``w_row > 0``, so a KC with ``q > 0``
    but ``w_content == 0`` can never be selected for deletion.  The kept
    weights are renormalised to sum one and the prerequisite hop term is
    reweighted through the same kept weights.
    """
    vals = np.asarray(vals, dtype=np.float64)
    w_row = np.asarray(w_row, dtype=np.float64)
    active = np.flatnonzero(w_row > 0)
    inactive = np.flatnonzero(w_row <= 0)
    s_full = full_score_item(
        vals, w_row, s_hop, s_zpd, has_parents,
        prereq_hop_weight, zpd_branch_weight, conj_lambda, conj_tau,
    )
    out: Dict[str, Dict[int, float]] = {
        "top_del": {}, "bot_lift": {}, "rand_drop": {}, "rand_lift": {}, "out_q_leak": {},
    }

    def _deleted_score(indices: np.ndarray) -> float:
        w_new = w_row.copy()
        w_new[indices] = 0.0
        w_new /= max(float(w_new.sum()), 1e-12)
        return full_score_item(
            vals, w_new, s_hop, s_zpd, has_parents,
            prereq_hop_weight, zpd_branch_weight, conj_lambda, conj_tau,
        )

    for k_del in k_dels:
        if len(active) <= k_del:
            continue
        order_desc = active[np.argsort(-vals[active], kind="stable")]
        order_asc = active[np.argsort(vals[active], kind="stable")]
        s_top = _deleted_score(order_desc[:k_del])
        s_bot = _deleted_score(order_asc[:k_del])
        rand_in = rng.choice(active, k_del, replace=False)
        s_rand = _deleted_score(rand_in)
        out["top_del"][k_del] = float(s_full - s_top)
        out["bot_lift"][k_del] = float(s_bot - s_full)
        out["rand_drop"][k_del] = float(s_full - s_rand)
        out["rand_lift"][k_del] = float(s_rand - s_full)
        if len(inactive) >= k_del:
            rand_out = rng.choice(inactive, k_del, replace=False)
            s_out = _deleted_score(rand_out)
            out["out_q_leak"][k_del] = float(abs(s_full - s_out))
    return out


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def bootstrap_ci(vec: np.ndarray, draws: np.ndarray) -> List[float]:
    ci = np.quantile(vec[draws].mean(1), [0.025, 0.975], axis=0)
    return [float(ci[0]), float(ci[1])]


# ---------------------------------------------------------------------------
# Checkpoints, scoring and per-KC decomposition
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 16):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {
            key: np.array(payload[key])
            for key in payload.files
            if key not in ("scores", "raw_stats", "full_stats")
        }


def _load_scores(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        return np.array(payload["scores"], dtype=np.float64)


def load_reference_scores() -> Dict[str, np.ndarray]:
    """Frozen / uniform / aligned 3-seed score tensors."""
    out = {"frozen": np.asarray(Validation().old_scores, dtype=np.float64)}
    for group in ("uniform", "aligned"):
        arrs = []
        for seed in SEEDS:
            path = ROOT / f"runs/embedding_upgrade_20261124/{group}/seed{seed}/valid.npz"
            with np.load(path, allow_pickle=False) as payload:
                arrs.append(np.array(payload["scores"], dtype=np.float64))
        out[group] = np.stack(arrs, axis=0)
    return out


class SystemSpec:
    """One confirmed system: family, config and checkpoint directory."""

    def __init__(self, name: str, family: str, branch: str, config: dict, directory: Path):
        self.name = name
        self.family = family          # box | func | hyper | ptkg
        self.branch = branch          # ab | gi
        self.config = config
        self.directory = directory
        if family == "box":
            self.cfg = CogBoxConfig(**config)
        elif family == "func":
            self.cfg = CogFuncConfig(**config)
        elif family == "hyper":
            self.cfg = HyperCogConfig(**config)
        else:
            self.cfg = InnovationConfig(**config)

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_system_specs() -> List[SystemSpec]:
    ab_summary = json.loads((AB_OUT / "confirm_3seed_summary.json").read_text(encoding="utf-8"))
    gi_summary = json.loads((GI_OUT / "confirm_3seed_summary.json").read_text(encoding="utf-8"))
    specs: List[SystemSpec] = []
    for entry in ab_summary["systems"]:
        family = entry["family"]
        specs.append(
            SystemSpec(
                entry["name"], family, "ab", dict(entry["config"]),
                AB_OUT / "confirm_3seed" / entry["name"],
            )
        )
    for entry in gi_summary["systems"]:
        specs.append(
            SystemSpec(
                entry["name"], "ptkg", "gi", dict(entry["config"]),
                GI_OUT / "confirm_3seed" / entry["name"],
            )
        )
    return specs


def _eval_family_scores(assets_ab, assets_gi, spec: SystemSpec, ckpt: dict, pool: np.ndarray):
    if spec.family == "box":
        return evaluate_cogbox_valid_gpu(assets_ab, ckpt, pool, spec.cfg)
    if spec.family == "func":
        return evaluate_cogfunc_valid_gpu(assets_ab, ckpt, pool, spec.cfg)
    if spec.family == "hyper":
        return evaluate_hypercog_valid_gpu(assets_ab, ckpt, pool, spec.cfg)
    return evaluate_valid_innovation_gpu(assets_gi, ckpt["entity"], ckpt["relation"], pool, spec.cfg)


def _hyper_lambda(ckpt: dict, cfg: HyperCogConfig, device: torch.device):
    if cfg.agg_mode == "linear":
        return None
    if cfg.agg_mode == "softmin":
        return float(cfg.conj_lambda)
    logit = torch.tensor(float(np.asarray(ckpt["lam_logit"]).reshape(-1)[0]), dtype=torch.float32, device=device)
    return float(current_lambda(logit, cfg))


def per_kc_arrays(
    assets_ab,
    assets_gi,
    spec: SystemSpec,
    ckpt: dict,
    user: int,
    item_pool_positions: np.ndarray,
    v: Validation,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-KC composite ``(n,112)``, hop ``(n,112)`` and ZPD ``(n,)``."""
    device = spec.device
    base = assets_ab.base
    e = torch.tensor(ckpt["entity"], dtype=torch.float32, device=device)
    r = torch.tensor(ckpt["relation"], dtype=torch.float32, device=device)
    params = {
        key: torch.tensor(value, dtype=torch.float32, device=device)
        for key, value in ckpt.items()
        if key.startswith(("rho_", "C_"))
    }
    kc_local = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_ids = torch.tensor(base.ex_local[v.pool[item_pool_positions]], dtype=torch.long, device=device)
    ex_c = e[ex_ids]
    ml_ids = torch.tensor(base.ml_valid[user], dtype=torch.long, device=device)
    pk_ids = torch.tensor(base.pk_valid[user], dtype=torch.long, device=device)
    fr_ids_np = (
        assets_gi.kcfr_valid_rel[user]
        if spec.family == "ptkg" and spec.cfg.kcfr_mode == "dedicated"
        else base.frkc_valid[user]
    )
    fr_ids = torch.tensor(fr_ids_np, dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    p_mat = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask = torch.tensor(p_mask_np, dtype=torch.float32, device=device)
    has_parents_np = p_mask_np.sum(axis=1) > 0
    with torch.no_grad():
        if spec.family == "box":
            aq = state_query_boxes(e, r, params, kc_local, ml_ids[None], (base.rel_rec,), spec.cfg)
            bq = state_query_boxes(e, r, params, kc_local, pk_ids[None], (base.rel_rec,), spec.cfg)
            fq = state_query_boxes(e, r, params, kc_local, fr_ids[None], (base.rel_rec,), spec.cfg)
            hp = hop_query_boxes(
                e, r, params, kc_local, ml_ids[None], (base.rel_rec,),
                base.rel_prereq, p_mat, p_mask, spec.cfg,
            )
            it_dl, it_dr = entity_box(e, params, ex_ids, spec.cfg)

            def _sm(q):
                return 12.0 - box_distance(
                    ex_c[:, None, :], it_dl[:, None, :], it_dr[:, None, :],
                    q[0][0][None, :, :], q[1][0][None, :, :], q[2][0][None, :, :],
                    spec.cfg.box_mode, spec.cfg.alpha_in, spec.cfg.outside_weight,
                )

            sm, sp, sf = _sm(aq), _sm(bq), _sm(fq)
            hop = _sm(hp)
            vals = spec.cfg.w_ml * sm + spec.cfg.w_pk * sp + spec.cfg.w_fr * sf
            zpd = np.zeros((len(item_pool_positions),), dtype=np.float64)
        elif spec.family == "func":
            ml_cont = torch.tensor(np.asarray(base.valid_mastery[user], dtype=np.float32), device=device)
            pk_cont = torch.tensor(np.asarray(base.valid_demand[user], dtype=np.float32), device=device)
            fr_cont = torch.tensor(np.asarray(assets_ab.valid_frkc_cont[user], dtype=np.float32), device=device)

            def _vec(ids, cont, group):
                return _branch_vector(e[kc_local], ids, cont, group, params, r, spec.cfg) + _tail_rel(
                    r, base.rel_rec, spec.cfg
                )

            def _sm(vec):
                return 12.0 - (vec[:, None, :] - ex_c[None, :, :]).abs().sum(dim=-1)

            ml_vec = _vec(ml_ids, ml_cont, 0)
            sm = _sm(ml_vec).T
            sp = _sm(_vec(pk_ids, pk_cont, 1)).T
            sf = _sm(_vec(fr_ids, fr_cont, 2)).T
            hop = _sm(
                _parent_mean(ml_vec[None], p_mat, p_mask)[0] + _tail_rel(r, base.rel_prereq, spec.cfg)
            ).T
            vals = spec.cfg.w_ml * sm + spec.cfg.w_pk * sp + spec.cfg.w_fr * sf
            zpd = np.zeros((len(item_pool_positions),), dtype=np.float64)
        elif spec.family == "hyper":
            rec_v = r[base.rel_rec]

            def _sm(vec):
                return 12.0 - (vec[:, None, :] - ex_c[None, :, :]).abs().sum(dim=-1)

            ml_vec = e[kc_local] + r[ml_ids] + rec_v
            sm = _sm(ml_vec).T
            sp = _sm(e[kc_local] + r[pk_ids] + rec_v).T
            sf = _sm(e[kc_local] + r[fr_ids] + rec_v).T
            hop = _sm(_parent_mean(ml_vec[None], p_mat, p_mask)[0] + r[base.rel_prereq]).T
            vals = spec.cfg.w_ml * sm + spec.cfg.w_pk * sp + spec.cfg.w_fr * sf
            zpd = np.zeros((len(item_pool_positions),), dtype=np.float64)
        else:
            rec_v = r[base.rel_rec]

            def _sm(vec):
                return 12.0 - (vec[:, None, :] - ex_c[None, :, :]).abs().sum(dim=-1)

            ml_vec = e[kc_local] + r[ml_ids] + rec_v
            sm = _sm(ml_vec).T
            sp = _sm(e[kc_local] + r[pk_ids] + rec_v).T
            sf = _sm(e[kc_local] + r[fr_ids] + rec_v).T
            hop = _sm(
                _parent_mean((e[kc_local] + r[ml_ids] + r[base.rel_prereq] + rec_v)[None], p_mat, p_mask)[0]
            ).T
            vals = spec.cfg.w_ml * sm + spec.cfg.w_pk * sp + spec.cfg.w_fr * sf
            if spec.cfg.zpd_branch_weight > 0:
                zpd_target = e[torch.tensor(assets_gi.valid_ability_lvl_local[user], dtype=torch.long, device=device)] - r[REL_HAS_DIFF]
                zpd = (12.0 - (zpd_target[None, :] - ex_c).abs().sum(dim=-1)).cpu().numpy().astype(np.float64)
            else:
                zpd = np.zeros((len(item_pool_positions),), dtype=np.float64)
    return (
        vals.cpu().numpy().astype(np.float64),
        hop.cpu().numpy().astype(np.float64),
        zpd,
    )


def _lam_tau(spec: SystemSpec, ckpt: dict):
    if spec.family == "hyper" and spec.cfg.agg_mode != "linear":
        return _hyper_lambda(ckpt, spec.cfg, spec.device), float(spec.cfg.conj_tau)
    return None, None


# ---------------------------------------------------------------------------
# Module A: endpoint baselines and bootstrap deltas
# ---------------------------------------------------------------------------


def module_a(v: Validation, specs: List[SystemSpec], refs: Dict[str, np.ndarray]) -> Dict:
    g_plus = g_plus_sameq_picks(v)
    g_plus_stats = v.metric(g_plus)
    g_plus_summary = summarize_metric_array(g_plus_stats)
    g_only_stats = v.metric(g_only_raw_picks(v))

    def _literature_deviation(summary: Dict[str, float]) -> Dict[str, float]:
        return {m: float(summary[m] - DS19_G_PLUS_SAMEQ_REFERENCE[m]) for m in METRICS}

    ref_full = {name: v.metric(v.rank(refs[name])) for name in refs}
    core_full_ab = None
    core_full_gi = None

    system_score_cache: Dict[str, np.ndarray] = {}
    sys_entries: List[Dict] = []
    for spec in specs:
        scores3 = np.stack(
            [_load_scores(spec.directory / f"seed{seed}.npz") for seed in SEEDS], axis=0
        )
        system_score_cache[spec.name] = scores3
        if spec.name == "Confirm_00_CoreBal035_Baseline":
            core_full_ab = v.metric(v.rank(scores3))
        if spec.name == "Core_Bal035":
            core_full_gi = v.metric(v.rank(scores3))
    for spec in specs:
        scores3 = system_score_cache[spec.name]
        full_stats = v.metric(v.rank(scores3))
        raw_stats = v.metric(raw_kge_picks(scores3.mean(0), v.pool))
        sameq_stats = v.metric(_sameq_picks_from_scores(scores3.mean(0), v))
        kge_only_stats = v.metric(kge_only_rank_picks(scores3, v))
        core = core_full_ab if spec.branch == "ab" else core_full_gi
        sys_entries.append(
            {
                "name": spec.name,
                "branch": spec.branch,
                "family": spec.family,
                "endpoints": {
                    "raw_kge_3seed_mean_score": summarize_metric_array(raw_stats),
                    "kge_sameq_3seed_mean_score": summarize_metric_array(sameq_stats),
                    "kge_only_rank_3seed_ensemble": summarize_metric_array(kge_only_stats),
                    "full_pipeline_3seed_ensemble": summarize_metric_array(full_stats),
                },
                "delta_full_vs_g_plus_sameq": v.compare(full_stats, g_plus_stats),
                "delta_full_vs_aligned": v.compare(full_stats, ref_full["aligned"]),
                "delta_full_vs_corebal035": v.compare(full_stats, core),
                "kge_marginal_on_top_of_g_and_sameq": {
                    "raw": v.compare(raw_stats, g_plus_stats),
                    "sameq": v.compare(sameq_stats, g_plus_stats),
                    "kge_only_rank": v.compare(kge_only_stats, g_plus_stats),
                    "full": v.compare(full_stats, g_plus_stats),
                },
            }
        )
    ref_entries = []
    for name in ("frozen", "uniform", "aligned"):
        ref_entries.append(
            {
                "name": name,
                "endpoints": {
                    "raw_kge_3seed_mean_score": summarize_metric_array(
                        v.metric(raw_kge_picks(refs[name].mean(0), v.pool))
                    ),
                    "kge_sameq_3seed_mean_score": summarize_metric_array(
                        v.metric(_sameq_picks_from_scores(refs[name].mean(0), v))
                    ),
                    "kge_only_rank_3seed_ensemble": summarize_metric_array(
                        v.metric(kge_only_rank_picks(refs[name], v))
                    ),
                    "full_pipeline_3seed_ensemble": summarize_metric_array(ref_full[name]),
                },
                "delta_full_vs_g_plus_sameq": v.compare(ref_full[name], g_plus_stats),
                "delta_full_vs_aligned": v.compare(ref_full[name], ref_full["aligned"]),
                "delta_full_vs_corebal035": v.compare(ref_full[name], core_full_ab),
            }
        )
    return {
        "g_only_raw_picks": summarize_metric_array(g_only_stats),
        "g_plus_sameq_picks": g_plus_summary,
        "ds19_reference": DS19_G_PLUS_SAMEQ_REFERENCE,
        "ds19_reproduction_deviation": _literature_deviation(g_plus_summary),
        "systems": sys_entries,
        "references": ref_entries,
    }


def _sameq_picks_from_scores(scores: np.ndarray, v: Validation, k: int = 20) -> np.ndarray:
    ids = np.broadcast_to(v.pool, scores.shape)
    order = np.lexsort((ids, -scores), axis=-1)
    values = []
    for u, row in enumerate(order):
        strict = np.argsort(row)
        members: Dict[int, Iterable[int]] = {}
        for c in np.unique(v.classes[row[:k]]):
            group = np.flatnonzero(v.classes == c)
            find = np.lexsort((v.pool[group], strict[group], -v.priority[u, group]))
            members[int(c)] = iter(v.pool[group[find]])
        values.append([next(members[int(v.classes[old])]) for old in row[:k]])
    return np.asarray(values, dtype=np.int64)


# ---------------------------------------------------------------------------
# Module B: full-branch reconstruction and dual AOPC
# ---------------------------------------------------------------------------


def _pool_positions(v: Validation) -> Dict[int, int]:
    return {int(item): pos for pos, item in enumerate(v.pool.tolist())}


def _reconstruction_pass(v, specs, assets_ab, assets_gi) -> Dict[str, float]:
    """Exact reconstruction error on the saved Raw-KGE Top-10 grid."""
    worst = 0.0
    per_system: Dict[str, float] = {}
    has_parents = _build_prereq_parent_matrix(assets_ab.base)[1].sum(axis=1) > 0
    pool_pos = _pool_positions(v)
    for spec in specs:
        err = 0.0
        for seed in SEEDS:
            ckpt = _load_checkpoint(spec.directory / f"seed{seed}.npz")
            scores = _load_scores(spec.directory / f"seed{seed}.npz")
            lam, tau = _lam_tau(spec, ckpt)
            top = raw_kge_picks(scores, v.pool)[:, :10]
            for u in range(len(v.uids)):
                idxs = np.asarray([pool_pos[int(it)] for it in top[u]])
                vals, hop, zpd = per_kc_arrays(assets_ab, assets_gi, spec, ckpt, u, idxs, v)
                w = assets_ab.base.w_content[v.pool][idxs].astype(np.float64)
                zweight = float(getattr(spec.cfg, "zpd_branch_weight", 0.0))
                for j, p_idx in enumerate(idxs):
                    s = full_score_item(
                        vals[j], w[j], hop[j], zpd[j], has_parents,
                        float(spec.cfg.prereq_hop_weight), zweight, lam, tau,
                    )
                    err = max(err, abs(s - scores[u, p_idx]))
        per_system[spec.name] = float(err)
        worst = max(worst, err)
    return {"max_score_reconstruction_err": float(worst), "per_system": per_system}


def _dual_aopc_for_system(
    v, spec, assets_ab, assets_gi, seeds: Sequence[int]
) -> Dict[str, object]:
    base = assets_ab.base
    has_parents = _build_prereq_parent_matrix(base)[1].sum(axis=1) > 0
    zweight = float(getattr(spec.cfg, "zpd_branch_weight", 0.0))
    hpw = float(spec.cfg.prereq_hop_weight)
    per_seed_student = {
        "top_gain": [], "bot_gain": [], "top_drop": [], "bot_lift": [],
        "rand_drop": [], "rand_lift": [], "out_leak": [],
    }
    per_k_accum = {f"{name}_k{k}": [] for name in ("top_del", "bot_lift", "rand_drop", "rand_lift", "out_q_leak") for k in K_DELS}

    for seed in seeds:
        ckpt = _load_checkpoint(spec.directory / f"seed{seed}.npz")
        scores = _load_scores(spec.directory / f"seed{seed}.npz")
        lam, tau = _lam_tau(spec, ckpt)
        rng = np.random.default_rng(ABILITY_SEED)
        top = raw_kge_picks(scores, v.pool)[:, :10]
        pool_pos = _pool_positions(v)
        stu_top, stu_bot = [], []
        stu_top_drop, stu_bot_lift = [], []
        stu_rand_drop, stu_rand_lift, stu_out = [], [], []
        vals_all, hop_all, zpd_all, w_all = [], [], [], []
        for u in range(len(v.uids)):
            idxs = np.asarray([pool_pos[int(it)] for it in top[u]])
            vals, hop, zpd = per_kc_arrays(assets_ab, assets_gi, spec, ckpt, u, idxs, v)
            vals_all.append(vals)
            hop_all.append(hop)
            zpd_all.append(zpd)
            w_all.append(base.w_content[v.pool][idxs].astype(np.float64))
        for u in range(len(v.uids)):
            top_gain_u, bot_gain_u = [], []
            top_drop_u, bot_lift_u = [], []
            rand_drop_u, rand_lift_u, out_u = [], [], []
            gains_t, gains_b = [], []
            for j in range(len(top[u])):
                res = compute_dual_aopc_from_arrays(
                    vals_all[u][j], w_all[u][j], hop_all[u][j], zpd_all[u][j],
                    has_parents, hpw, zweight, rng, K_DELS, lam, tau,
                )
                for k in K_DELS:
                    if k in res["top_del"]:
                        per_k_accum[f"top_del_k{k}"].append(res["top_del"][k])
                        per_k_accum[f"bot_lift_k{k}"].append(res["bot_lift"][k])
                        per_k_accum[f"rand_drop_k{k}"].append(res["rand_drop"][k])
                        per_k_accum[f"rand_lift_k{k}"].append(res["rand_lift"][k])
                        top_drop_u.append(res["top_del"][k])
                        bot_lift_u.append(res["bot_lift"][k])
                        rand_drop_u.append(res["rand_drop"][k])
                        rand_lift_u.append(res["rand_lift"][k])
                        gains_t.append(res["top_del"][k] - res["rand_drop"][k])
                        gains_b.append(res["bot_lift"][k] - res["rand_lift"][k])
                    if k in res["out_q_leak"]:
                        per_k_accum[f"out_q_leak_k{k}"].append(res["out_q_leak"][k])
                        out_u.append(res["out_q_leak"][k])
            stu_top.append(_mean(gains_t))
            stu_bot.append(_mean(gains_b))
            stu_top_drop.append(_mean(top_drop_u))
            stu_bot_lift.append(_mean(bot_lift_u))
            stu_rand_drop.append(_mean(rand_drop_u))
            stu_rand_lift.append(_mean(rand_lift_u))
            stu_out.append(float(np.max(out_u)) if out_u else 0.0)
        for key, vec in (
            ("top_gain", stu_top), ("bot_gain", stu_bot),
            ("top_drop", stu_top_drop), ("bot_lift", stu_bot_lift),
            ("rand_drop", stu_rand_drop), ("rand_lift", stu_rand_lift),
            ("out_leak", stu_out),
        ):
            per_seed_student[key].append(np.asarray(vec, dtype=np.float64))

    def _seed_mean(key: str) -> np.ndarray:
        return np.mean(np.stack(per_seed_student[key], axis=0), axis=0)

    top_vec = _seed_mean("top_gain")
    bot_vec = _seed_mean("bot_gain")
    summary = {
        "top_gain": float(top_vec.mean()),
        "top_gain_ci95": bootstrap_ci(top_vec, v.draws),
        "bot_lift_gain": float(bot_vec.mean()),
        "bot_lift_gain_ci95": bootstrap_ci(bot_vec, v.draws),
        "bot_to_top_ratio": float(bot_vec.mean() / max(top_vec.mean(), 1e-9)),
        "top_del_mean": float(_seed_mean("top_drop").mean()),
        "bot_lift_mean": float(_seed_mean("bot_lift").mean()),
        "rand_drop_mean": float(_seed_mean("rand_drop").mean()),
        "rand_lift_mean": float(_seed_mean("rand_lift").mean()),
        "max_out_q_leak": float(_seed_mean("out_leak").max()),
        "per_k": {
            name: {str(k): _mean(per_k_accum[f"{name}_k{k}"]) for k in K_DELS}
            for name in ("top_del", "bot_lift", "rand_drop", "rand_lift", "out_q_leak")
        },
        "student_vectors": {"top_gain": top_vec, "bot_gain": bot_vec},
    }
    return summary


def _controlled_counterfactual(v, assets_ab) -> Dict[str, object]:
    """Confirm_00 seed42 weights with only the aggregation switched."""
    spec = SystemSpec(
        "Confirm_00_CoreBal035_Baseline", "hyper", "ab",
        json.loads((AB_OUT / "confirm_3seed_summary.json").read_text(encoding="utf-8"))["systems"][0]["config"],
        AB_OUT / "confirm_3seed/Confirm_00_CoreBal035_Baseline",
    )
    ckpt = _load_checkpoint(spec.directory / "seed42.npz")
    scores = _load_scores(spec.directory / "seed42.npz")
    base = assets_ab.base
    has_parents = _build_prereq_parent_matrix(base)[1].sum(axis=1) > 0
    top = raw_kge_picks(scores, v.pool)[:, :10]
    pool_pos = _pool_positions(v)
    variants = [
        ("linear", None, None),
        ("softmin_lam030_tau15", 0.30, 1.5),
        ("softmin_lam045_tau08", 0.45, 0.8),
    ]
    out = {}
    for label, lam, tau in variants:
        rng = np.random.default_rng(ABILITY_SEED)
        top_means, bot_means = {k: [] for k in K_DELS}, {k: [] for k in K_DELS}
        for u in range(len(v.uids)):
            idxs = np.asarray([pool_pos[int(it)] for it in top[u]])
            vals, hop, zpd = per_kc_arrays(assets_ab, assets_ab, spec, ckpt, u, idxs, v)
            w = base.w_content[v.pool][idxs].astype(np.float64)
            for j in range(len(idxs)):
                res = compute_dual_aopc_from_arrays(
                    vals[j], w[j], hop[j], zpd[j], has_parents,
                    float(spec.cfg.prereq_hop_weight), 0.0, rng, K_DELS, lam, tau,
                )
                for k in K_DELS:
                    if k in res["top_del"]:
                        top_means[k].append(res["top_del"][k])
                        bot_means[k].append(res["bot_lift"][k])
        out[label] = {
            "top_del_mean": _mean([v_ for k in K_DELS for v_ in top_means[k]]),
            "bot_lift_mean": _mean([v_ for k in K_DELS for v_ in bot_means[k]]),
            "top_del_per_k": {str(k): _mean(top_means[k]) for k in K_DELS},
            "bot_lift_per_k": {str(k): _mean(bot_means[k]) for k in K_DELS},
        }
    return out


# ---------------------------------------------------------------------------
# Module C: permutation (Adebayo) audit and probes
# ---------------------------------------------------------------------------


def permute_checkpoint(ckpt: dict, spec: SystemSpec, rng: np.random.Generator, permute_entities: bool = False) -> dict:
    """Permute relation rows (and functional columns) exactly as audited."""
    out = {key: np.array(value, copy=True) for key, value in ckpt.items()}
    relation = np.array(out["relation"], dtype=np.float32, copy=True)
    n_rel = relation.shape[0]
    rel_perm = rng.permutation(n_rel)
    relation[:] = relation[rel_perm]
    if spec.family == "box":
        for key in ("rho_rel_delta", "rho_rel_l", "rho_rel_r"):
            if key in out:
                arr = np.array(out[key], dtype=np.float32, copy=True)
                arr[:] = arr[rel_perm]
                out[key] = arr
    elif spec.family == "func":
        if n_rel == 3:
            # ChebPure: permute rows and feature columns, plus all C_* columns.
            col_perm = rng.permutation(relation.shape[1])
            relation = relation[rng.permutation(3)][:, col_perm]
            for key in sorted(out):
                if key.startswith("C_"):
                    table = np.array(out[key], dtype=np.float32, copy=True)
                    out[key] = table[:, col_perm]
        else:
            # ResGated: 306 rows; permute relation rows and C_res_*/C_gate_* columns.
            col_perm = rng.permutation(relation.shape[1])
            for key in sorted(out):
                if key.startswith(("C_res_", "C_gate_")):
                    table = np.array(out[key], dtype=np.float32, copy=True)
                    out[key] = table[:, col_perm]
    out["relation"] = relation
    if permute_entities:
        entity = np.array(out["entity"], dtype=np.float32, copy=True)
        ent_perm = rng.permutation(entity.shape[0])
        entity[:] = entity[ent_perm]
        out["entity"] = entity
    return out


def _scores_for_ckpt(assets_ab, assets_gi, spec: SystemSpec, ckpt: dict, v: Validation):
    scores, diag = _eval_family_scores(assets_ab, assets_gi, spec, ckpt, v.pool)
    return np.asarray(scores, dtype=np.float64), diag


def _full_aopc_for_ckpt(assets_ab, assets_gi, spec, ckpt, scores, v, seed: int) -> Dict[str, float]:
    base = assets_ab.base
    has_parents = _build_prereq_parent_matrix(base)[1].sum(axis=1) > 0
    zweight = float(getattr(spec.cfg, "zpd_branch_weight", 0.0))
    hpw = float(spec.cfg.prereq_hop_weight)
    lam, tau = _lam_tau(spec, ckpt)
    rng = np.random.default_rng(seed)
    top = raw_kge_picks(scores, v.pool)[:, :10]
    pool_pos = _pool_positions(v)
    gains_t, gains_b = [], []
    out_leak = []
    for u in range(len(v.uids)):
        idxs = np.asarray([pool_pos[int(it)] for it in top[u]])
        vals, hop, zpd = per_kc_arrays(assets_ab, assets_gi, spec, ckpt, u, idxs, v)
        w = base.w_content[v.pool][idxs].astype(np.float64)
        stu_t, stu_b = [], []
        for j in range(len(idxs)):
            res = compute_dual_aopc_from_arrays(
                vals[j], w[j], hop[j], zpd[j], has_parents, hpw, zweight,
                rng, K_DELS, lam, tau,
            )
            for k in K_DELS:
                if k in res["top_del"]:
                    stu_t.append(res["top_del"][k] - res["rand_drop"][k])
                    stu_b.append(res["bot_lift"][k] - res["rand_lift"][k])
                if k in res["out_q_leak"]:
                    out_leak.append(res["out_q_leak"][k])
        gains_t.append(_mean(stu_t))
        gains_b.append(_mean(stu_b))
    return {
        "top_gain": float(np.mean(gains_t)),
        "bot_gain": float(np.mean(gains_b)),
        "max_out_q_leak": float(max(out_leak)) if out_leak else 0.0,
    }


def _old_proxy_aopc(scores: np.ndarray, spec, ckpt, assets_ab, assets_gi, v: Validation) -> Dict[str, float]:
    """Legacy three-branch linear proxy AOPC (no hop, no ZPD, no clean support)."""
    base = assets_ab.base
    q_mask = base.q[v.pool] > 0
    item_w = base.w_content[v.pool]
    top = raw_kge_picks(scores, v.pool)[:, :10]
    pool_pos = _pool_positions(v)
    rng = np.random.default_rng(ABILITY_SEED)
    per_k_top = {k: [] for k in K_DELS}
    per_k_rand = {k: [] for k in K_DELS}
    per_k_out = {k: [] for k in K_DELS}
    for u in range(len(v.uids)):
        idxs = np.asarray([pool_pos[int(it)] for it in top[u]])
        vals, _, _ = per_kc_arrays(assets_ab, assets_gi, spec, ckpt, u, idxs, v)
        for j, p_idx in enumerate(idxs):
            w = item_w[p_idx].astype(np.float64)
            row = vals[j]
            s_full = float(np.dot(w, row))
            in_kcs = np.flatnonzero(q_mask[p_idx])
            out_kcs = np.flatnonzero(~q_mask[p_idx])
            order = in_kcs[np.argsort(-row[in_kcs], kind="stable")]
            for k in K_DELS:
                if len(in_kcs) <= k:
                    continue
                w_t = w.copy()
                w_t[order[:k]] = 0.0
                w_t /= max(float(w_t.sum()), 1e-12)
                per_k_top[k].append(s_full - float(np.dot(w_t, row)))
                r_in = rng.choice(in_kcs, k, replace=False)
                w_r = w.copy()
                w_r[r_in] = 0.0
                w_r /= max(float(w_r.sum()), 1e-12)
                per_k_rand[k].append(s_full - float(np.dot(w_r, row)))
                if len(out_kcs) >= k:
                    r_out = rng.choice(out_kcs, k, replace=False)
                    w_o = w.copy()
                    w_o[r_out] = 0.0
                    w_o /= max(float(w_o.sum()), 1e-12)
                    per_k_out[k].append(abs(s_full - float(np.dot(w_o, row))))
    top = {k: _mean(per_k_top[k]) for k in K_DELS}
    rand = {k: _mean(per_k_rand[k]) for k in K_DELS}
    return {
        "aopc_top_mean": float(np.mean([top[k] for k in K_DELS])),
        "aopc_gain_mean": float(np.mean([top[k] - rand[k] for k in K_DELS])),
        "per_k_gain": {str(k): top[k] - rand[k] for k in K_DELS},
        "out_q_leak": float(max([_mean(per_k_out[k]) for k in K_DELS])),
    }


def _jaccard_mean(top_a: np.ndarray, top_b: np.ndarray) -> float:
    values = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(top_a, top_b)]
    return float(np.mean(values))


def _cohort_r2(scores: np.ndarray) -> float:
    mean_vec = scores.mean(axis=0)
    values = []
    for row in scores:
        if np.std(row) < 1e-12 or np.std(mean_vec) < 1e-12:
            values.append(0.0)
            continue
        r = float(np.corrcoef(row, mean_vec)[0, 1])
        values.append(r * r)
    return float(np.mean(values))


def module_c(v, specs, assets_ab, assets_gi) -> Dict:
    trial_metrics = {
        "raw_acc10": [], "raw_rpa10": [], "ml_in_q_corr": [],
        "full_aopc_top_gain": [], "full_aopc_bot_lift_gain": [],
    }
    per_system: Dict[str, object] = {}
    original = {}
    for spec in specs:
        scores0, diag0 = _scores_for_ckpt(
            assets_ab, assets_gi, spec, _load_checkpoint(spec.directory / "seed42.npz"), v
        )
        original[spec.name] = scores0
        trials = {key: [] for key in trial_metrics}
        detail = []
        for t in range(N_PERM_TRIALS):
            rng = np.random.default_rng(ABILITY_SEED + t)
            ckpt = _load_checkpoint(spec.directory / "seed42.npz")
            perm = permute_checkpoint(ckpt, spec, rng)
            scores, diag = _scores_for_ckpt(assets_ab, assets_gi, spec, perm, v)
            raw = summarize_metric_array(v.metric(raw_kge_picks(scores, v.pool)))
            aopc = _full_aopc_for_ckpt(assets_ab, assets_gi, spec, perm, scores, v, ABILITY_SEED)
            row = {
                "trial": t,
                "raw_acc10": raw["ACC@10"],
                "raw_rpa10": raw["RPA@10"],
                "ml_in_q_corr": float(diag["ml_in_q_corr_mean"]),
                "full_aopc_top_gain": aopc["top_gain"],
                "full_aopc_bot_lift_gain": aopc["bot_gain"],
                "top10_jaccard_vs_original": _jaccard_mean(
                    raw_kge_picks(scores0, v.pool)[:, :10],
                    raw_kge_picks(scores, v.pool)[:, :10],
                ),
            }
            detail.append(row)
            for key in trials:
                trials[key].append(row[key])

        def _stats(values: Sequence[float]) -> Dict[str, float]:
            arr = np.asarray(values, dtype=np.float64)
            return {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=0)),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "p2_5": float(np.quantile(arr, 0.025)),
                "p97_5": float(np.quantile(arr, 0.975)),
            }

        per_system[spec.name] = {
            "trials": _stats_block(trials),
            "trial_detail": detail,
        }

    probe1 = _probe_chebpure_residual(v, specs, assets_ab, assets_gi, original)
    probe2 = _probe_dedkcfr_anomaly(v, specs, assets_ab, assets_gi, original, per_system)
    return {"systems": per_system, "probe1": probe1, "probe2": probe2}


def _stats_block(trials: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for key, values in trials.items():
        arr = np.asarray(values, dtype=np.float64)
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "p2_5": float(np.quantile(arr, 0.025)),
            "p97_5": float(np.quantile(arr, 0.975)),
            "values": [float(x) for x in arr],
        }
    return out


def _probe_chebpure_residual(v, specs, assets_ab, assets_gi, original: Dict[str, np.ndarray]) -> Dict:
    names = ["Confirm_00_CoreBal035_Baseline", "Confirm_02_PlanB_CogFunc_ChebPure_M32"]
    specs_by_name = {s.name: s for s in specs}
    out = {}
    for name in names:
        spec = specs_by_name[name]
        base_scores = original[name]
        base_top = raw_kge_picks(base_scores, v.pool)[:, :10]
        ckpt = _load_checkpoint(spec.directory / "seed42.npz")
        rng = np.random.default_rng(ABILITY_SEED)
        perm = permute_checkpoint(ckpt, spec, rng)
        scores_p, _ = _scores_for_ckpt(assets_ab, assets_gi, spec, perm, v)
        top_p = raw_kge_picks(scores_p, v.pool)[:, :10]
        extra = []
        for t in range(N_PROBE1_EXTRA):
            rng2 = np.random.default_rng(ABILITY_SEED + 1000 + t)
            perm_e = permute_checkpoint(ckpt, spec, rng2, permute_entities=True)
            sc_e, _ = _scores_for_ckpt(assets_ab, assets_gi, spec, perm_e, v)
            extra.append(
                {
                    "trial": t,
                    "jaccard_vs_original": _jaccard_mean(base_top, raw_kge_picks(sc_e, v.pool)[:, :10]),
                    "r2_vs_original_mean_vector": _cohort_r2(sc_e),
                }
            )
        out[name] = {
            "original": {"jaccard_self": 1.0, "cohort_r2": _cohort_r2(base_scores)},
            "relation_permuted": {
                "jaccard_vs_original": _jaccard_mean(base_top, top_p),
                "cohort_r2": _cohort_r2(scores_p),
            },
            "entity_and_relation_permuted": {
                "mean_jaccard_vs_original": float(np.mean([x["jaccard_vs_original"] for x in extra])),
                "std_jaccard_vs_original": float(np.std([x["jaccard_vs_original"] for x in extra])),
                "mean_cohort_r2": float(np.mean([x["r2_vs_original_mean_vector"] for x in extra])),
                "std_cohort_r2": float(np.std([x["r2_vs_original_mean_vector"] for x in extra])),
                "trials": extra,
            },
        }
    # Direct cross-system comparison of the two original score matrices.
    a = original[names[0]]
    b = original[names[1]]
    out["cross_system"] = {
        "raw_top10_jaccard": _jaccard_mean(
            raw_kge_picks(a, v.pool)[:, :10], raw_kge_picks(b, v.pool)[:, :10]
        ),
        "student_mean_vector_r2_a": _cohort_r2(a),
        "student_mean_vector_r2_b": _cohort_r2(b),
        "score_corr_mean": float(np.mean([np.corrcoef(a[u], b[u])[0, 1] for u in range(len(v.uids))])),
    }
    return out


def _probe_dedkcfr_anomaly(v, specs, assets_ab, assets_gi, original, per_system) -> Dict:
    name = "PTKG_DedKCFR_Abelian"
    spec = {s.name: s for s in specs}[name]
    ckpt0 = _load_checkpoint(spec.directory / "seed42.npz")
    scores0 = original[name]
    base = assets_ab.base
    e0 = np.asarray(ckpt0["entity"], dtype=np.float32)
    r0 = np.asarray(ckpt0["relation"], dtype=np.float32)
    rel_rec = int(base.rel_rec)
    old_proxy, new_full, rel_stats, jaccards = [], [], [], []
    t0_payload = None
    for t in range(N_PERM_TRIALS):
        rng = np.random.default_rng(ABILITY_SEED + t)
        perm_ckpt = permute_checkpoint(ckpt0, spec, rng)
        scores, _ = _scores_for_ckpt(assets_ab, assets_gi, spec, perm_ckpt, v)
        old = _old_proxy_aopc(scores, spec, perm_ckpt, assets_ab, assets_gi, v)
        new = _full_aopc_for_ckpt(assets_ab, assets_gi, spec, perm_ckpt, scores, v, ABILITY_SEED)
        old_proxy.append(old["aopc_gain_mean"])
        new_full.append(new["top_gain"])
        jac = _jaccard_mean(
            raw_kge_picks(scores0, v.pool)[:, :10],
            raw_kge_picks(scores, v.pool)[:, :10],
        )
        jaccards.append(jac)
        # Reconstruct the exact permutation used by permute_checkpoint.
        probe_rng = np.random.default_rng(ABILITY_SEED + t)
        rel_perm = probe_rng.permutation(len(r0))
        r_perm = r0[rel_perm]
        rel_stats.append(
            {
                "trial": t,
                "perm_rel_rec_target_row": int(rel_perm[rel_rec]),
                "rel_rec_row_moved": bool(int(rel_perm[rel_rec]) != rel_rec),
                "kcfr_block_mean": float(r_perm[306:407].mean()),
                "kcfr_block_var": float(r_perm[306:407].var()),
                "relation_mean": float(r_perm.mean()),
                "relation_var": float(r_perm.var()),
            }
        )
        if t == 0:
            t0_payload = {
                "old_proxy_aopc": old,
                "new_full_aopc": new,
                "top10_jaccard": jac,
                "raw_acc10": summarize_metric_array(v.metric(raw_kge_picks(scores, v.pool)))["ACC@10"],
                "relation_stats": rel_stats[-1],
                "sample_permutation_head": [int(x) for x in rel_perm[:20]],
            }
    return {
        "system": name,
        "old_proxy_aopc_mean": float(np.mean(old_proxy)),
        "old_proxy_aopc_std": float(np.std(old_proxy)),
        "old_proxy_aopc_max": float(np.max(old_proxy)),
        "new_full_aopc_mean": float(np.mean(new_full)),
        "new_full_aopc_std": float(np.std(new_full)),
        "new_full_aopc_max": float(np.max(new_full)),
        "old_proxy_per_trial": [float(x) for x in old_proxy],
        "new_full_per_trial": [float(x) for x in new_full],
        "top10_jaccard_per_trial": [float(x) for x in jaccards],
        "relation_permutation_stats": rel_stats,
        "t0": t0_payload,
        "reported_anomaly_value": 1.4344,
        "t0_reproduces_reported_anomaly": bool(abs(old_proxy[0] - 1.4344) < 5e-4),
    }


# ---------------------------------------------------------------------------
# Hash manifest / main
# ---------------------------------------------------------------------------


def _manifest_paths(specs: Sequence[SystemSpec]) -> List[Path]:
    paths: List[Path] = [
        AB_OUT / "confirm_3seed_summary.json",
        AB_OUT / "artifact_hashes.json",
        GI_OUT / "confirm_3seed_summary.json",
        GI_OUT / "artifact_hashes.json",
        ROOT / "runs/semantic_fpkc_20261113/stability/valid/results.npz",
        ROOT / "runs/pkc_step_set_20261029/student_split.json",
        ROOT / "runs/cogeer_cms_fpkc_20261102/original_steps.npz",
        ROOT / "runs/cogeer_cms_fpkc_20261102/forgetting_prefix.npz",
        ROOT / "runs/semantic_fpkc_20261113/graphs/control/entities.dict",
        ROOT / "runs/kg_edu_baselines_20261124/inputs/pool_729.json",
        ROOT / "data/processed/kg4ex_algebra/Q.csv",
        ROOT / "runs/po_seen_comparison_20261103/reference.npz",
        ROOT / "runs/embedding_upgrade_20261124/uniform/seed42/valid.npz",
    ]
    for group in ("uniform", "aligned"):
        for seed in SEEDS:
            paths.append(ROOT / f"runs/embedding_upgrade_20261124/{group}/seed{seed}/valid.npz")
    for spec in specs:
        for seed in SEEDS:
            paths.append(spec.directory / f"seed{seed}.npz")
    return paths


def _write_hashes(specs: Sequence[SystemSpec]) -> int:
    hashes: Dict[str, str] = {}
    for path in _manifest_paths(specs):
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        hashes[rel] = _sha256_file(path)
    for path in sorted(OUT_DIR.glob("*")):
        if path.is_file() and path.name != HASH_PATH.name:
            rel = str(path.relative_to(ROOT)).replace("\\", "/")
            hashes[rel] = _sha256_file(path)
    HASH_PATH.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return len(hashes)


def main() -> None:
    started = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    v = Validation()
    assets_ab = load_ab_assets()
    assets_gi = load_innovation_assets()
    specs = build_system_specs()
    refs = load_reference_scores()

    print("module A: endpoint baselines ...", flush=True)
    out_a = module_a(v, specs, refs)
    print(f"  g_plus_sameq = {out_a['g_plus_sameq_picks']}", flush=True)

    print("module B: reconstruction + dual AOPC ...", flush=True)
    base = assets_ab.base
    w_pool = base.w_content[v.pool]
    q_pool = base.q[v.pool] > 0
    dead = q_pool & (w_pool <= 0)
    pool_audit = {
        "candidates": int(len(v.pool)),
        "dead_edges_q_pos_w_zero": int(dead.sum()),
        "items_with_dead_edges": int(dead.any(axis=1).sum()),
        "active_kcs_per_item_min": int((w_pool > 0).sum(axis=1).min()),
        "active_kcs_per_item_max": int((w_pool > 0).sum(axis=1).max()),
        "inactive_kcs_per_item_max": int((w_pool <= 0).sum(axis=1).max()),
        "weight_row_sum_min": float(w_pool.sum(axis=1).min()),
        "weight_row_sum_max": float(w_pool.sum(axis=1).max()),
    }
    recon = _reconstruction_pass(v, specs, assets_ab, assets_gi)
    print(f"  max reconstruction error = {recon['max_score_reconstruction_err']:.3e}", flush=True)
    assert recon["max_score_reconstruction_err"] < 1e-4, "full-branch reconstruction drifted"

    dual = {}
    for spec in specs:
        dual[spec.name] = _dual_aopc_for_system(v, spec, assets_ab, assets_gi, SEEDS)
        entry = dual[spec.name]
        entry.pop("student_vectors", None)
        print(
            f"  AOPC {spec.name:46s} top={entry['top_gain']:+.4f} "
            f"bot={entry['bot_lift_gain']:+.4f} ratio={entry['bot_to_top_ratio']:.3f}",
            flush=True,
        )
    counterfactual = _controlled_counterfactual(v, assets_ab)

    print("module C: 20-trial permutation audit ...", flush=True)
    out_c = module_c(v, specs, assets_ab, assets_gi)
    for name, payload in out_c["systems"].items():
        stats = payload["trials"]
        print(
            f"  PERM {name:46s} rawACC10 mean={stats['raw_acc10']['mean']:.4f} "
            f"fullTop mean={stats['full_aopc_top_gain']['mean']:+.4f}",
            flush=True,
        )

    summary = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seeds": list(SEEDS),
            "permutation_trials": N_PERM_TRIALS,
            "bootstrap_draws": int(v.draws.shape[0]),
            "bootstrap_seed": 20261124,
            "ability_seed": ABILITY_SEED,
            "test_split_touched": False,
            "heldout_touched": False,
            "retraining": False,
            "runtime_seconds": None,
        },
        "asset_stats": {
            "train_students": len(assets_ab.train_uids),
            "valid_students": len(assets_ab.valid_uids),
            "items": int(base.q.shape[0]),
            "kcs": int(base.q.shape[1]),
            "entity_rows_ab": int(len(base.entity_rows)),
            "relation_rows_ab": int(len(ckpt0_rows(specs, "Confirm_00_CoreBal035_Baseline"))),
            "entity_rows_ptkg": int(len(ckpt0_rows(specs, "Core_Bal035", "entity"))),
            "relation_rows_ptkg": int(len(ckpt0_rows(specs, "Core_Bal035", "relation"))),
        },
        "module_a_endpoints": out_a,
        "module_b": {
            "pool_audit": pool_audit,
            "max_score_reconstruction_err": recon["max_score_reconstruction_err"],
            "reconstruction_err_per_system": recon["per_system"],
            "dual_aopc_3seed": dual,
            "controlled_counterfactual_confirm00_seed42": counterfactual,
        },
        "module_c_permutation": out_c,
    }
    summary["meta"]["runtime_seconds"] = round(time.monotonic() - started, 3)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    n_hashed = _write_hashes(specs)
    print(f"summary -> {SUMMARY_PATH}", flush=True)
    print(f"hashes  -> {HASH_PATH} ({n_hashed} files)", flush=True)
    print(f"runtime = {summary['meta']['runtime_seconds']} s", flush=True)


def ckpt0_rows(specs: Sequence[SystemSpec], name: str, key: str = "relation") -> np.ndarray:
    for spec in specs:
        if spec.name == name:
            return np.load(spec.directory / "seed42.npz", allow_pickle=False)[key]
    raise KeyError(name)


if __name__ == "__main__":
    main()
