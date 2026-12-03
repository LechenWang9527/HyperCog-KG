"""Plan C: HyperCog-KG, a strict Q_i-internal conjunctive cognitive aggregator.

Core_Bal035 / CogBox / CogFunc all score a candidate item by a *weighted mean*
over the student's per-KC query branches.  That compensates: a weak KC can be
outvoted by a strong one, so an item that needs one badly mastered KC can still
rank high.  HyperCog keeps the frozen Core_Bal035 backbone and replaces only the
final aggregation with a conjunctive one, still strictly inside ``Q_i``:

    score(u, i) = (1 - lambda) * mean_{k in Q_i} s_ki
                + lambda * softmin_{k in Q_i} s_ki

``softmin`` is the numerically exact masked LogSumExp ``-tau * log sum_k
w_k exp(-s_k / tau)``; for ``|Q_i| = 1`` it is identically ``s_k0``, and for
``lambda = 0`` the arm collapses to Core_Bal035 bit-for-bit.  ``lambda`` is either
fixed (``softmin``) or learned through a bounded sigmoid logit
(``softmin_learnable``), so the conjunction strength itself is auditable.

KCs outside ``Q_i`` are masked before any exponential, so even ``+-1e6`` or
``nan``/``inf`` values there cannot leak into the score: the OUT_Q branch is
structurally zero, exactly like the frozen Q-grounded audit.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from tools.embedding_upgrade.data import model_arrays
from tools.kg_core_upgrade.model import (
    ArmConfig,
    _build_prereq_parent_matrix,
    _build_truth_and_weights,
    _sample_negatives_fast,
    evaluate_valid_scores_gpu,
    train_arm_gpu,
)

from .common import ABAssets, in_q_attribution_metrics, mean_attribution

AGG_MODES = ("linear", "softmin", "softmin_learnable")
N_STATE_BINS = 303


@dataclass
class HyperCogConfig:
    """HyperCog-KG arm configuration (Core_Bal035 budget by default)."""

    name: str
    agg_mode: str = "linear"               # "linear" | "softmin" | "softmin_learnable"
    conj_lambda: float = 0.30
    conj_tau: float = 1.5
    lam_lr: float = 0.02
    lam_min: float = -0.4
    lam_max: float = 0.8
    w_ml: float = 1.0
    w_pk: float = 0.35
    w_fr: float = 0.35
    prereq_hop_weight: float = 0.20
    # Exact Core_Bal035 budget.
    steps: int = 384
    lr: float = 1e-4
    align_weight: float = 0.10
    align_temp: float = 3.0
    align_num_negs: int = 8
    struct_batch: int = 64
    struct_weight: float = 0.50
    rec_batch: int = 16
    state_batch: int = 48
    n_neg: int = 16
    device: str = "cuda"

    def __post_init__(self) -> None:
        if self.agg_mode not in AGG_MODES:
            raise ValueError(f"Unknown agg_mode: {self.agg_mode}")
        if self.conj_tau <= 0.0:
            raise ValueError("conj_tau must be > 0")
        if self.lam_min >= self.lam_max:
            raise ValueError("lam_min must be < lam_max")
        if self.agg_mode == "softmin_learnable":
            if not (self.lam_min <= self.conj_lambda <= self.lam_max):
                raise ValueError("conj_lambda must lie inside [lam_min, lam_max]")


def core_arm_config(cfg: HyperCogConfig) -> ArmConfig:
    """The exact Core_Bal035 arm every hypercognitive variant is controlled against."""
    return ArmConfig(
        name=cfg.name,
        rec_teacher="old",
        use_covers_edges=True,
        use_prereq_edges=True,
        query_mode="q_content",
        forgetting_mode="per_kc_frkc",
        w_ml=cfg.w_ml,
        w_pk=cfg.w_pk,
        w_fr=cfg.w_fr,
        use_prereq_hop=True,
        prereq_hop_weight=cfg.prereq_hop_weight,
        steps=cfg.steps,
        lr=cfg.lr,
        align_weight=cfg.align_weight,
        align_temp=cfg.align_temp,
        align_num_negs=cfg.align_num_negs,
        struct_batch=cfg.struct_batch,
        struct_weight=cfg.struct_weight,
        rec_batch=cfg.rec_batch,
        state_batch=cfg.state_batch,
        n_neg=cfg.n_neg,
        device=cfg.device,
    )


# ---------------------------------------------------------------------------
# Conjunctive aggregation
# ---------------------------------------------------------------------------


def conjunctive_q_aggregate(
    per_kc_scores: torch.Tensor,
    w_b: torch.Tensor,
    conj_lambda: Union[torch.Tensor, float],
    conj_tau: float,
) -> torch.Tensor:
    """Strict ``Q_i``-internal conjunction of per-KC scores.

    ``per_kc_scores`` / ``w_b`` are ``(N, 112)``.  KCs with zero weight are
    masked *before* ``exp``, so extreme or non-finite values outside ``Q_i``
    cannot influence the output at all.
    """
    pos_mask = w_b > 0
    has_pos = pos_mask.any(dim=-1, keepdim=True)
    w_safe = torch.where(pos_mask, w_b, torch.zeros_like(w_b))
    safe_scores = torch.where(pos_mask, per_kc_scores, torch.zeros_like(per_kc_scores))
    w_norm = w_safe / w_safe.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    mean_score = (w_norm * safe_scores).sum(dim=-1)

    scaled = torch.where(pos_mask, -safe_scores / conj_tau, torch.full_like(safe_scores, float("-inf")))
    max_s = scaled.max(dim=-1, keepdim=True).values
    # Empty Q rows have no positive weight: keep max_s finite so that the
    # masked softmin collapses to exactly 0.0 instead of -inf - (-inf).
    max_s = torch.where(has_pos, max_s, torch.zeros_like(max_s))
    exp_terms = torch.where(
        pos_mask,
        w_norm * torch.exp(torch.where(pos_mask, scaled - max_s, torch.full_like(scaled, float("-inf")))),
        torch.zeros_like(w_b),
    )
    softmin = -conj_tau * (max_s.squeeze(-1) + torch.log(exp_terms.sum(dim=-1).clamp(min=1e-30)))
    softmin = torch.where(has_pos.squeeze(-1), softmin, torch.zeros_like(softmin))
    out = (1.0 - conj_lambda) * mean_score + conj_lambda * softmin
    return torch.where(has_pos.squeeze(-1), out, torch.zeros_like(out))


def current_lambda(lam_logit: Optional[torch.Tensor], cfg: HyperCogConfig) -> Union[torch.Tensor, float]:
    """Bounded conjunction strength (learnable sigmoid logit or fixed float)."""
    if cfg.agg_mode == "softmin_learnable" and lam_logit is not None:
        return cfg.lam_min + (cfg.lam_max - cfg.lam_min) * torch.sigmoid(lam_logit)
    return float(cfg.conj_lambda)


# ---------------------------------------------------------------------------
# Shared scoring
# ---------------------------------------------------------------------------


def _parent_mean(x: torch.Tensor, p_mat: torch.Tensor, p_mask: torch.Tensor) -> torch.Tensor:
    """Weighted mean over DAG parents of every KC slot: ``(N, 112, D) -> (N, 112, D)``."""
    out = None
    for j in range(p_mat.shape[1]):
        term = x[:, p_mat[:, j], :] * p_mask[:, j][None, :, None]
        out = term if out is None else out + term
    return out


def _score_pairs(
    item_vec: torch.Tensor,
    w_b: torch.Tensor,
    ml_vec: torch.Tensor,
    pk_vec: torch.Tensor,
    fr_vec: torch.Tensor,
    hop_vec: Optional[torch.Tensor],
    has_parents: Optional[torch.Tensor],
    cfg: HyperCogConfig,
    lam_val: Union[torch.Tensor, float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Q-grounded score for ``N`` (user, item) pairs.

    ``item_vec`` is ``(N, D)``, ``w_b`` is ``(N, 112)`` and the branch vectors are
    ``(112, D)`` or ``(N, 112, D)``.  The returned ``sm`` matrix is the raw per-KC
    ``ml`` score used by the IN_Q / OUT_Q audit.
    """
    def _sm(vec: torch.Tensor) -> torch.Tensor:
        return 12.0 - (vec - item_vec[:, None, :]).abs().sum(dim=-1)

    sm = _sm(ml_vec)
    sp = _sm(pk_vec)
    sf = _sm(fr_vec)
    per_kc = cfg.w_ml * sm + cfg.w_pk * sp + cfg.w_fr * sf
    if cfg.agg_mode == "linear":
        tot = (w_b * per_kc).sum(dim=1)
    else:
        tot = conjunctive_q_aggregate(per_kc, w_b, lam_val, cfg.conj_tau)
    if hop_vec is not None and cfg.prereq_hop_weight > 0 and has_parents is not None:
        s_hop = _sm(hop_vec)
        w_pr = w_b * has_parents[None, :].to(w_b.dtype)
        denom = w_pr.sum(dim=1).clamp(min=1e-8)
        has_any = (w_pr.sum(dim=1) > 0).to(w_b.dtype)
        tot = tot + cfg.prereq_hop_weight * ((w_pr * s_hop).sum(dim=1) / denom) * has_any
    return tot, sm


def score_items_hypercog_torch(
    e: torch.Tensor,
    r: torch.Tensor,
    kc_local_t: torch.Tensor,
    ex_local_t: torch.Tensor,
    item_w_t: torch.Tensor,
    ml_ids_t: torch.Tensor,
    pk_ids_t: torch.Tensor,
    frkc_ids_t: torch.Tensor,
    rel_rec: int,
    rel_prereq: int,
    cfg: HyperCogConfig,
    p_mat_t: torch.Tensor,
    p_mask_t: torch.Tensor,
    lam_logit: Optional[torch.Tensor] = None,
    block: int = 64,
) -> torch.Tensor:
    """Exact differentiable Q-grounded scores ``(U, C)`` shared by all callers."""
    U = ml_ids_t.shape[0]
    C = ex_local_t.shape[0]
    has_parents = p_mask_t.sum(dim=1) > 0
    use_hop = cfg.prereq_hop_weight > 0 and bool(has_parents.any())
    rec_vec = r[rel_rec]
    kc_e = e[kc_local_t]
    lam_val = current_lambda(lam_logit, cfg)
    scores = torch.empty((U, C), dtype=e.dtype, device=e.device)

    for u in range(U):
        ml_vec = kc_e + r[ml_ids_t[u]] + rec_vec
        pk_vec = kc_e + r[pk_ids_t[u]] + rec_vec
        fr_vec = kc_e + r[frkc_ids_t[u]] + rec_vec
        hop_vec = None
        if use_hop:
            hop_vec = _parent_mean(ml_vec[None], p_mat_t, p_mask_t)[0] + r[rel_prereq]
        for start in range(0, C, block):
            sl = slice(start, min(start + block, C))
            tot, _ = _score_pairs(
                e[ex_local_t[sl]], item_w_t[sl], ml_vec, pk_vec, fr_vec, hop_vec, has_parents, cfg, lam_val
            )
            scores[u, sl] = tot
    return scores


def per_kc_ml_scores(
    e: torch.Tensor,
    r: torch.Tensor,
    kc_local_t: torch.Tensor,
    ml_ids: torch.Tensor,
    ex_local_t: torch.Tensor,
    rel_rec: int,
) -> torch.Tensor:
    """Per-KC mastery score matrix ``(112, C)`` for one student (point geometry)."""
    ml_vec = e[kc_local_t] + r[ml_ids] + r[rel_rec]
    return 12.0 - (ml_vec[:, None, :] - e[ex_local_t][None, :, :]).abs().sum(dim=-1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _point_transe_loss(
    e: torch.Tensor,
    r: torch.Tensor,
    h: torch.Tensor,
    rel: torch.Tensor,
    t: torch.Tensor,
    neg: torch.Tensor,
    weight: torch.Tensor,
    mode: str,
    has_negative: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact frozen Core_Bal035 self-adversarial TransE loss."""
    pos = e[h] + r[rel] - e[t]
    pd = 12.0 - pos.abs().sum(dim=1)
    if mode == "tail":
        x = e[h][:, None, :] + r[rel][:, None, :] - e[neg]
    else:
        x = e[neg] + r[rel][:, None, :] - e[t][:, None, :]
    sd = 12.0 - x.abs().sum(dim=2)
    prob = torch.softmax(sd.detach(), dim=1)
    w = weight / (2.0 * weight.sum())
    neg_w = w if has_negative is None else w * has_negative
    pos_loss = (w * F.softplus(-pd)).sum()
    neg_loss = (neg_w * (prob * F.softplus(sd)).sum(dim=1)).sum()
    return pos_loss + neg_loss


def _init_lam_logit(cfg: HyperCogConfig, device: torch.device) -> torch.Tensor:
    span = cfg.lam_max - cfg.lam_min
    p = (cfg.conj_lambda - cfg.lam_min) / span
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return torch.tensor(math.log(p / (1.0 - p)), dtype=torch.float32, device=device, requires_grad=True)


def _train_hypercog_gpu(assets: ABAssets, seed: int, cfg: HyperCogConfig) -> Tuple[dict, dict]:
    started = time.monotonic()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    base = assets.base

    e_init, r_base = model_arrays(seed, base.entity_rows)
    dim = int(e_init.shape[1])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126]))
    scale = 1.0 / np.sqrt(dim)
    r_covers = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_prereq = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_init = np.vstack([r_base.astype(np.float32), r_covers, r_prereq])

    e = torch.tensor(e_init, dtype=torch.float32, device=device, requires_grad=True)
    r = torch.tensor(r_init, dtype=torch.float32, device=device, requires_grad=True)
    learn_lambda = cfg.agg_mode == "softmin_learnable"
    lam_logit = _init_lam_logit(cfg, device) if learn_lambda else None
    groups = [{"params": [e, r], "lr": cfg.lr}]
    if lam_logit is not None:
        groups.append({"params": [lam_logit], "lr": cfg.lam_lr})
    opt = torch.optim.Adam(groups)

    rec_triples = base.old_rec_triples
    main_triples = np.vstack([rec_triples, base.state_triples])
    th, tt, main_w = _build_truth_and_weights(main_triples)
    rec_rows = np.arange(len(rec_triples))
    state_rows = np.arange(len(rec_triples), len(main_triples))

    struct_triples = np.vstack([base.covers_triples, base.prereq_triples])
    sth, stt, struct_w = _build_truth_and_weights(struct_triples)
    struct_w[: len(base.covers_triples)] *= (1.0 + base.covers_weights * 2.0)

    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_local_t = torch.tensor(base.ex_local, dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content, dtype=torch.float32, device=device)
    ml_train_t = torch.tensor(base.ml_train, dtype=torch.long, device=device)
    pk_train_t = torch.tensor(base.pk_train, dtype=torch.long, device=device)
    frkc_train_t = torch.tensor(base.frkc_train, dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    p_mat_t = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32, device=device)
    has_parents_t = p_mask_t.sum(dim=1) > 0

    train_row_to_idx = {int(loc): idx for idx, loc in enumerate(base.train_local_rows)}
    rec_truth_by_uidx: Dict[int, set] = {}
    for u_loc, _, ex_loc in rec_triples:
        rec_truth_by_uidx.setdefault(train_row_to_idx[int(u_loc)], set()).add(
            int(base.ex_pos_from_local[ex_loc])
        )
    cand_pool_items = np.arange(len(base.ex_local))

    batch_rng, neg_rng, q_rng, struct_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, 20261124]).spawn(4)
    ]

    base_losses, align_losses, struct_losses = [], [], []
    for step in range(1, cfg.steps + 1):
        opt.zero_grad(set_to_none=True)
        lam_val = current_lambda(lam_logit, cfg)
        row = np.r_[
            batch_rng.choice(rec_rows, cfg.rec_batch, replace=False),
            batch_rng.choice(state_rows, cfg.state_batch, replace=False),
        ]
        h, rel, t = main_triples[row].T
        mode = "head" if step % 2 else "tail"
        neg, ok = _sample_negatives_fast(
            h, rel, t, mode, neg_rng, base.typed_pools, base.type_code, th, tt, cfg.n_neg
        )
        loss_base = _point_transe_loss(
            e, r,
            torch.tensor(h, dtype=torch.long, device=device),
            torch.tensor(rel, dtype=torch.long, device=device),
            torch.tensor(t, dtype=torch.long, device=device),
            torch.tensor(neg, dtype=torch.long, device=device),
            torch.tensor(main_w[row], dtype=torch.float32, device=device),
            mode,
            torch.tensor(ok, dtype=torch.bool, device=device),
        )
        total_loss = loss_base
        base_losses.append(float(loss_base.detach().cpu()))

        n_struct = min(cfg.struct_batch, len(struct_triples))
        s_idx = struct_rng.choice(len(struct_triples), n_struct, replace=False)
        sh, sr, st = struct_triples[s_idx].T
        s_mode = "tail" if step % 2 else "head"
        s_neg, s_ok = _sample_negatives_fast(
            sh, sr, st, s_mode, neg_rng, base.typed_pools, base.type_code, sth, stt, cfg.n_neg
        )
        loss_struct = _point_transe_loss(
            e, r,
            torch.tensor(sh, dtype=torch.long, device=device),
            torch.tensor(sr, dtype=torch.long, device=device),
            torch.tensor(st, dtype=torch.long, device=device),
            torch.tensor(s_neg, dtype=torch.long, device=device),
            torch.tensor(struct_w[s_idx], dtype=torch.float32, device=device),
            s_mode,
            torch.tensor(s_ok, dtype=torch.bool, device=device),
        )
        total_loss = total_loss + cfg.struct_weight * loss_struct
        struct_losses.append(float(loss_struct.detach().cpu()))

        if cfg.align_weight > 0:
            u_locs = h[: cfg.rec_batch]
            pos_ex_locs = t[: cfg.rec_batch]
            pos_items = base.ex_pos_from_local[pos_ex_locs]
            u_idxs = np.array([train_row_to_idx[int(ul)] for ul in u_locs], dtype=np.int64)

            neg_items = np.empty((cfg.rec_batch, cfg.align_num_negs), dtype=np.int64)
            for b_i, u_idx in enumerate(u_idxs):
                known = rec_truth_by_uidx[int(u_idx)]
                picked = 0
                while picked < cfg.align_num_negs:
                    cand = int(cand_pool_items[q_rng.integers(len(cand_pool_items))])
                    if cand not in known:
                        neg_items[b_i, picked] = cand
                        picked += 1

            u_idx_t = torch.tensor(u_idxs, dtype=torch.long, device=device)
            pos_item_t = torch.tensor(pos_items, dtype=torch.long, device=device)
            neg_item_t = torch.tensor(neg_items, dtype=torch.long, device=device)
            kc_e = e[kc_local_t]
            rec_vec = r[base.rel_rec]

            def batch_query_score(item_ids_t: torch.Tensor) -> torch.Tensor:
                flat = item_ids_t.reshape(-1)
                if item_ids_t.ndim == 2:
                    u_rep = u_idx_t[:, None].expand(-1, item_ids_t.shape[1]).reshape(-1)
                else:
                    u_rep = u_idx_t
                outs = []
                for start in range(0, flat.shape[0], 32):
                    sl = slice(start, min(start + 32, flat.shape[0]))
                    uu = u_rep[sl]
                    ml_vec = kc_e[None, :, :] + r[ml_train_t[uu]] + rec_vec
                    pk_vec = kc_e[None, :, :] + r[pk_train_t[uu]] + rec_vec
                    fr_vec = kc_e[None, :, :] + r[frkc_train_t[uu]] + rec_vec
                    hop_vec = None
                    if cfg.prereq_hop_weight > 0 and bool(has_parents_t.any()):
                        hop_vec = _parent_mean(ml_vec, p_mat_t, p_mask_t) + r[base.rel_prereq]
                    tot, _ = _score_pairs(
                        e[ex_local_t[flat[sl]]], item_w_t[flat[sl]],
                        ml_vec, pk_vec, fr_vec, hop_vec, has_parents_t, cfg, lam_val,
                    )
                    outs.append(tot)
                return torch.cat(outs).reshape(item_ids_t.shape)

            s_pos = batch_query_score(pos_item_t)
            s_neg = batch_query_score(neg_item_t)
            loss_align = F.softplus((s_neg - s_pos[:, None]) / cfg.align_temp).mean()
            total_loss = total_loss + cfg.align_weight * loss_align
            align_losses.append(float(loss_align.detach().cpu()))

        total_loss.backward()
        opt.step()

    e_np = e.detach().cpu().numpy()
    r_np = r.detach().cpu().numpy()
    if not (np.isfinite(e_np).all() and np.isfinite(r_np).all()):
        raise RuntimeError(f"Non-finite weights in arm {cfg.name}")
    if lam_logit is not None and not bool(torch.isfinite(lam_logit).all()):
        raise RuntimeError(f"Non-finite conjunction logit in arm {cfg.name}")

    learned_lambda = float(current_lambda(lam_logit, cfg).detach().cpu()) if learn_lambda else float(cfg.conj_lambda)
    ckpt: Dict[str, np.ndarray] = {"entity": e_np, "relation": r_np}
    if lam_logit is not None:
        ckpt["lam_logit"] = np.asarray(float(lam_logit.detach().cpu()), dtype=np.float32)
    meta = {
        "name": cfg.name,
        "seed": seed,
        "agg_mode": cfg.agg_mode,
        "conj_tau": float(cfg.conj_tau),
        "learned_conj_lambda": learned_lambda,
        "n_state_params": N_STATE_BINS * dim,
        "n_extra_params": 1 if learn_lambda else 0,
        "train_seconds": round(time.monotonic() - started, 3),
        "mean_base_loss": float(np.mean(base_losses)),
        "mean_align_loss": float(np.mean(align_losses)) if align_losses else None,
        "mean_struct_loss": float(np.mean(struct_losses)) if struct_losses else None,
        "device": str(device),
    }
    return ckpt, meta


def train_hypercog_gpu(assets: ABAssets, seed: int, cfg: HyperCogConfig) -> Tuple[dict, dict]:
    """Train one HyperCog arm; returns ``(checkpoint, meta)``."""
    if cfg.agg_mode == "linear":
        e_np, r_np, meta = train_arm_gpu(assets.base, seed, core_arm_config(cfg))
        ckpt = {"entity": e_np, "relation": r_np}
        meta.update({
            "agg_mode": "linear",
            "conj_tau": float(cfg.conj_tau),
            "learned_conj_lambda": float(cfg.conj_lambda),
            "n_state_params": N_STATE_BINS * int(e_np.shape[1]),
            "n_extra_params": 0,
        })
        return ckpt, meta
    return _train_hypercog_gpu(assets, seed, cfg)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_hypercog_valid_gpu(
    assets: ABAssets, ckpt: dict, pool: np.ndarray, cfg: HyperCogConfig
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Score the 92 validation students on ``pool`` and audit IN_Q / OUT_Q."""
    if cfg.agg_mode == "linear":
        return evaluate_valid_scores_gpu(
            assets.base, ckpt["entity"], ckpt["relation"], pool, core_arm_config(cfg)
        )

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    base = assets.base
    e = torch.tensor(ckpt["entity"], dtype=torch.float32, device=device)
    r = torch.tensor(ckpt["relation"], dtype=torch.float32, device=device)
    lam_logit = None
    if cfg.agg_mode == "softmin_learnable":
        lam_logit = torch.tensor(float(np.asarray(ckpt["lam_logit"]).reshape(-1)[0]), dtype=torch.float32, device=device)

    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_local_t = torch.tensor(base.ex_local[pool], dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content[pool], dtype=torch.float32, device=device)
    ml_t = torch.tensor(base.ml_valid, dtype=torch.long, device=device)
    pk_t = torch.tensor(base.pk_valid, dtype=torch.long, device=device)
    frkc_t = torch.tensor(base.frkc_valid, dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    p_mat_t = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32, device=device)

    scores_t = score_items_hypercog_torch(
        e, r, kc_local_t, ex_local_t, item_w_t, ml_t, pk_t, frkc_t,
        base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t, lam_logit=lam_logit,
    )
    scores = scores_t.cpu().numpy().astype(np.float64)

    rows = []
    for u in range(len(base.valid_uids)):
        sm = per_kc_ml_scores(e, r, kc_local_t, ml_t[u], ex_local_t, base.rel_rec)
        rows.append(in_q_attribution_metrics(e[ex_local_t], sm, scores_t[u], item_w_t))
    return scores, mean_attribution(rows)
