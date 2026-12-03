"""Plan A: CogBox-KG, a differentiable cognitive box built on Core_Bal035.

Core_Bal035 scores a candidate item with the symmetric point distance
``|e_kc + r_ml + r_rec - e_ex|``.  CogBox keeps the same optimization budget and
replaces that point distance with a query box:

* ``sym_q2b``: Query2Box style symmetric box ``[c - delta, c + delta]``.  Outside
  the box the L1 gap is charged at full slope, inside it is damped by
  ``alpha_in`` -- a smooth "close enough" band around the student state.
* ``asym_zpd_box``: asymmetric box with independent left/right half widths.
  A candidate must be *contained* in the query box (too easy and too hard both
  spill), and the prerequisite DAG gets a directional inclusion loss
  ``Box(child) subset Box(parent) + r_prereq`` so the partial order lives in the
  geometry instead of a hand written hop rule.

``box_mode == "none"`` delegates to the frozen Core_Bal035 trainer and scorer so
the parity arm is bit-identical rather than merely close.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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

BOX_MODES = ("none", "sym_q2b", "asym_query_box", "asym_zpd_box")


@dataclass
class CogBoxConfig:
    """CogBox-KG arm configuration (Core_Bal035 budget by default)."""

    name: str
    box_mode: str = "none"                 # "none" | "sym_q2b" | "asym_query_box" | "asym_zpd_box"
    delta_init: float = 0.004
    alpha_in: float = 0.25
    outside_weight: float = 1.0
    vol_reg_weight: float = 0.005
    prereq_contain_weight: float = 0.25
    box_lr: float = 0.003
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
        if self.box_mode not in BOX_MODES:
            raise ValueError(f"Unknown box_mode: {self.box_mode}")
        if self.outside_weight < 0.0:
            raise ValueError("outside_weight must be >= 0")
        if self.alpha_in < 0.0:
            raise ValueError("alpha_in must be >= 0")


def core_arm_config(cfg: CogBoxConfig) -> ArmConfig:
    """The exact Core_Bal035 arm every box variant is controlled against."""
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
# Box algebra
# ---------------------------------------------------------------------------


def softplus_radius(rho: torch.Tensor, delta_init: float) -> torch.Tensor:
    """Origin exact radius map ``delta = delta_init * softplus(rho) / ln 2``.

    ``rho = 0`` gives exactly ``delta_init`` and a non-vanishing gradient
    ``0.5 * delta_init / ln 2 ~= 0.7213 * delta_init``.
    """
    return delta_init * F.softplus(rho) / math.log(2.0)


def box_distance(
    c1: torch.Tensor,
    dl1: torch.Tensor,
    dr1: torch.Tensor,
    c2: torch.Tensor,
    dl2: torch.Tensor,
    dr2: torch.Tensor,
    box_mode: str,
    alpha_in: float,
    outside_weight: float = 1.0,
) -> torch.Tensor:
    """Differentiable box distance summed over the last axis.

    The first box is the candidate / contained box, the second is the query box.
    """
    if box_mode == "sym_q2b":
        dist_from_c = (c1 - c2).abs()
        d_out = F.relu(dist_from_c - dr2).sum(dim=-1)
        d_in = torch.minimum(dist_from_c, dr2).sum(dim=-1)
        return d_out + alpha_in * d_in
    if box_mode == "asym_zpd_box":
        u1 = c1 + dr1
        l1 = c1 - dl1
        u2 = c2 + dr2
        l2 = c2 - dl2
        d_out = (F.relu(u1 - u2) + F.relu(l2 - l1)).sum(dim=-1)
        d_cen = (c1 - c2).abs().sum(dim=-1)
        return d_out + alpha_in * d_cen
    if box_mode == "asym_query_box":
        diff = c1 - c2
        dist = diff.abs()
        delta_side = torch.where(c1 >= c2, dr2, dl2)
        d_out = F.relu(dist - delta_side).sum(dim=-1)
        d_in = torch.minimum(dist, delta_side).sum(dim=-1)
        return outside_weight * d_out + alpha_in * d_in
    if box_mode == "none":
        # Degenerate point geometry: both radii vanish, sym and asym coincide.
        return (c1 - c2).abs().sum(dim=-1)
    raise ValueError(f"Unknown box_mode: {box_mode}")


def init_box_params(
    n_ent: int, n_rel: int, dim: int, cfg: CogBoxConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    """Zero radius parameters (``rho = 0`` implies ``delta = delta_init``)."""
    if cfg.box_mode == "none":
        return {}
    if cfg.box_mode == "sym_q2b":
        shape = {"rho_ent": (n_ent, dim), "rho_rel_delta": (n_rel, dim)}
    elif cfg.box_mode in ("asym_query_box", "asym_zpd_box"):
        shape = {
            "rho_ent_l": (n_ent, dim),
            "rho_ent_r": (n_ent, dim),
            "rho_rel_l": (n_rel, dim),
            "rho_rel_r": (n_rel, dim),
        }
    else:
        raise ValueError(f"Unknown box_mode: {cfg.box_mode}")
    return {
        k: torch.zeros(v, dtype=torch.float32, device=device, requires_grad=True)
        for k, v in shape.items()
    }


def _box_dim(params: Dict[str, torch.Tensor]) -> int:
    return int(next(iter(params.values())).shape[-1])


def entity_rho(
    params: Dict[str, torch.Tensor], ids: torch.Tensor, cfg: CogBoxConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pre-softplus radius accumulators of the entity box (zeros when symmetric)."""
    if cfg.box_mode == "asym_zpd_box":
        return params["rho_ent_l"][ids], params["rho_ent_r"][ids]
    zeros = torch.zeros(tuple(ids.shape) + (_box_dim(params),), dtype=torch.float32, device=ids.device)
    return zeros, zeros


def entity_box(
    e: torch.Tensor, params: Dict[str, torch.Tensor], ids: torch.Tensor, cfg: CogBoxConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Left / right half widths of the entity box."""
    if cfg.box_mode == "none":
        zeros = torch.zeros_like(e[ids])
        return zeros, zeros
    if cfg.box_mode == "asym_query_box":
        # Candidate items stay points: only the query box carries asymmetry.
        zeros = torch.zeros_like(e[ids])
        return zeros, zeros
    rl, rr = entity_rho(params, ids, cfg)
    if cfg.box_mode == "asym_zpd_box":
        return softplus_radius(rl, cfg.delta_init), softplus_radius(rr, cfg.delta_init)
    return rl, rr


def query_rho(
    params: Dict[str, torch.Tensor],
    kc_ids: torch.Tensor,
    rel_ids: torch.Tensor,
    extra_rels: Tuple[int, ...],
    cfg: CogBoxConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pre-softplus radius of ``Box(kc) + r_state (+ extra relations)``."""
    if cfg.box_mode == "sym_q2b":
        rho = params["rho_ent"][kc_ids] + params["rho_rel_delta"][rel_ids]
        for rel in extra_rels:
            rho = rho + params["rho_rel_delta"][rel]
        return rho, rho
    rl = params["rho_ent_l"][kc_ids] + params["rho_rel_l"][rel_ids]
    rr = params["rho_ent_r"][kc_ids] + params["rho_rel_r"][rel_ids]
    for rel in extra_rels:
        rl = rl + params["rho_rel_l"][rel]
        rr = rr + params["rho_rel_r"][rel]
    return rl, rr


def _to_boxes(
    center: torch.Tensor, rl: torch.Tensor, rr: torch.Tensor, cfg: CogBoxConfig
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if cfg.box_mode == "sym_q2b":
        rad = softplus_radius(rl, cfg.delta_init)
        return center, rad, rad
    return center, softplus_radius(rl, cfg.delta_init), softplus_radius(rr, cfg.delta_init)


def state_query_boxes(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    kc_ids: torch.Tensor,
    rel_ids: torch.Tensor,
    extra_rels: Tuple[int, ...],
    cfg: CogBoxConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(U, 112, D)`` query boxes ``Box(kc) + r_state + sum extra``."""
    center = e[kc_ids][None, :, :] + r[rel_ids]
    for rel in extra_rels:
        center = center + r[rel]
    if cfg.box_mode == "none":
        zeros = torch.zeros_like(center)
        return center, zeros, zeros
    rl, rr = query_rho(params, kc_ids, rel_ids, extra_rels, cfg)
    return _to_boxes(center, rl, rr, cfg)


def triple_query_box(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    h: torch.Tensor,
    rel: torch.Tensor,
    cfg: CogBoxConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(N, D)`` query box for a batch of (head, relation) triples."""
    center = e[h] + r[rel]
    if cfg.box_mode == "none":
        zeros = torch.zeros_like(center)
        return center, zeros, zeros
    rl, rr = query_rho(params, h, rel, (), cfg)
    return _to_boxes(center, rl, rr, cfg)


def _parent_mean(x: torch.Tensor, p_mat: torch.Tensor, p_mask: torch.Tensor) -> torch.Tensor:
    """Weighted mean over DAG parents of every KC slot: ``(N, 112, D) -> (N, 112, D)``."""
    out = None
    for j in range(p_mat.shape[1]):
        term = x[:, p_mat[:, j], :] * p_mask[:, j][None, :, None]
        out = term if out is None else out + term
    return out


def hop_query_boxes(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    kc_ids: torch.Tensor,
    rel_ids: torch.Tensor,
    extra_rels: Tuple[int, ...],
    rel_prereq: int,
    p_mat: torch.Tensor,
    p_mask: torch.Tensor,
    cfg: CogBoxConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parent-averaged prerequisite hop box ``mean_p Box(kc_p) + r_prereq``."""
    center = e[kc_ids][None, :, :] + r[rel_ids]
    for rel in extra_rels:
        center = center + r[rel]
    c_h = _parent_mean(center, p_mat, p_mask) + r[rel_prereq]
    if cfg.box_mode == "none":
        zeros = torch.zeros_like(c_h)
        return c_h, zeros, zeros
    rl, rr = query_rho(params, kc_ids, rel_ids, extra_rels, cfg)
    rl_h = _parent_mean(rl, p_mat, p_mask)
    rr_h = _parent_mean(rr, p_mat, p_mask)
    if cfg.box_mode == "sym_q2b":
        rl_h = rl_h + params["rho_rel_delta"][rel_prereq]
        rr_h = rl_h
    else:
        rl_h = rl_h + params["rho_rel_l"][rel_prereq]
        rr_h = rr_h + params["rho_rel_r"][rel_prereq]
    return _to_boxes(c_h, rl_h, rr_h, cfg)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def box_transe_loss(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    h: torch.Tensor,
    rel: torch.Tensor,
    t: torch.Tensor,
    neg: torch.Tensor,
    weight: torch.Tensor,
    mode: str,
    has_negative: Optional[torch.Tensor],
    cfg: CogBoxConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Self-adversarial box TransE loss plus the batch mean box width."""
    q_c, q_dl, q_dr = triple_query_box(e, r, params, h, rel, cfg)
    it_c = e[t]
    it_dl, it_dr = entity_box(e, params, t, cfg)
    if mode == "tail":
        pd = 12.0 - box_distance(it_c, it_dl, it_dr, q_c, q_dl, q_dr, cfg.box_mode, cfg.alpha_in, cfg.outside_weight)
        neg_c = e[neg]
        neg_dl, neg_dr = entity_box(e, params, neg, cfg)
        sd = 12.0 - box_distance(
            neg_c, neg_dl, neg_dr,
            q_c[:, None, :], q_dl[:, None, :], q_dr[:, None, :],
            cfg.box_mode, cfg.alpha_in, cfg.outside_weight,
        )
    elif mode == "head":
        pd = 12.0 - box_distance(q_c, q_dl, q_dr, it_c, it_dl, it_dr, cfg.box_mode, cfg.alpha_in, cfg.outside_weight)
        rel_b = rel[:, None].expand_as(neg)
        neg_c, neg_dl, neg_dr = triple_query_box(e, r, params, neg, rel_b, cfg)
        sd = 12.0 - box_distance(
            neg_c, neg_dl, neg_dr,
            it_c[:, None, :], it_dl[:, None, :], it_dr[:, None, :],
            cfg.box_mode, cfg.alpha_in, cfg.outside_weight,
        )
    else:
        raise ValueError(f"Unknown transe mode: {mode}")

    prob = torch.softmax(sd.detach(), dim=1)
    w = weight / (2.0 * weight.sum())
    neg_w = w if has_negative is None else w * has_negative
    pos_loss = (w * F.softplus(-pd)).sum()
    neg_loss = (neg_w * (prob * F.softplus(sd)).sum(dim=1)).sum()
    width = (it_dl + it_dr).mean() + (q_dl + q_dr).mean()
    return pos_loss + neg_loss, width


def containment_loss(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    prereq_triples: torch.Tensor,
    rel_prereq: int,
    cfg: CogBoxConfig,
) -> torch.Tensor:
    """Directional prerequisite inclusion ``Box(child) subset Box(parent) + r``."""
    kp = prereq_triples[:, 0]
    kc = prereq_triples[:, 2]
    if cfg.box_mode in ("asym_query_box", "asym_zpd_box"):
        # Read KC widths straight from the tables: in asym_query_box the entity
        # boxes are point candidates, but KC prerequisites still need geometry.
        dl_p = softplus_radius(params["rho_ent_l"][kp], cfg.delta_init)
        dr_p = softplus_radius(params["rho_ent_r"][kp], cfg.delta_init)
        dl_c = softplus_radius(params["rho_ent_l"][kc], cfg.delta_init)
        dr_c = softplus_radius(params["rho_ent_r"][kc], cfg.delta_init)
    else:
        dl_p, dr_p = entity_box(e, params, kp, cfg)
        dl_c, dr_c = entity_box(e, params, kc, cfg)
    pre = torch.full_like(kp, rel_prereq)
    dl_pre = softplus_radius(params["rho_rel_l"][pre], cfg.delta_init)
    dr_pre = softplus_radius(params["rho_rel_r"][pre], cfg.delta_init)
    shift = r[rel_prereq]

    upper_parent = e[kp] + shift + dr_p + dr_pre
    lower_parent = e[kp] + shift - dl_p - dl_pre
    upper_child = e[kc] + dr_c
    lower_child = e[kc] - dl_c
    violation = F.relu(upper_child - upper_parent) + F.relu(lower_parent - lower_child)
    return violation.sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Shared scoring
# ---------------------------------------------------------------------------


def _score_pairs(
    item_c: torch.Tensor,
    item_dl: torch.Tensor,
    item_dr: torch.Tensor,
    w_b: torch.Tensor,
    branch: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    hop: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    has_parents: Optional[torch.Tensor],
    cfg: CogBoxConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Q-grounded score for ``N`` (user, item) pairs.

    ``item_*`` are ``(N, D)``, ``w_b`` is ``(N, 112)`` and every branch entry is
    ``(112, D)`` or ``(N, 112, D)``.  Returns the total score and the raw per-KC
    ``ml`` matrix so the caller can audit IN_Q / OUT_Q attribution on the very
    same tensors.
    """
    def _sm(key: str) -> torch.Tensor:
        c, dl, dr = branch[key]
        return 12.0 - box_distance(
            item_c[:, None, :], item_dl[:, None, :], item_dr[:, None, :],
            c, dl, dr, cfg.box_mode, cfg.alpha_in, cfg.outside_weight,
        )

    sm = _sm("ml")
    sp = _sm("pk")
    sf = _sm("fr")
    tot = cfg.w_ml * (w_b * sm).sum(dim=1) + cfg.w_pk * (w_b * sp).sum(dim=1)
    tot = tot + cfg.w_fr * (w_b * sf).sum(dim=1)
    if hop is not None and cfg.prereq_hop_weight > 0 and has_parents is not None:
        c, dl, dr = hop
        s_hop = 12.0 - box_distance(
            item_c[:, None, :], item_dl[:, None, :], item_dr[:, None, :],
            c, dl, dr, cfg.box_mode, cfg.alpha_in, cfg.outside_weight,
        )
        w_pr = w_b * has_parents[None, :].to(w_b.dtype)
        denom = w_pr.sum(dim=1).clamp(min=1e-8)
        has_any = (w_pr.sum(dim=1) > 0).to(w_b.dtype)
        tot = tot + cfg.prereq_hop_weight * ((w_pr * s_hop).sum(dim=1) / denom) * has_any
    return tot, sm


def per_kc_ml_scores(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    kc_ids: torch.Tensor,
    ml_rel_ids: torch.Tensor,
    ex_ids: torch.Tensor,
    rel_rec: int,
    cfg: CogBoxConfig,
    block: int = 64,
) -> torch.Tensor:
    """Per-KC mastery score matrix ``(112, C)`` for one student."""
    aq = state_query_boxes(e, r, params, kc_ids, ml_rel_ids[None, :], (rel_rec,), cfg)
    q_c, q_dl, q_dr = aq[0][0], aq[1][0], aq[2][0]
    item_c = e[ex_ids]
    item_dl, item_dr = entity_box(e, params, ex_ids, cfg)
    out = torch.empty((ml_rel_ids.shape[0], ex_ids.shape[0]), dtype=e.dtype, device=e.device)
    for start in range(0, ex_ids.shape[0], block):
        sl = slice(start, min(start + block, ex_ids.shape[0]))
        sm = 12.0 - box_distance(
            item_c[sl][:, None, :], item_dl[sl][:, None, :], item_dr[sl][:, None, :],
            q_c[None, :, :], q_dl[None, :, :], q_dr[None, :, :],
            cfg.box_mode, cfg.alpha_in, cfg.outside_weight,
        )
        out[:, sl] = sm.transpose(0, 1)
    return out


def score_items_cogbox_torch(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    kc_local_t: torch.Tensor,
    ex_local_t: torch.Tensor,
    item_w_t: torch.Tensor,
    ml_ids_t: torch.Tensor,
    pk_ids_t: torch.Tensor,
    frkc_ids_t: torch.Tensor,
    rel_rec: int,
    rel_prereq: int,
    cfg: CogBoxConfig,
    p_mat_t: torch.Tensor,
    p_mask_t: torch.Tensor,
    block: int = 64,
) -> torch.Tensor:
    """Exact differentiable Q-grounded scores ``(U, C)`` shared by all callers."""
    U = ml_ids_t.shape[0]
    C = ex_local_t.shape[0]
    has_parents = p_mask_t.sum(dim=1) > 0
    use_hop = cfg.prereq_hop_weight > 0 and bool(has_parents.any())
    scores = torch.empty((U, C), dtype=e.dtype, device=e.device)

    for u in range(U):
        aq = state_query_boxes(e, r, params, kc_local_t, ml_ids_t[u][None, :], (rel_rec,), cfg)
        bq = state_query_boxes(e, r, params, kc_local_t, pk_ids_t[u][None, :], (rel_rec,), cfg)
        fq = state_query_boxes(e, r, params, kc_local_t, frkc_ids_t[u][None, :], (rel_rec,), cfg)
        branch = {"ml": (aq[0][0], aq[1][0], aq[2][0]),
                  "pk": (bq[0][0], bq[1][0], bq[2][0]),
                  "fr": (fq[0][0], fq[1][0], fq[2][0])}
        hop_u = None
        if use_hop:
            hp = hop_query_boxes(
                e, r, params, kc_local_t, ml_ids_t[u][None, :], (rel_rec,),
                rel_prereq, p_mat_t, p_mask_t, cfg,
            )
            hop_u = (hp[0][0], hp[1][0], hp[2][0])
        for start in range(0, C, block):
            sl = slice(start, min(start + block, C))
            ids = ex_local_t[sl]
            item_dl, item_dr = entity_box(e, params, ids, cfg)
            tot, _ = _score_pairs(e[ids], item_dl, item_dr, item_w_t[sl], branch, hop_u, has_parents, cfg)
            scores[u, sl] = tot
    return scores


def _box_alignment_chunk(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    kc_local_t: torch.Tensor,
    ex_local_t: torch.Tensor,
    ml_train_t: torch.Tensor,
    pk_train_t: torch.Tensor,
    frkc_train_t: torch.Tensor,
    item_w_t: torch.Tensor,
    u_rep: torch.Tensor,
    items: torch.Tensor,
    rel_rec: int,
    rel_prereq: int,
    has_parents: torch.Tensor,
    p_mat_t: torch.Tensor,
    p_mask_t: torch.Tensor,
    cfg: CogBoxConfig,
) -> torch.Tensor:
    """One chunk of :func:`pair_alignment_scores`."""
    ex_ids = ex_local_t[items]
    item_dl, item_dr = entity_box(e, params, ex_ids, cfg)
    aq = state_query_boxes(e, r, params, kc_local_t, ml_train_t[u_rep], (rel_rec,), cfg)
    bq = state_query_boxes(e, r, params, kc_local_t, pk_train_t[u_rep], (rel_rec,), cfg)
    fq = state_query_boxes(e, r, params, kc_local_t, frkc_train_t[u_rep], (rel_rec,), cfg)
    hop = None
    if cfg.prereq_hop_weight > 0 and bool(has_parents.any()):
        hop = hop_query_boxes(
            e, r, params, kc_local_t, ml_train_t[u_rep], (rel_rec,),
            rel_prereq, p_mat_t, p_mask_t, cfg,
        )
    tot, _ = _score_pairs(
        e[ex_ids], item_dl, item_dr, item_w_t[items],
        {"ml": aq, "pk": bq, "fr": fq}, hop, has_parents, cfg,
    )
    return tot


def pair_alignment_scores(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    kc_local_t: torch.Tensor,
    ex_local_t: torch.Tensor,
    ml_train_t: torch.Tensor,
    pk_train_t: torch.Tensor,
    frkc_train_t: torch.Tensor,
    item_w_t: torch.Tensor,
    u_rep: torch.Tensor,
    flat_items: torch.Tensor,
    rel_rec: int,
    rel_prereq: int,
    has_parents: torch.Tensor,
    p_mat_t: torch.Tensor,
    p_mask_t: torch.Tensor,
    cfg: CogBoxConfig,
    chunk: int = 32,
) -> torch.Tensor:
    """Contrastive alignment scores for explicit ``(user, item)`` pairs.

    Chunked so the ``(N, 112, D)`` query boxes stay small on a small GPU; the
    per-row arithmetic is identical to the unchunked batch.
    """
    outs = [
        _box_alignment_chunk(
            e, r, params, kc_local_t, ex_local_t, ml_train_t, pk_train_t, frkc_train_t,
            item_w_t, u_rep[start:start + chunk], flat_items[start:start + chunk],
            rel_rec, rel_prereq, has_parents, p_mat_t, p_mask_t, cfg,
        )
        for start in range(0, flat_items.shape[0], chunk)
    ]
    return torch.cat(outs)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def box_stats(params: Dict[str, torch.Tensor], cfg: CogBoxConfig) -> Dict[str, float]:
    """Radius scale and asymmetry diagnostics of the learned boxes."""
    if cfg.box_mode == "none" or not params:
        return {"delta_mean": 0.0, "delta_std": 0.0, "asym_gap_mean": 0.0}
    with torch.no_grad():
        if cfg.box_mode == "sym_q2b":
            rad = softplus_radius(params["rho_ent"].detach(), cfg.delta_init)
            rad_rel = softplus_radius(params["rho_rel_delta"].detach(), cfg.delta_init)
            both = torch.cat([rad.reshape(-1), rad_rel.reshape(-1)])
            return {
                "delta_mean": float(both.mean()),
                "delta_std": float(both.std(unbiased=False)),
                "asym_gap_mean": 0.0,
            }
        if cfg.box_mode == "asym_query_box":
            dl = softplus_radius(
                torch.cat([params["rho_ent_l"].detach(), params["rho_rel_l"].detach()]), cfg.delta_init
            )
            dr = softplus_radius(
                torch.cat([params["rho_ent_r"].detach(), params["rho_rel_r"].detach()]), cfg.delta_init
            )
            both = torch.cat([dl.reshape(-1), dr.reshape(-1)])
            return {
                "delta_mean": float(0.5 * (dl.mean() + dr.mean())),
                "delta_std": float(both.std(unbiased=False)),
                "asym_gap_mean": float((dr - dl).abs().mean()),
            }
        dl = softplus_radius(params["rho_ent_l"].detach(), cfg.delta_init)
        dr = softplus_radius(params["rho_ent_r"].detach(), cfg.delta_init)
        both = torch.cat([dl.reshape(-1), dr.reshape(-1)])
        return {
            "delta_mean": float(0.5 * (dl.mean() + dr.mean())),
            "delta_std": float(both.std(unbiased=False)),
            "asym_gap_mean": float((dr - dl).abs().mean()),
        }


def _train_box_gpu(assets: ABAssets, seed: int, cfg: CogBoxConfig) -> Tuple[dict, dict]:
    started = time.monotonic()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    base = assets.base

    e_init, r_base = model_arrays(seed, base.entity_rows)
    dim = e_init.shape[1]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126]))
    scale = 1.0 / np.sqrt(dim)
    r_covers = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_prereq = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_init = np.vstack([r_base.astype(np.float32), r_covers, r_prereq])

    e = torch.tensor(e_init, dtype=torch.float32, device=device, requires_grad=True)
    r = torch.tensor(r_init, dtype=torch.float32, device=device, requires_grad=True)
    params = init_box_params(len(base.entity_rows), base.n_relations, dim, cfg, device)
    groups: List[dict] = [{"params": [e, r], "lr": cfg.lr}]
    if params:
        groups.append({"params": list(params.values()), "lr": cfg.box_lr})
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
    prereq_t = torch.tensor(base.prereq_triples, dtype=torch.long, device=device)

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

    base_losses, align_losses, struct_losses, contain_losses = [], [], [], []
    for step in range(1, cfg.steps + 1):
        opt.zero_grad(set_to_none=True)
        row = np.r_[
            batch_rng.choice(rec_rows, cfg.rec_batch, replace=False),
            batch_rng.choice(state_rows, cfg.state_batch, replace=False),
        ]
        h, rel, t = main_triples[row].T
        mode = "head" if step % 2 else "tail"
        neg, ok = _sample_negatives_fast(
            h, rel, t, mode, neg_rng, base.typed_pools, base.type_code, th, tt, cfg.n_neg
        )
        loss_base, width = box_transe_loss(
            e, r, params,
            torch.tensor(h, dtype=torch.long, device=device),
            torch.tensor(rel, dtype=torch.long, device=device),
            torch.tensor(t, dtype=torch.long, device=device),
            torch.tensor(neg, dtype=torch.long, device=device),
            torch.tensor(main_w[row], dtype=torch.float32, device=device),
            mode,
            torch.tensor(ok, dtype=torch.bool, device=device),
            cfg,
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
        loss_struct, s_width = box_transe_loss(
            e, r, params,
            torch.tensor(sh, dtype=torch.long, device=device),
            torch.tensor(sr, dtype=torch.long, device=device),
            torch.tensor(st, dtype=torch.long, device=device),
            torch.tensor(s_neg, dtype=torch.long, device=device),
            torch.tensor(struct_w[s_idx], dtype=torch.float32, device=device),
            s_mode,
            torch.tensor(s_ok, dtype=torch.bool, device=device),
            cfg,
        )
        total_loss = total_loss + cfg.struct_weight * loss_struct
        struct_losses.append(float(loss_struct.detach().cpu()))
        width = 0.5 * (width + s_width)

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

            def batch_query_score(item_ids_t: torch.Tensor) -> torch.Tensor:
                flat = item_ids_t.reshape(-1)
                if item_ids_t.ndim == 2:
                    u_rep = u_idx_t[:, None].expand(-1, item_ids_t.shape[1]).reshape(-1)
                else:
                    u_rep = u_idx_t
                tot = pair_alignment_scores(
                    e, r, params, kc_local_t, ex_local_t, ml_train_t, pk_train_t, frkc_train_t,
                    item_w_t, u_rep, flat, base.rel_rec, base.rel_prereq,
                    has_parents_t, p_mat_t, p_mask_t, cfg,
                )
                return tot.reshape(item_ids_t.shape)

            s_pos = batch_query_score(pos_item_t)
            s_neg = batch_query_score(neg_item_t)
            loss_align = F.softplus((s_neg - s_pos[:, None]) / cfg.align_temp).mean()
            total_loss = total_loss + cfg.align_weight * loss_align
            align_losses.append(float(loss_align.detach().cpu()))

        if cfg.box_mode in ("asym_zpd_box", "asym_query_box") and cfg.prereq_contain_weight > 0 and len(base.prereq_triples) > 0:
            loss_contain = containment_loss(e, r, params, prereq_t, base.rel_prereq, cfg)
            total_loss = total_loss + cfg.prereq_contain_weight * loss_contain
            contain_losses.append(float(loss_contain.detach().cpu()))

        if cfg.vol_reg_weight > 0:
            total_loss = total_loss + cfg.vol_reg_weight * width

        total_loss.backward()
        opt.step()

    e_np = e.detach().cpu().numpy()
    r_np = r.detach().cpu().numpy()
    if not (np.isfinite(e_np).all() and np.isfinite(r_np).all()):
        raise RuntimeError(f"Non-finite weights in arm {cfg.name}")
    for k, v in params.items():
        if not bool(torch.isfinite(v).all()):
            raise RuntimeError(f"Non-finite box parameter {k} in arm {cfg.name}")

    ckpt = {
        "entity": e_np,
        "relation": r_np,
        **{k: v.detach().cpu().numpy() for k, v in params.items()},
    }
    meta = {
        "name": cfg.name,
        "seed": seed,
        "box_mode": cfg.box_mode,
        "train_seconds": round(time.monotonic() - started, 3),
        "mean_base_loss": float(np.mean(base_losses)),
        "mean_align_loss": float(np.mean(align_losses)) if align_losses else None,
        "mean_struct_loss": float(np.mean(struct_losses)) if struct_losses else None,
        "mean_contain_loss": float(np.mean(contain_losses)) if contain_losses else None,
        "device": str(device),
        **box_stats(params, cfg),
    }
    return ckpt, meta


def train_cogbox_gpu(assets: ABAssets, seed: int, cfg: CogBoxConfig) -> Tuple[dict, dict]:
    """Train one CogBox arm; returns ``(checkpoint, meta)``."""
    if cfg.box_mode == "none":
        e_np, r_np, meta = train_arm_gpu(assets.base, seed, core_arm_config(cfg))
        ckpt = {"entity": e_np, "relation": r_np}
        meta.update({"box_mode": "none", "delta_mean": 0.0, "delta_std": 0.0, "asym_gap_mean": 0.0})
        return ckpt, meta
    return _train_box_gpu(assets, seed, cfg)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_cogbox_valid_gpu(
    assets: ABAssets, ckpt: dict, pool: np.ndarray, cfg: CogBoxConfig
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Score the 92 validation students on ``pool`` and audit IN_Q / OUT_Q."""
    if cfg.box_mode == "none":
        return evaluate_valid_scores_gpu(
            assets.base, ckpt["entity"], ckpt["relation"], pool, core_arm_config(cfg)
        )

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    base = assets.base
    e = torch.tensor(ckpt["entity"], dtype=torch.float32, device=device)
    r = torch.tensor(ckpt["relation"], dtype=torch.float32, device=device)
    params = {
        k: torch.tensor(v, dtype=torch.float32, device=device)
        for k, v in ckpt.items() if k.startswith("rho_")
    }

    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_local_t = torch.tensor(base.ex_local[pool], dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content[pool], dtype=torch.float32, device=device)
    ml_t = torch.tensor(base.ml_valid, dtype=torch.long, device=device)
    pk_t = torch.tensor(base.pk_valid, dtype=torch.long, device=device)
    frkc_t = torch.tensor(base.frkc_valid, dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    p_mat_t = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32, device=device)

    scores_t = score_items_cogbox_torch(
        e, r, params, kc_local_t, ex_local_t, item_w_t, ml_t, pk_t, frkc_t,
        base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
    )
    scores = scores_t.cpu().numpy().astype(np.float64)

    rows = []
    for u in range(len(base.valid_uids)):
        sm = per_kc_ml_scores(e, r, params, kc_local_t, ml_t[u], ex_local_t, base.rel_rec, cfg)
        rows.append(in_q_attribution_metrics(e[ex_local_t], sm, scores_t[u], item_w_t))
    return scores, mean_attribution(rows)
