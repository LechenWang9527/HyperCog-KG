"""Plan B: CogFunc-KG, continuous Chebyshev operator fields on Core_Bal035.

KG4EER truncates continuous mastery / demand / forgetting into 303 isolated
relation ids.  CogFunc replaces that lookup with a functional expansion evaluated
at the true unquantized value ``v in [0, 1]``:

    T_f(e_k, v) = (1 + gamma_f(v)) * e_k + beta_f(v)

The state budget shrinks from ``303 * 1000 = 303,000`` relation rows to
``3 * M * 1000`` coefficients (``M = 16`` gives 48,000, a 84.16% cut) while the
model keeps the continuous signal the binning throws away.

Modes
-----
``discrete``           exact Core_Bal035 parity (delegated).
``cheb_pure``          translation only, no 303-bin table at all.
``cheb_gated``         translation plus zero-init dimension gating.
``cheb_residual_gated`` keeps the 303-bin anchor and learns a gated continuous
                       residual, isolating the fit loss from the gating gain.

The Chebyshev recurrence (never ``arccos``) keeps gradients finite at exactly
``v = 0`` and ``v = 1``, which is where the binning hurts most.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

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

FUNC_MODES = ("discrete", "cheb_pure", "cheb_gated", "cheb_residual_gated")
N_STATE_BINS = 303


@dataclass
class CogFuncConfig:
    """CogFunc-KG arm configuration (Core_Bal035 budget by default)."""

    name: str
    func_mode: str = "discrete"            # "discrete" | "cheb_pure" | "cheb_gated" | "cheb_residual_gated"
    cheb_order: int = 16
    pkc_warp: str = "log20"
    gate_scale: float = 0.10
    gate_reg: float = 0.01
    func_lr: float = 2e-4
    sobolev_weights: Tuple[float, float, float] = (0.8, 0.8, 0.8)
    res_reg: float = 0.0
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
        if self.func_mode not in FUNC_MODES:
            raise ValueError(f"Unknown func_mode: {self.func_mode}")
        if self.cheb_order < 2:
            raise ValueError("cheb_order must be >= 2")
        if len(self.sobolev_weights) != 3:
            raise ValueError("sobolev_weights must have exactly 3 entries")
        if any(float(w) < 0.0 for w in self.sobolev_weights):
            raise ValueError("sobolev_weights entries must be >= 0")
        if self.res_reg < 0.0:
            raise ValueError("res_reg must be >= 0")


def core_arm_config(cfg: CogFuncConfig) -> ArmConfig:
    """The exact Core_Bal035 arm every functional variant is controlled against."""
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
# Chebyshev basis
# ---------------------------------------------------------------------------


def _warp_np(v: np.ndarray, warp: str) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    if warp == "log20":
        return np.log1p(20.0 * v) / math.log1p(20.0)
    return v


def chebyshev_basis(v: torch.Tensor, order: int, warp: str) -> torch.Tensor:
    """Chebyshev polynomials ``T_0 .. T_{order-1}`` of the warped value.

    Uses the three-term recurrence ``T_k = 2x T_{k-1} - T_{k-2}`` instead of
    ``cos(k * arccos(x))`` so gradients stay finite at exactly ``x = +-1``.
    Returns shape ``(*v.shape, order)``.
    """
    vc = (torch.log1p(20.0 * v.clamp(0.0, 1.0)) / math.log1p(20.0)) if warp == "log20" else v.clamp(0.0, 1.0)
    x = (2.0 * vc - 1.0).clamp(-1.0, 1.0)
    cols = [torch.ones_like(x), x]
    for _ in range(2, order):
        cols.append(2.0 * x * cols[-1] - cols[-2])
    return torch.stack(cols[:order], dim=-1)


def fit_chebyshev_coeffs(
    r_block: np.ndarray, counts: np.ndarray, order: int, warp: str,
    sobolev_weight: float = 0.8,
) -> Tuple[np.ndarray, float]:
    """Frequency weighted least squares warm start for one relation family.

    ``r_block`` is the frozen ``(101, dim)`` bin table, ``counts`` the per-bin
    training frequency.  Returns the float32 coefficient matrix and the
    frequency weighted cosine between the fit and the frozen table.
    """
    v = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    v_dense = np.concatenate([np.linspace(0.0, 0.02, 41), np.linspace(0.02, 1.0, 100)[1:]])

    def _cheb_np(vals: np.ndarray) -> np.ndarray:
        x_arr = 2.0 * _warp_np(vals, warp) - 1.0
        cols = [np.ones_like(x_arr), x_arr]
        for _ in range(2, order):
            cols.append(2.0 * x_arr * cols[-1] - cols[-2])
        return np.stack(cols[:order], axis=-1)

    T = _cheb_np(v)                                          # (101, order)
    Td = _cheb_np(v_dense)                                   # dense continuous grid
    D2 = Td[2:] - 2.0 * Td[1:-1] + Td[:-2]                   # Sobolev 2nd-diff eliminates gap Runge spikes
    w = np.sqrt(np.asarray(counts, dtype=np.float64) + 1.0)
    w_scale = float(np.mean(w ** 2))
    Tw = T * w[:, None]
    rw = np.asarray(r_block, dtype=np.float64) * w[:, None]
    reg = float(sobolev_weight) * w_scale * (D2.T @ D2) + 1e-4 * w_scale * np.diag([k ** 2 for k in range(order)])
    C = np.linalg.solve(Tw.T @ Tw + reg, Tw.T @ rw)
    recon = T @ C
    block = np.asarray(r_block, dtype=np.float64)
    # Frequency weighted cosine in the row space of the WLS objective.
    num = float(np.sum((recon * w[:, None]) * (block * w[:, None])))
    den = float(np.linalg.norm(recon * w[:, None]) * np.linalg.norm(block * w[:, None]))
    cos = num / max(den, 1e-12)
    return C.astype(np.float32), cos


def _family_warp(family: int, cfg: CogFuncConfig) -> str:
    return cfg.pkc_warp if family == 1 else "linear"


def _tail_rel(r: torch.Tensor, rel_id: int, cfg: CogFuncConfig) -> torch.Tensor:
    """Fetch a structural relation (``rec`` / ``covers`` / ``prereq``).

    ``cheb_pure`` / ``cheb_gated`` only keep those three rows; the residual mode
    keeps the full anchored table and indexes it directly.
    """
    if cfg.func_mode == "cheb_residual_gated":
        return r[rel_id]
    return r[rel_id - N_STATE_BINS]


# ---------------------------------------------------------------------------
# Continuous state table
# ---------------------------------------------------------------------------


def state_value_table(assets: ABAssets) -> Tuple[np.ndarray, np.ndarray]:
    """Exact continuous value and family id of every ``state_triples`` row.

    Families: 0 = ``mlkc``, 1 = ``pkc``, 2 = ``exfr``.  The lookup is O(1) per
    row and is built once before the training loop.
    """
    base = assets.base
    state = base.state_triples
    n = len(state)
    values = np.zeros(n, dtype=np.float32)
    family = np.zeros(n, dtype=np.int8)

    row_of = np.full(len(base.entity_rows), -1, dtype=np.int64)
    row_of[base.train_local_rows] = np.arange(len(base.train_local_rows))
    kc0 = int(base.kc_local[0])
    rel = state[:, 1]
    h = state[:, 0]
    t = state[:, 2]

    m = rel <= 100
    values[m] = base.train_mastery[row_of[t[m]], h[m] - kc0]
    family[m] = 0
    m = (rel >= 101) & (rel <= 201)
    values[m] = base.train_demand[row_of[t[m]], h[m] - kc0]
    family[m] = 1
    m = rel >= 202
    values[m] = base.train_efr[row_of[t[m]], base.ex_pos_from_local[h[m]]]
    family[m] = 2
    return values, family


def _state_counts(assets: ABAssets) -> List[np.ndarray]:
    """Per-bin training frequencies of the three state families."""
    base = assets.base
    ml = np.rint(base.train_mastery.astype(np.float64) * 100.0).astype(np.int64).ravel()
    pk = np.rint(base.train_demand.astype(np.float64) * 100.0).astype(np.int64).ravel()
    fr = np.rint(base.train_efr.astype(np.float64) * 100.0).astype(np.int64).ravel()
    return [
        np.bincount(np.clip(ml, 0, 100), minlength=101).astype(np.float64),
        np.bincount(np.clip(pk, 0, 100), minlength=101).astype(np.float64),
        np.bincount(np.clip(fr, 0, 100), minlength=101).astype(np.float64),
    ]


# ---------------------------------------------------------------------------
# Parameterization
# ---------------------------------------------------------------------------


def _family_block(r_init: np.ndarray, family: int) -> np.ndarray:
    lo = family * 101
    return r_init[lo: lo + 101]


def warm_start_coeffs(
    r_init: np.ndarray, counts: List[np.ndarray], cfg: CogFuncConfig
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """WLS Chebyshev warm start for the three state families."""
    coeffs: Dict[str, np.ndarray] = {}
    cos: Dict[str, float] = {}
    names = ("ml", "pk", "fr")
    for family, name in enumerate(names):
        C, c = fit_chebyshev_coeffs(
            _family_block(r_init, family), counts[family], cfg.cheb_order, _family_warp(family, cfg),
            sobolev_weight=cfg.sobolev_weights[family],
        )
        coeffs[name] = C
        cos[name] = float(c)
    return coeffs, cos


def _state_features(
    basis: torch.Tensor,
    group: torch.Tensor,
    C_hat: torch.Tensor,
    Cg_hat: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``beta_f(v)`` and the soft gate offset for every row.

    ``C_hat`` / ``Cg_hat`` are stacked ``(3, order, dim)`` coefficient tensors and
    ``group`` is ``(N,)`` with 0/1/2 for ``mlkc`` / ``pkc`` / ``exfr``.
    """
    beta = torch.bmm(basis.unsqueeze(1), C_hat[group]).squeeze(1)
    gamma = torch.bmm(basis.unsqueeze(1), Cg_hat[group]).squeeze(1)
    return beta, gamma


def _stacked(params: Dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    return torch.stack([params[f"{prefix}_ml"], params[f"{prefix}_pk"], params[f"{prefix}_fr"]])


def _branch_vector(
    e_kc: torch.Tensor,
    rel_ids: torch.Tensor,
    values: torch.Tensor,
    family: int,
    params: Dict[str, torch.Tensor],
    r: torch.Tensor,
    cfg: CogFuncConfig,
) -> torch.Tensor:
    """``T_f(e_kc, v) + r_anchor`` for one branch, shape ``(..., D)``."""
    name = ("ml", "pk", "fr")[family]
    prefix = "C_res" if cfg.func_mode == "cheb_residual_gated" else "C"
    basis = chebyshev_basis(values, cfg.cheb_order, _family_warp(family, cfg))
    beta = basis @ params[f"{prefix}_{name}"]
    vec = e_kc + beta
    if cfg.func_mode in ("cheb_gated", "cheb_residual_gated"):
        gamma = cfg.gate_scale * torch.tanh(basis @ params[f"C_gate_{name}"])
        vec = e_kc * (1.0 + gamma) + beta
    if cfg.func_mode == "cheb_residual_gated":
        vec = vec + r[rel_ids]
    return vec


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def _basis_by_family(
    values: torch.Tensor, family: torch.Tensor, cfg: CogFuncConfig
) -> torch.Tensor:
    """Chebyshev basis with the warp applied per state family."""
    linear = chebyshev_basis(values, cfg.cheb_order, "linear")
    if cfg.pkc_warp == "linear":
        return linear
    warped = chebyshev_basis(values, cfg.cheb_order, cfg.pkc_warp)
    return torch.where((family == 1)[:, None], warped, linear)


def func_transe_loss(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    h: torch.Tensor,
    rel: torch.Tensor,
    t: torch.Tensor,
    neg: torch.Tensor,
    weight: torch.Tensor,
    mode: str,
    has_negative: torch.Tensor,
    is_state: torch.Tensor,
    values: torch.Tensor,
    group: torch.Tensor,
    cfg: CogFuncConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Self-adversarial loss with functional state vectors; returns (loss, gate)."""
    n = h.shape[0]
    dim = e.shape[1]
    beta = torch.zeros((n, dim), dtype=e.dtype, device=e.device)
    gamma = torch.zeros((n, dim), dtype=e.dtype, device=e.device)
    if bool(is_state.any()):
        basis = _basis_by_family(values, group, cfg)
        if cfg.func_mode == "cheb_residual_gated":
            b, g = _state_features(basis, group, _stacked(params, "C_res"), _stacked(params, "C_gate"))
            beta = torch.where(is_state[:, None], b, beta)
            gamma = torch.where(is_state[:, None], cfg.gate_scale * torch.tanh(g), gamma)
        elif cfg.func_mode == "cheb_gated":
            b, g = _state_features(basis, group, _stacked(params, "C"), _stacked(params, "C_gate"))
            beta = torch.where(is_state[:, None], b, beta)
            gamma = torch.where(is_state[:, None], cfg.gate_scale * torch.tanh(g), gamma)
        else:
            b, _ = _state_features(basis, group, _stacked(params, "C"), _stacked(params, "C"))
            beta = torch.where(is_state[:, None], b, beta)

    if cfg.func_mode == "cheb_residual_gated":
        sv = r[rel] + beta
    else:
        tail_vec = r[(rel - 303).clamp(min=0)]
        sv = torch.where(is_state[:, None], beta, tail_vec)

    g = 1.0 + gamma
    h_mod = e[h] * g + sv
    pos = (h_mod - e[t]).abs().sum(dim=1)
    if mode == "tail":
        neg_d = (h_mod[:, None, :] - e[neg]).abs().sum(dim=2)
    elif mode == "head":
        neg_d = (e[neg] * g[:, None, :] + sv[:, None, :] - e[t][:, None, :]).abs().sum(dim=2)
    else:
        raise ValueError(f"Unknown transe mode: {mode}")
    pd = 12.0 - pos
    sd = 12.0 - neg_d

    prob = torch.softmax(sd.detach(), dim=1)
    w = weight / (2.0 * weight.sum())
    neg_w = w * has_negative
    loss = (w * F.softplus(-pd)).sum() + (neg_w * (prob * F.softplus(sd)).sum(dim=1)).sum()
    return loss, gamma


# ---------------------------------------------------------------------------
# Shared scoring
# ---------------------------------------------------------------------------


def _score_pairs(
    item_vec: torch.Tensor,
    w_b: torch.Tensor,
    ml_vec: torch.Tensor,
    pk_vec: torch.Tensor,
    fr_vec: torch.Tensor,
    hop_vec: torch.Tensor,
    has_parents: torch.Tensor,
    cfg: CogFuncConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Q-grounded score for ``N`` (user, item) pairs."""
    def _sm(vec: torch.Tensor) -> torch.Tensor:
        return 12.0 - (vec - item_vec[:, None, :]).abs().sum(dim=-1)

    sm = _sm(ml_vec)
    sp = _sm(pk_vec)
    sf = _sm(fr_vec)
    tot = cfg.w_ml * (w_b * sm).sum(dim=1) + cfg.w_pk * (w_b * sp).sum(dim=1)
    tot = tot + cfg.w_fr * (w_b * sf).sum(dim=1)
    if cfg.prereq_hop_weight > 0 and has_parents is not None:
        s_hop = _sm(hop_vec)
        w_pr = w_b * has_parents[None, :].to(w_b.dtype)
        denom = w_pr.sum(dim=1).clamp(min=1e-8)
        has_any = (w_pr.sum(dim=1) > 0).to(w_b.dtype)
        tot = tot + cfg.prereq_hop_weight * ((w_pr * s_hop).sum(dim=1) / denom) * has_any
    return tot, sm


def _parent_mean(x: torch.Tensor, p_mat: torch.Tensor, p_mask: torch.Tensor) -> torch.Tensor:
    out = None
    for j in range(p_mat.shape[1]):
        term = x[:, p_mat[:, j], :] * p_mask[:, j][None, :, None]
        out = term if out is None else out + term
    return out


def per_kc_scores_for_user(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    kc_ids: torch.Tensor,
    ml_ids: torch.Tensor,
    ml_values: torch.Tensor,
    ex_ids: torch.Tensor,
    rel_rec: int,
    cfg: CogFuncConfig,
) -> torch.Tensor:
    """Per-KC mastery score matrix ``(112, C)`` for one student.

    Uses the very same branch vector (including the ``rec`` shift) as
    :func:`score_items_cogfunc_torch`, so the attribution audit sees the exact
    per-KC scores that built the ranking.
    """
    ml_vec = _branch_vector(e[kc_ids], ml_ids, ml_values, 0, params, r, cfg)
    ml_vec = ml_vec + _tail_rel(r, rel_rec, cfg)
    item_vec = e[ex_ids]
    return 12.0 - (ml_vec[:, None, :] - item_vec[None, :, :]).abs().sum(dim=-1)


def score_items_cogfunc_torch(
    e: torch.Tensor,
    r: torch.Tensor,
    params: Dict[str, torch.Tensor],
    kc_local_t: torch.Tensor,
    ex_local_t: torch.Tensor,
    item_w_t: torch.Tensor,
    ml_ids_t: torch.Tensor,
    pk_ids_t: torch.Tensor,
    frkc_ids_t: torch.Tensor,
    ml_cont_t: torch.Tensor,
    pk_cont_t: torch.Tensor,
    frkc_cont_t: torch.Tensor,
    rel_rec: int,
    rel_prereq: int,
    cfg: CogFuncConfig,
    p_mat_t: torch.Tensor,
    p_mask_t: torch.Tensor,
    block: int = 64,
) -> torch.Tensor:
    """Exact differentiable Q-grounded scores ``(U, C)`` shared by all callers."""
    U = ml_ids_t.shape[0]
    C = ex_local_t.shape[0]
    has_parents = p_mask_t.sum(dim=1) > 0
    use_hop = cfg.prereq_hop_weight > 0 and bool(has_parents.any())
    rec_vec = _tail_rel(r, rel_rec, cfg)
    scores = torch.empty((U, C), dtype=e.dtype, device=e.device)
    kc_e = e[kc_local_t]

    for u in range(U):
        ml_vec = _branch_vector(kc_e, ml_ids_t[u][None, :], ml_cont_t[u][None, :], 0, params, r, cfg) + rec_vec
        pk_vec = _branch_vector(kc_e, pk_ids_t[u][None, :], pk_cont_t[u][None, :], 1, params, r, cfg) + rec_vec
        fr_vec = _branch_vector(kc_e, frkc_ids_t[u][None, :], frkc_cont_t[u][None, :], 2, params, r, cfg) + rec_vec
        hop_vec = None
        if use_hop:
            hop_vec = _parent_mean(ml_vec, p_mat_t, p_mask_t) + _tail_rel(r, rel_prereq, cfg)
        for start in range(0, C, block):
            sl = slice(start, min(start + block, C))
            tot, _ = _score_pairs(
                e[ex_local_t[sl]], item_w_t[sl], ml_vec, pk_vec, fr_vec, hop_vec, has_parents, cfg
            )
            scores[u, sl] = tot
    return scores


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _gamma_rms(
    params: Dict[str, torch.Tensor], cfg: CogFuncConfig, family_values: List[np.ndarray]
) -> float:
    if cfg.func_mode not in ("cheb_gated", "cheb_residual_gated"):
        return 0.0
    with torch.no_grad():
        vals = []
        for family, name in enumerate(("ml", "pk", "fr")):
            v = family_values[family][:512]
            c_gate = params[f"C_gate_{name}"]
            basis = chebyshev_basis(
                torch.as_tensor(v, dtype=torch.float32, device=c_gate.device),
                cfg.cheb_order,
                _family_warp(family, cfg),
            )
            gamma = cfg.gate_scale * torch.tanh(basis @ c_gate)
            vals.append(gamma.reshape(-1))
        return float(torch.cat(vals).pow(2).mean().sqrt())


def _train_func_gpu(assets: ABAssets, seed: int, cfg: CogFuncConfig) -> Tuple[dict, dict]:
    started = time.monotonic()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    base = assets.base
    e_init, r_base = model_arrays(seed, base.entity_rows)
    dim = int(e_init.shape[1])

    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126]))
    scale = 1.0 / np.sqrt(dim)
    r_covers = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_prereq = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_full = np.vstack([r_base.astype(np.float32), r_covers, r_prereq])

    e = torch.tensor(e_init, dtype=torch.float32, device=device, requires_grad=True)
    keep_full_table = cfg.func_mode == "cheb_residual_gated"
    r = torch.tensor(
        r_full if keep_full_table else r_full[303:306],
        dtype=torch.float32, device=device, requires_grad=True,
    )
    params: Dict[str, torch.Tensor] = {}

    counts = _state_counts(assets)
    cos_init = {"ml": 0.0, "pk": 0.0, "fr": 0.0}
    if cfg.func_mode != "cheb_residual_gated":
        coeffs, cos_init = warm_start_coeffs(r_full, counts, cfg)
        for name in ("ml", "pk", "fr"):
            params[f"C_{name}"] = torch.tensor(coeffs[name], dtype=torch.float32, device=device, requires_grad=True)
    else:
        for name in ("ml", "pk", "fr"):
            params[f"C_res_{name}"] = torch.zeros(
                (cfg.cheb_order, dim), dtype=torch.float32, device=device, requires_grad=True
            )
    if cfg.func_mode in ("cheb_gated", "cheb_residual_gated"):
        for name in ("ml", "pk", "fr"):
            params[f"C_gate_{name}"] = torch.zeros(
                (cfg.cheb_order, dim), dtype=torch.float32, device=device, requires_grad=True
            )

    func_params = [v for k, v in params.items() if k != "relation"]
    opt = torch.optim.Adam(
        [{"params": [e, r], "lr": cfg.lr}, {"params": func_params, "lr": cfg.func_lr}]
    )

    rec_triples = base.old_rec_triples
    main_triples = np.vstack([rec_triples, base.state_triples])
    th, tt, main_w = _build_truth_and_weights(main_triples)
    rec_rows = np.arange(len(rec_triples))
    state_rows = np.arange(len(rec_triples), len(main_triples))
    is_state_np = np.zeros(len(main_triples), dtype=bool)
    is_state_np[len(rec_triples):] = True

    values_np, family_np = state_value_table(assets)
    state_values = np.zeros(len(main_triples), dtype=np.float32)
    state_family = np.zeros(len(main_triples), dtype=np.int64)
    state_values[len(rec_triples):] = values_np
    state_family[len(rec_triples):] = family_np

    struct_triples = np.vstack([base.covers_triples, base.prereq_triples])
    sth, stt, struct_w = _build_truth_and_weights(struct_triples)
    struct_w[: len(base.covers_triples)] *= (1.0 + base.covers_weights * 2.0)

    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_local_t = torch.tensor(base.ex_local, dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content, dtype=torch.float32, device=device)
    ml_cont_train_t = torch.tensor(base.train_mastery, dtype=torch.float32, device=device)
    pk_cont_train_t = torch.tensor(base.train_demand, dtype=torch.float32, device=device)
    frkc_cont_train_t = torch.tensor(assets.train_frkc_cont, dtype=torch.float32, device=device)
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

    base_losses, align_losses, struct_losses, gate_penalties, res_penalties = [], [], [], [], []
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
        loss_base, _ = func_transe_loss(
            e, r, params,
            torch.tensor(h, dtype=torch.long, device=device),
            torch.tensor(rel, dtype=torch.long, device=device),
            torch.tensor(t, dtype=torch.long, device=device),
            torch.tensor(neg, dtype=torch.long, device=device),
            torch.tensor(main_w[row], dtype=torch.float32, device=device),
            mode,
            torch.tensor(ok, dtype=torch.bool, device=device),
            torch.tensor(is_state_np[row], dtype=torch.bool, device=device),
            torch.tensor(state_values[row], dtype=torch.float32, device=device),
            torch.tensor(state_family[row], dtype=torch.long, device=device),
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
        zero_state = torch.zeros(n_struct, dtype=torch.bool, device=device)
        loss_struct, _ = func_transe_loss(
            e, r, params,
            torch.tensor(sh, dtype=torch.long, device=device),
            torch.tensor(sr, dtype=torch.long, device=device),
            torch.tensor(st, dtype=torch.long, device=device),
            torch.tensor(s_neg, dtype=torch.long, device=device),
            torch.tensor(struct_w[s_idx], dtype=torch.float32, device=device),
            s_mode,
            torch.tensor(s_ok, dtype=torch.bool, device=device),
            zero_state,
            torch.zeros(n_struct, dtype=torch.float32, device=device),
            torch.zeros(n_struct, dtype=torch.long, device=device),
            cfg,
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
            rec_vec = _tail_rel(r, base.rel_rec, cfg)
            kc_e = e[kc_local_t]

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
                    ml_vec = _branch_vector(kc_e, ml_train_t[uu], ml_cont_train_t[uu], 0, params, r, cfg) + rec_vec
                    pk_vec = _branch_vector(kc_e, pk_train_t[uu], pk_cont_train_t[uu], 1, params, r, cfg) + rec_vec
                    fr_vec = _branch_vector(kc_e, frkc_train_t[uu], frkc_cont_train_t[uu], 2, params, r, cfg) + rec_vec
                    hop_vec = None
                    if cfg.prereq_hop_weight > 0 and bool(has_parents_t.any()):
                        hop_vec = _parent_mean(ml_vec, p_mat_t, p_mask_t) + _tail_rel(r, base.rel_prereq, cfg)
                    tot, _ = _score_pairs(
                        e[ex_local_t[flat[sl]]], item_w_t[flat[sl]],
                        ml_vec, pk_vec, fr_vec, hop_vec, has_parents_t, cfg,
                    )
                    outs.append(tot)
                return torch.cat(outs).reshape(item_ids_t.shape)

            s_pos = batch_query_score(pos_item_t)
            s_neg = batch_query_score(neg_item_t)
            loss_align = F.softplus((s_neg - s_pos[:, None]) / cfg.align_temp).mean()
            total_loss = total_loss + cfg.align_weight * loss_align
            align_losses.append(float(loss_align.detach().cpu()))

        if cfg.func_mode in ("cheb_gated", "cheb_residual_gated") and cfg.gate_reg > 0:
            penalty = sum(params[f"C_gate_{n}"].pow(2).mean() for n in ("ml", "pk", "fr"))
            total_loss = total_loss + cfg.gate_reg * penalty / 3.0
            gate_penalties.append(float(penalty.detach().cpu()))

        if cfg.func_mode == "cheb_residual_gated" and cfg.res_reg > 0:
            res_pen = sum(params[f"C_res_{n}"].pow(2).mean() for n in ("ml", "pk", "fr")) / 3.0
            total_loss = total_loss + cfg.res_reg * res_pen
            res_penalties.append(float(res_pen.detach().cpu()))

        total_loss.backward()
        opt.step()

    e_np = e.detach().cpu().numpy()
    r_np = r.detach().cpu().numpy()
    for k, v in params.items():
        if not bool(torch.isfinite(v).all()):
            raise RuntimeError(f"Non-finite functional parameter {k} in arm {cfg.name}")
    if not (np.isfinite(e_np).all() and np.isfinite(r_np).all()):
        raise RuntimeError(f"Non-finite weights in arm {cfg.name}")

    ckpt = {"entity": e_np, "relation": r_np}
    ckpt.update({k: v.detach().cpu().numpy() for k, v in params.items()})

    family_values = [
        np.asarray(base.train_mastery, dtype=np.float32).ravel(),
        np.asarray(base.train_demand, dtype=np.float32).ravel(),
        np.asarray(base.train_efr, dtype=np.float32).ravel(),
    ]
    beta_norm_init: Dict[str, Dict[str, float]] = {}
    if cfg.func_mode != "cheb_residual_gated":
        grid = torch.linspace(0.0, 1.0, 101)
        dense_grid = torch.cat([torch.linspace(0.0, 0.02, 41), torch.linspace(0.02, 1.0, 100)[1:]])
        for family, name in enumerate(("ml", "pk", "fr")):
            c_mat = torch.tensor(coeffs[name], dtype=torch.float32)
            basis = chebyshev_basis(grid, cfg.cheb_order, _family_warp(family, cfg))
            norms = (basis @ c_mat).norm(dim=1)
            dense_norms = (chebyshev_basis(dense_grid, cfg.cheb_order, _family_warp(family, cfg)) @ c_mat).norm(dim=1)
            beta_norm_init[name] = {
                "beta_norm_max": float(norms.max()),
                "beta_norm_dense_max": float(dense_norms.max()),
                "beta_norm_v0": float(norms[0]),
            }
    meta = {
        "name": cfg.name,
        "seed": seed,
        "func_mode": cfg.func_mode,
        "cheb_order": cfg.cheb_order,
        "n_state_params": _n_state_params(cfg, dim),
        "n_lookup_params": N_STATE_BINS * dim if cfg.func_mode == "cheb_residual_gated" else 0,
        "gamma_rms": _gamma_rms(params, cfg, family_values),
        "cheb_init_wls_cos": cos_init,
        "beta_norm_init": beta_norm_init,
        "train_seconds": round(time.monotonic() - started, 3),
        "mean_base_loss": float(np.mean(base_losses)),
        "mean_align_loss": float(np.mean(align_losses)) if align_losses else None,
        "mean_struct_loss": float(np.mean(struct_losses)) if struct_losses else None,
        "mean_gate_penalty": float(np.mean(gate_penalties)) if gate_penalties else None,
        "mean_res_penalty": float(np.mean(res_penalties)) if res_penalties else None,
        "sobolev_weights": [float(w) for w in cfg.sobolev_weights],
        "res_reg": float(cfg.res_reg),
        "device": str(device),
    }
    return ckpt, meta


def _n_state_params(cfg: CogFuncConfig, dim: int) -> int:
    """Continuous state parameters actually learned by the mode."""
    if cfg.func_mode == "cheb_pure":
        return 3 * cfg.cheb_order * dim
    if cfg.func_mode in ("cheb_gated",):
        return 6 * cfg.cheb_order * dim
    if cfg.func_mode == "cheb_residual_gated":
        return 6 * cfg.cheb_order * dim
    return N_STATE_BINS * dim


def train_cogfunc_gpu(assets: ABAssets, seed: int, cfg: CogFuncConfig) -> Tuple[dict, dict]:
    """Train one CogFunc arm; returns ``(checkpoint, meta)``."""
    if cfg.func_mode == "discrete":
        e_np, r_np, meta = train_arm_gpu(assets.base, seed, core_arm_config(cfg))
        ckpt = {"entity": e_np, "relation": r_np}
        meta.update({
            "func_mode": "discrete",
            "n_state_params": N_STATE_BINS * int(e_np.shape[1]),
            "n_lookup_params": N_STATE_BINS * int(e_np.shape[1]),
            "gamma_rms": 0.0,
            "cheb_init_wls_cos": {"ml": 0.0, "pk": 0.0, "fr": 0.0},
        })
        return ckpt, meta
    return _train_func_gpu(assets, seed, cfg)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _load_func_params(ckpt: dict, cfg: CogFuncConfig, device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        k: torch.tensor(v, dtype=torch.float32, device=device)
        for k, v in ckpt.items() if k.startswith("C_")
    }


@torch.no_grad()
def evaluate_cogfunc_valid_gpu(
    assets: ABAssets, ckpt: dict, pool: np.ndarray, cfg: CogFuncConfig
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Score the 92 validation students on ``pool`` and audit IN_Q / OUT_Q."""
    if cfg.func_mode == "discrete":
        return evaluate_valid_scores_gpu(
            assets.base, ckpt["entity"], ckpt["relation"], pool, core_arm_config(cfg)
        )

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    base = assets.base
    e = torch.tensor(ckpt["entity"], dtype=torch.float32, device=device)
    r = torch.tensor(ckpt["relation"], dtype=torch.float32, device=device)
    params = _load_func_params(ckpt, cfg, device)

    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_local_t = torch.tensor(base.ex_local[pool], dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content[pool], dtype=torch.float32, device=device)
    ml_ids_t = torch.tensor(base.ml_valid, dtype=torch.long, device=device)
    pk_ids_t = torch.tensor(base.pk_valid, dtype=torch.long, device=device)
    frkc_ids_t = torch.tensor(base.frkc_valid, dtype=torch.long, device=device)
    ml_cont_t = torch.tensor(base.valid_mastery, dtype=torch.float32, device=device)
    pk_cont_t = torch.tensor(base.valid_demand, dtype=torch.float32, device=device)
    frkc_cont_t = torch.tensor(assets.valid_frkc_cont, dtype=torch.float32, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    p_mat_t = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32, device=device)

    scores_t = score_items_cogfunc_torch(
        e, r, params, kc_local_t, ex_local_t, item_w_t, ml_ids_t, pk_ids_t, frkc_ids_t,
        ml_cont_t, pk_cont_t, frkc_cont_t, base.rel_rec, base.rel_prereq, cfg, p_mat_t, p_mask_t,
    )
    scores = scores_t.cpu().numpy().astype(np.float64)

    rows = []
    for u in range(len(base.valid_uids)):
        sm = per_kc_scores_for_user(
            e, r, params, kc_local_t, ml_ids_t[u], ml_cont_t[u], ex_local_t, base.rel_rec, cfg
        )
        rows.append(in_q_attribution_metrics(e[ex_local_t], sm, scores_t[u], item_w_t))
    return scores, mean_attribution(rows)
