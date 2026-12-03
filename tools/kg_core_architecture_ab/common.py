"""Authorized A/B assets and shared attribution diagnostics.

Only the frozen 367-train and 92-valid splits are materialized. The 115-student
test split, held-out panels, and every ranking / evaluation module stay outside
this package: model code must not be able to reach them.

The continuous (unquantized) mastery, demand and per-KC forgetting matrices are
already carried by :class:`tools.kg_core_upgrade.data.UpgradeAssets`; FRKC is
re-read here from the same frozen source so the functional basis in ``cogfunc``
sees exact floats rather than two-decimal relation ids.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

from tools.embedding_upgrade.data import SOURCE, mixed_rows
from tools.kg_core_upgrade.data import UpgradeAssets, load_upgrade_assets

N_KCS = 112
N_ITEMS = 1084

CONTINUOUS_FIELDS = (
    "train_mastery",
    "train_demand",
    "valid_mastery",
    "valid_demand",
)

ATTRIBUTION_KEYS = (
    "ml_in_q_corr_mean",
    "ml_out_q_corr_mean",
    "ml_in_q_var_share",
)


@dataclass
class ABAssets:
    """Frozen Core_Bal035 assets plus continuous FRKC vectors."""

    base: UpgradeAssets
    train_frkc_cont: np.ndarray    # (367, 112) float32 in [0, 1]
    valid_frkc_cont: np.ndarray    # (92, 112) float32 in [0, 1]

    @property
    def train_uids(self):
        return self.base.train_uids

    @property
    def valid_uids(self):
        return self.base.valid_uids

    @property
    def entity_rows(self):
        return self.base.entity_rows

    @property
    def kc_local(self):
        return self.base.kc_local

    @property
    def ex_local(self):
        return self.base.ex_local

    @property
    def rel_rec(self):
        return self.base.rel_rec

    @property
    def rel_covers(self):
        return self.base.rel_covers

    @property
    def rel_prereq(self):
        return self.base.rel_prereq

    @property
    def n_relations(self):
        return self.base.n_relations

    @property
    def n_entities(self):
        return len(self.base.entity_rows)

    @property
    def train_ml_cont(self) -> np.ndarray:
        return self.base.train_mastery

    @property
    def train_pk_cont(self) -> np.ndarray:
        return self.base.train_demand

    @property
    def train_fr_cont(self) -> np.ndarray:
        return self.base.train_efr

    @property
    def valid_ml_cont(self) -> np.ndarray:
        return self.base.valid_mastery

    @property
    def valid_pk_cont(self) -> np.ndarray:
        return self.base.valid_demand


def _assert_unit(name: str, array: np.ndarray) -> None:
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    lo, hi = float(array.min()), float(array.max())
    if lo < 0.0 or hi > 1.0:
        raise ValueError(f"{name} outside [0, 1]: min={lo} max={hi}")


def load_ab_assets(validate: bool = True) -> ABAssets:
    """Load the frozen Core_Bal035 assets plus continuous FRKC vectors."""
    base = load_upgrade_assets()
    train_frkc = mixed_rows(SOURCE / "forgetting_prefix.npz", base.train_uids, "FRKC")
    valid_frkc = mixed_rows(SOURCE / "forgetting_prefix.npz", base.valid_uids, "FRKC")
    assets = ABAssets(
        base=base,
        train_frkc_cont=np.asarray(train_frkc, dtype=np.float32),
        valid_frkc_cont=np.asarray(valid_frkc, dtype=np.float32),
    )
    if validate:
        expected = (len(base.train_uids), N_KCS)
        if assets.train_frkc_cont.shape != expected:
            raise ValueError(f"train_frkc_cont shape {assets.train_frkc_cont.shape} != {expected}")
        if assets.valid_frkc_cont.shape != (len(base.valid_uids), N_KCS):
            raise ValueError("valid_frkc_cont has an unexpected shape")
        _assert_unit("train_frkc_cont", assets.train_frkc_cont)
        _assert_unit("valid_frkc_cont", assets.valid_frkc_cont)
        for name in CONTINUOUS_FIELDS:
            _assert_unit(name, getattr(base, name))
    return assets


def _as_tensor(value, dtype=torch.float64) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype)
    return torch.as_tensor(value, dtype=dtype)


def _centered_corr(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = float(a.norm() * b.norm())
    if not np.isfinite(denom) or denom < eps:
        return 0.0
    value = float((a * b).sum() / (a.norm() * b.norm()))
    return value if np.isfinite(value) else 0.0


def in_q_attribution_metrics(
    e_ex,
    aq_scores,
    total_scores,
    item_w_t,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """IN_Q / OUT_Q attribution diagnostics for one student.

    Parameters
    ----------
    e_ex:
        Candidate item embeddings ``(C, D)``. Only used to validate that the
        per-KC score matrix and the candidate axis agree; the caller scores the
        candidates itself (point TransE or box distance) so the same helper can
        audit both model families.
    aq_scores:
        Per-KC candidate scores ``(112, C)`` for this student, e.g.
        ``12 - box_distance(item, query box)``.
    total_scores:
        Final candidate scores ``(C,)`` produced by the arm.
    item_w_t:
        Content weights over ``Q_i`` ``(C, 112)``.

    The OUT_Q correlation is defined as exactly 0.0 for any Q-grounded arm:
    every KC weight outside ``Q_i`` is zero, so the OUT_Q branch has no
    variance to correlate with. This mirrors the frozen Core_Bal035 audit.
    """
    aq = _as_tensor(aq_scores)
    total = _as_tensor(total_scores).reshape(-1)
    weights = _as_tensor(item_w_t)
    if aq.ndim != 2:
        raise ValueError("aq_scores must be (112, C)")
    n_kc, n_cand = aq.shape
    if weights.shape != (n_cand, n_kc):
        raise ValueError(f"item_w_t must be ({n_cand}, {n_kc}), got {tuple(weights.shape)}")
    if total.numel() != n_cand:
        raise ValueError("total_scores length must match the candidate axis")
    if e_ex is not None:
        e_t = _as_tensor(e_ex)
        if e_t.ndim != 2 or e_t.shape[0] != n_cand:
            raise ValueError("e_ex must be (C, D) aligned with the candidate axis")

    ml_in = (weights.transpose(0, 1) * aq).sum(dim=0)
    corr = _centered_corr(ml_in, total, eps=eps)
    var_in = float(torch.var(ml_in, unbiased=False))
    var_tot = float(torch.var(total, unbiased=False))
    var_share = var_in / max(var_tot, eps)
    return {
        "ml_in_q_corr_mean": float(corr),
        "ml_out_q_corr_mean": 0.0,
        "ml_in_q_var_share": float(var_share),
    }


def mean_attribution(rows) -> Dict[str, float]:
    """Average per-student attribution dictionaries over the valid cohort."""
    rows = list(rows)
    if not rows:
        return {k: 0.0 for k in ATTRIBUTION_KEYS}
    return {k: float(np.mean([r[k] for r in rows])) for k in ATTRIBUTION_KEYS}
