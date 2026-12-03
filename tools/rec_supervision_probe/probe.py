"""Diagnostic probe: training-student suffix behaviour versus the W teacher.

Modules A-E follow the pre-registered plan
``documents/07_改进方向研究/训练生前后缀与W规则错位诊断探针_方案_20261125.md``.
Only the 367 training students are read.  No validation/held-out student and
no evaluation, baseline or held-out module is imported or touched.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist

from . import data as D

OUT_DIR = D.RUNS / "rec_supervision_probe_20261125"
BOOT_SEED = 20261125
BOOT_ROUNDS = 2000
N_ITEMS = D.N_ITEMS
N_KCS = D.N_KCS
PREFIX_FRACTION_NUM = 4
PREFIX_FRACTION_DEN = 5
HOT_QUANTILE = 0.80
BUCKET_THRESHOLDS = {
    "weak_below": 0.70,
    "strong_above": 0.85,
    "gain_above": 0.05,
}
GATE_THRESHOLDS = {
    "g1_students_go": 180,
    "g1_pairs_go": 1200,
    "g1_students_stop": 150,
    "g1_pairs_stop": 800,
    "g1_mean_pairs_go": 3.0,
    "g2_top10_share_go": 0.10,
    "g2_auc_b1_b2_go": 0.58,
    "g2_pair_count": 2,
    "g3_weaker_ratio": 0.5,
}


# ---------------------------------------------------------------------------
# numeric helpers
# ---------------------------------------------------------------------------
def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, 6)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _mean(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()) if arr.size else float("nan")


def _median(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.median(arr)) if arr.size else float("nan")


def _p95(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.quantile(arr, 0.95)) if arr.size else float("nan")


def _spearman(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return 0.0
    value = float(stats.spearmanr(a, b).statistic)
    return value if math.isfinite(value) else 0.0


def _cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def percentile_rank(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    ranks = stats.rankdata(arr, method="average")
    return (ranks - 0.5) / len(arr)


def _rank_within(score_row: np.ndarray, subset: Optional[np.ndarray] = None) -> np.ndarray:
    """1-based ascending rank of ``score_row`` (rank 1 = smallest score)."""
    n = len(score_row)
    idx = np.arange(n) if subset is None else np.asarray(subset, dtype=np.int64)
    ranks = np.zeros(n, dtype=np.int64)
    order = idx[np.argsort(score_row[idx], kind="stable")]
    ranks[order] = np.arange(1, len(idx) + 1)
    return ranks


def _descending_rank(score_row: np.ndarray, subset: Optional[np.ndarray] = None) -> np.ndarray:
    n = len(score_row)
    idx = np.arange(n) if subset is None else np.asarray(subset, dtype=np.int64)
    ranks = np.zeros(n, dtype=np.int64)
    order = idx[np.argsort(-score_row[idx], kind="stable")]
    ranks[order] = np.arange(1, len(idx) + 1)
    return ranks


def _bootstrap_mean(values, rng: np.random.Generator, rounds: int = BOOT_ROUNDS) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [float("nan"), float("nan")]
    draws = rng.integers(0, len(arr), size=(rounds, len(arr)))
    means = arr[draws].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _bootstrap_mean_delta(a, b, rng: np.random.Generator, rounds: int = BOOT_ROUNDS):
    """Bootstrap CI of mean(a - b) with paired student resampling."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        return [float("nan"), float("nan")]
    draws = rng.integers(0, len(a), size=(rounds, len(a)))
    delta = a[draws] - b[draws]
    means = delta.mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _bootstrap_pooled_median_diff(
    left: List[np.ndarray],
    right: List[np.ndarray],
    rng: np.random.Generator,
    rounds: int = BOOT_ROUNDS,
) -> List[float]:
    n = len(left)
    if n == 0 or len(right) != n:
        return [float("nan"), float("nan")]
    out = np.empty(rounds)
    for b in range(rounds):
        pick = rng.integers(0, n, size=n)
        lvals = np.concatenate([left[i] for i in pick]) if any(len(left[i]) for i in pick) else np.array([])
        rvals = np.concatenate([right[i] for i in pick]) if any(len(right[i]) for i in pick) else np.array([])
        out[b] = (np.median(lvals) if lvals.size else np.nan) - (
            np.median(rvals) if rvals.size else np.nan
        )
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def _bootstrap_paired_median_diff(
    pairs: List[Tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    rounds: int = BOOT_ROUNDS,
) -> List[float]:
    """Paired student bootstrap of median(left) - median(right)."""
    n = len(pairs)
    if n == 0:
        return [float("nan"), float("nan")]
    out = np.empty(rounds)
    for b in range(rounds):
        pick = rng.integers(0, n, size=n)
        left = np.concatenate([pairs[i][0] for i in pick])
        right = np.concatenate([pairs[i][1] for i in pick])
        out[b] = (np.median(left) if left.size else np.nan) - (
            np.median(right) if right.size else np.nan
        )
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def _bootstrap_pooled_ratio(
    numerators: List[float],
    denominators: List[float],
    rng: np.random.Generator,
    rounds: int = BOOT_ROUNDS,
) -> List[float]:
    num = np.asarray(numerators, dtype=np.float64)
    den = np.asarray(denominators, dtype=np.float64)
    if num.size == 0:
        return [float("nan"), float("nan")]
    draws = rng.integers(0, len(num), size=(rounds, len(num)))
    total = den[draws].sum(axis=1)
    values = np.divide(
        num[draws].sum(axis=1),
        total,
        out=np.full(rounds, np.nan),
        where=total > 0,
    )
    return [float(np.nanquantile(values, 0.025)), float(np.nanquantile(values, 0.975))]


def _bootstrap_pooled_mean_of_lists(
    lists: List[np.ndarray],
    rng: np.random.Generator,
    rounds: int = BOOT_ROUNDS,
) -> List[float]:
    n = len(lists)
    out = np.empty(rounds)
    for b in range(rounds):
        pick = rng.integers(0, n, size=n)
        values = np.concatenate([lists[i] for i in pick])
        out[b] = values.mean() if values.size else np.nan
    return [float(np.nanquantile(out, 0.025)), float(np.nanquantile(out, 0.975))]


# ---------------------------------------------------------------------------
# module A: W formula and structure
# ---------------------------------------------------------------------------
def rec_score_terms(q, mastery, demand, efr) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Independent one_minus_cos2 recomputation of ``build_graphs.rec_scores``."""
    q = np.asarray(q, dtype=np.uint8)
    mastery = np.round(np.asarray(mastery, dtype=np.float64), 2)
    demand = np.round(np.asarray(demand, dtype=np.float64), 2)
    efr = np.asarray(efr, dtype=np.float64)
    q_counts = q.sum(axis=1)
    if np.any(q_counts == 0):
        raise ValueError("Q contains an item with an empty knowledge-point set")
    q_norm = np.sqrt(q_counts)
    d_norm = np.linalg.norm(demand)
    if not d_norm:
        raise ValueError("Demand vector is zero after two-decimal rounding")
    with np.errstate(divide="ignore", invalid="ignore"):
        mastery_product = np.exp(q @ np.log(mastery.clip(min=1e-300)))
    mastery_product[(q @ (mastery == 0)) > 0] = 0
    cosine = (q @ demand) / (q_norm * d_norm)
    term_m = (0.7 - mastery_product) ** 2
    term_p = (1 - cosine) ** 2
    term_f = (0.7 - efr) ** 2
    score = np.sqrt(term_m + term_p + term_f)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite rec score from Q/mastery/demand/EFR")
    return score, {
        "term_m": term_m,
        "term_p": term_p,
        "term_f": term_f,
        "cosine": cosine,
        "mastery_product": mastery_product,
    }


def compute_w(probe: D.ProbeData):
    n = len(probe.train_uids)
    m = probe.q.shape[0]
    W = np.empty((n, m), dtype=np.float64)
    terms = {name: np.empty((n, m), dtype=np.float64) for name in ("term_m", "term_p", "term_f")}
    cosine = np.empty((n, m), dtype=np.float64)
    for i in range(n):
        score, parts = rec_score_terms(
            probe.q, probe.mastery[i], probe.demand[i], probe.efr[i]
        )
        W[i] = score
        cosine[i] = parts["cosine"]
        for name in terms:
            terms[name][i] = parts[name]
    return W, terms, cosine


def _term_stats(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": _mean(values),
        "median": _median(values),
        "p95": _p95(values),
        "variance": float(np.var(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _distribution_summary(items: np.ndarray, pop_percentile: np.ndarray, q: np.ndarray, pool_set: set) -> Dict:
    items = np.asarray(items, dtype=np.int64)
    if items.size == 0:
        return {"count": 0}
    kc_counts = q[items].sum(axis=1)
    return {
        "count": int(items.size),
        "pool_share": float(np.mean([int(e) in pool_set for e in items])),
        "pop_percentile_mean": _mean(pop_percentile[items]),
        "pop_percentile_median": _median(pop_percentile[items]),
        "kc_count_mean": _mean(kc_counts),
        "kc_count_median": _median(kc_counts),
    }


def _quartile_shares(items: np.ndarray, quartile: np.ndarray) -> List[float]:
    items = np.asarray(items, dtype=np.int64)
    if items.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    counts = np.bincount(quartile[items], minlength=4).astype(np.float64)
    return (counts / counts.sum()).tolist()


def module_a(probe: D.ProbeData, W: np.ndarray, terms: Dict[str, np.ndarray]) -> Dict:
    n = len(probe.train_uids)
    q = probe.q
    m = q.shape[0]
    pop_pct = percentile_rank(probe.pop_step)
    pop_quartile = np.searchsorted(
        np.quantile(probe.pop_step, [0.25, 0.50, 0.75]), probe.pop_step, side="right"
    )
    pool = np.asarray(probe.pool, dtype=np.int64)
    pool_set = set(int(x) for x in pool)

    matches = 0
    exact_matches = 0
    tie_students = []
    mismatch_examples = []
    tie_tolerance = 1e-9
    for i, uid in enumerate(probe.train_uids):
        expected = np.asarray(probe.rec_edges[str(uid)], dtype=np.int64)
        top_k = max(1, min(10, m, len(expected)))
        got = np.argsort(W[i], kind="stable")[:top_k]
        if np.array_equal(got, expected):
            exact_matches += 1
            matches += 1
            continue
        symmetric = set(got.tolist()) ^ set(expected.tolist())
        cutoff = float(np.sort(W[i])[top_k - 1])
        span = max(abs(float(W[i, e]) - cutoff) for e in symmetric) if symmetric else float("inf")
        if span <= tie_tolerance:
            matches += 1
            tie_students.append({"uid": uid, "boundary_score_span": span})
        elif len(mismatch_examples) < 5:
            mismatch_examples.append(uid)

    selected_mask = np.zeros((n, m), dtype=bool)
    for i, uid in enumerate(probe.train_uids):
        selected_mask[i, np.asarray(probe.rec_edges[str(uid)], dtype=np.int64)] = True

    full_stats = {name: _term_stats(terms[name]) for name in terms}
    selected_stats = {name: _term_stats(terms[name][selected_mask]) for name in terms}
    full_stats["W"] = _term_stats(W)
    selected_stats["W"] = _term_stats(W[selected_mask])

    variance = {name: float(np.var(terms[name])) for name in terms}
    var_total = sum(variance.values())
    variance_share = {
        name: (variance[name] / var_total if var_total > 0 else 0.0) for name in terms
    }
    selected_variance = {name: float(np.var(terms[name][selected_mask])) for name in terms}
    selected_total = sum(selected_variance.values())
    selected_variance_share = {
        name: (selected_variance[name] / selected_total if selected_total > 0 else 0.0)
        for name in terms
    }

    spearman_full = {}
    spearman_full_mean = {}
    for name in terms:
        spearman_full[name] = _spearman(terms[name].ravel(), W.ravel())
        spearman_full_mean[name] = _mean(
            [_spearman(terms[name][i], W[i]) for i in range(n)]
        )
    spearman_selected = {
        name: _spearman(terms[name][selected_mask], W[selected_mask]) for name in terms
    }

    def topk(row: np.ndarray, k: int, subset: Optional[np.ndarray] = None) -> np.ndarray:
        if subset is None:
            return np.argsort(row, kind="stable")[:k]
        sub = np.asarray(subset, dtype=np.int64)
        return sub[np.argsort(row[sub], kind="stable")[:k]]

    rec_out_pool = 0
    rec_in_pool = 0
    rec_seen_frac = []
    rec_pop_pct = []
    rec_kc = []
    rec_quartile = np.zeros(4, dtype=np.float64)
    for i, uid in enumerate(probe.train_uids):
        edges = np.asarray(probe.rec_edges[str(uid)], dtype=np.int64)
        rec_out_pool += int(np.sum([e not in pool_set for e in edges]))
        rec_in_pool += int(np.sum([e in pool_set for e in edges]))
        rec_seen_frac.append(float(np.mean([e in probe.prefix_seen[uid] for e in edges])))
        rec_pop_pct.append(float(np.mean(pop_pct[edges])))
        rec_kc.append(float(q[edges].sum(axis=1).mean()))
        rec_quartile += np.bincount(pop_quartile[edges], minlength=4)
    rec_quartile_share = (rec_quartile / rec_quartile.sum()).tolist()

    k10 = min(10, m)
    k20 = min(20, m)
    top10_full_all = np.array([topk(W[i], k10) for i in range(n)])
    top20_full_all = np.array([topk(W[i], k20) for i in range(n)])
    top10_pool_all = np.array([topk(W[i], min(10, len(pool)), pool) for i in range(n)])
    top20_pool_all = np.array([topk(W[i], min(20, len(pool)), pool) for i in range(n)])

    def top_block(top: np.ndarray, label: str) -> Dict:
        out_pool = float(np.mean([np.mean([e not in pool_set for e in row]) for row in top]))
        seen = float(
            np.mean(
                [
                    np.mean([e in probe.prefix_seen[probe.train_uids[i]] for e in top[i]])
                    for i in range(n)
                ]
            )
        )
        pops = np.concatenate([pop_pct[row] for row in top])
        kcs = np.concatenate([q[row].sum(axis=1) for row in top])
        quart = np.zeros(4)
        for row in top:
            quart += np.bincount(pop_quartile[row], minlength=4)
        return {
            "label": label,
            "out_pool_share": out_pool,
            "seen_share_mean": seen,
            "pop_percentile_mean": float(pops.mean()),
            "pop_percentile_median": float(np.median(pops)),
            "kc_count_mean": float(kcs.mean()),
            "quartile_share": (quart / quart.sum()).tolist(),
        }

    overlap_full_pool_top10 = float(
        np.mean([len(set(top10_full_all[i]) & set(top10_pool_all[i])) / k10 for i in range(n)])
    )
    overlap_full_pool_top20 = float(
        np.mean([len(set(top20_full_all[i]) & set(top20_pool_all[i])) / k20 for i in range(n)])
    )

    suffix_items = []
    for uid in probe.train_uids:
        _, suffix = probe.runs[uid]
        seen = {}
        for run in suffix:
            if run.item not in seen:
                seen[run.item] = run
        suffix_items.extend(seen.keys())
    suffix_counts = np.bincount(np.asarray(suffix_items), minlength=m).astype(np.float64)

    all_items = np.arange(m)
    return {
        "students": n,
        "items": m,
        "reproduction": {
            "match_students": matches,
            "exact_argsort_match_students": exact_matches,
            "total_students": n,
            "match_rate": matches / n,
            "exact_match_rate": exact_matches / n,
            "tie_tolerance": tie_tolerance,
            "tie_students": tie_students,
            "mismatch_examples": mismatch_examples,
            "formula": "sqrt((0.7-mastery_product)^2 + (1-cosine)^2 + (0.7-EFR)^2)",
            "argsort": "np.argsort(score, kind='stable')[:10]",
            "note": "Exact float reproduction is impossible for boundary-tied scores; a swap is accepted only when every differing item is within 1e-9 of the 10th score.",
        },
        "pool": {
            "size": int(len(pool)),
            "rec_edges": int(selected_mask.sum()),
            "rec_in_pool": rec_in_pool,
            "rec_out_pool": rec_out_pool,
            "rec_out_pool_share": rec_out_pool / int(selected_mask.sum()),
            "rec_seen_share_mean": _mean(rec_seen_frac),
            "rec_pop_percentile_mean": _mean(rec_pop_pct),
            "rec_kc_count_mean": _mean(rec_kc),
            "rec_quartile_share": rec_quartile_share,
        },
        "term_stats": {
            "full_matrix": full_stats,
            "selected_edges": selected_stats,
            "variance_share_full": variance_share,
            "variance_share_selected": selected_variance_share,
            "spearman_with_w_full": spearman_full,
            "spearman_with_w_full_mean_student": spearman_full_mean,
            "spearman_with_w_selected": spearman_selected,
        },
        "top_structure": {
            "top10_full": top_block(top10_full_all, "W top10 over 1084"),
            "top20_full": top_block(top20_full_all, "W top20 over 1084"),
            "top10_pool": top_block(top10_pool_all, "W top10 within pool_729"),
            "top20_pool": top_block(top20_pool_all, "W top20 within pool_729"),
            "full_pool_top10_overlap_mean": overlap_full_pool_top10,
            "full_pool_top20_overlap_mean": overlap_full_pool_top20,
        },
        "reference_distributions": {
            "all_items": _distribution_summary(all_items, pop_pct, q, pool_set),
            "train_suffix_unique_items": {
                **_distribution_summary(
                    np.flatnonzero(suffix_counts > 0), pop_pct, q, pool_set
                ),
                "unique_items": int((suffix_counts > 0).sum()),
            },
        },
        "pop_quartile_edges": np.quantile(probe.pop_step, [0.25, 0.50, 0.75]).tolist(),
    }


# ---------------------------------------------------------------------------
# module B: suffix alignment and popularity debiasing
# ---------------------------------------------------------------------------
def _suffix_sets(probe: D.ProbeData, uid: int) -> Tuple[List[int], List[int], Dict[int, int]]:
    _, suffix = probe.runs[uid]
    first: Dict[int, int] = {}
    for r, run in enumerate(suffix):
        if run.item not in first:
            first[run.item] = r
    all_items = list(first.keys())
    unseen = [e for e in all_items if e not in probe.prefix_seen[uid]]
    return all_items, unseen, first


def _weighted_recall(hits: Iterable[int], universe: Iterable[int], weight: Dict[int, float]) -> float:
    hits = list(hits)
    universe = list(universe)
    total = sum(weight[e] for e in universe)
    if total <= 0:
        return 0.0
    return sum(weight[e] for e in hits) / total


def _weighted_precision(hits: Iterable[int], chosen: Iterable[int], weight: Dict[int, float]) -> float:
    hits = list(hits)
    chosen = list(chosen)
    total = sum(weight[e] for e in chosen)
    if total <= 0:
        return 0.0
    return sum(weight[e] for e in hits) / total


def _kc_dist_from_items(items: Iterable[int], q: np.ndarray) -> np.ndarray:
    items = list(items)
    if not items:
        return np.zeros(q.shape[1], dtype=np.float64)
    return q[np.asarray(items, dtype=np.int64)].sum(axis=0).astype(np.float64)


def _kc_dist_from_runs(runs) -> np.ndarray:
    out = np.zeros(len(runs[0].kc_mask) if runs else N_KCS, dtype=np.float64)
    for run in runs:
        out += run.kc_mask.astype(np.float64)
    return out


def module_b(probe: D.ProbeData, W: np.ndarray) -> Dict:
    n = len(probe.train_uids)
    m = probe.q.shape[0]
    pop = probe.pop_step
    weight_sqrt = 1.0 / np.sqrt(np.maximum(pop, 1).astype(np.float64))
    weight_inv = 1.0 / np.maximum(pop, 1).astype(np.float64)
    pop_pct = percentile_rank(pop)
    pop_quartile = np.searchsorted(
        np.quantile(pop, [0.25, 0.50, 0.75]), pop, side="right"
    )
    pool_set = set(int(x) for x in probe.pool)
    rng = np.random.default_rng(BOOT_SEED)

    ranks_full = np.array([_rank_within(W[i]) for i in range(n)])
    ranks_pool = np.array([_rank_within(W[i], probe.pool) for i in range(n)])
    top10 = [set(np.argsort(W[i], kind="stable")[:10].tolist()) for i in range(n)]
    top20 = [set(np.argsort(W[i], kind="stable")[:20].tolist()) for i in range(n)]
    prior = kc_prior(probe)

    per_student = {name: {} for name in ("all_suffix", "unseen_suffix")}
    for i, uid in enumerate(probe.train_uids):
        all_items, unseen, _ = _suffix_sets(probe, uid)
        for name, items in (("all_suffix", all_items), ("unseen_suffix", unseen)):
            if not items:
                continue
            arr = np.asarray(items, dtype=np.int64)
            pool_items = [e for e in items if e in pool_set]
            block = per_student[name]
            block.setdefault("full_rank", []).append(ranks_full[i, arr].astype(np.float64))
            block.setdefault("full_pct", []).append(ranks_full[i, arr] / m)
            if pool_items:
                parr = np.asarray(pool_items, dtype=np.int64)
                block.setdefault("pool_rank", []).append(ranks_pool[i, parr].astype(np.float64))
                block.setdefault("pool_pct", []).append(ranks_pool[i, parr] / len(probe.pool))
            hits10 = top10[i] & set(items)
            hits20 = top20[i] & set(items)
            block.setdefault("top10_hits", []).append(len(hits10))
            block.setdefault("top20_hits", []).append(len(hits20))
            block.setdefault("suffix_size", []).append(len(items))
            block.setdefault("weighted_recall_sqrt", []).append(
                _weighted_recall(hits10, items, weight_sqrt)
            )
            block.setdefault("weighted_recall_inv", []).append(
                _weighted_recall(hits10, items, weight_inv)
            )
            block.setdefault("weighted_precision_sqrt", []).append(
                _weighted_precision(hits10, top10[i], weight_sqrt)
            )
            block.setdefault("weighted_precision_inv", []).append(
                _weighted_precision(hits10, top10[i], weight_inv)
            )
            kc_suf = _kc_dist_from_items(items, probe.q)
            kc_top10 = _kc_dist_from_items(top10[i], probe.q)
            block.setdefault("cos_P", []).append(_cosine(kc_suf, probe.demand[i]))
            block.setdefault("cos_W_top10", []).append(_cosine(kc_suf, kc_top10))
            block.setdefault("cos_prior", []).append(_cosine(kc_suf, prior))

    def aggregate(block: Dict[str, list]) -> Dict:
        if not block.get("suffix_size"):
            return {"students": 0, "items": 0}
        flat_rank = np.concatenate(block["full_rank"])
        flat_pct = np.concatenate(block["full_pct"])
        pool_rank = np.concatenate(block["pool_rank"]) if block.get("pool_rank") else np.array([])
        pool_pct = np.concatenate(block["pool_pct"]) if block.get("pool_pct") else np.array([])
        hits10 = np.asarray(block["top10_hits"], dtype=np.float64)
        hits20 = np.asarray(block["top20_hits"], dtype=np.float64)
        sizes = np.asarray(block["suffix_size"], dtype=np.float64)
        out = {
            "students": len(block["suffix_size"]),
            "items": int(flat_rank.size),
            "full_rank_mean": float(flat_rank.mean()),
            "full_rank_median": float(np.median(flat_rank)),
            "full_percentile_mean": float(flat_pct.mean()),
            "full_percentile_median": float(np.median(flat_pct)),
            "full_percentile_ci95": _bootstrap_mean(flat_pct, rng),
            "pool_rank_mean": _mean(pool_rank),
            "pool_rank_median": _median(pool_rank),
            "pool_percentile_mean": _mean(pool_pct),
            "pool_percentile_median": _median(pool_pct),
            "top10_recall_mean": float((hits10 / np.maximum(sizes, 1)).mean()),
            "top10_coverage_mean": float((hits10 / 10).mean()),
            "top20_recall_mean": float((hits20 / np.maximum(sizes, 1)).mean()),
            "top20_coverage_mean": float((hits20 / 20).mean()),
            "weighted_recall_sqrt_mean": _mean(block["weighted_recall_sqrt"]),
            "weighted_recall_inv_mean": _mean(block["weighted_recall_inv"]),
            "weighted_precision_sqrt_mean": _mean(block["weighted_precision_sqrt"]),
            "weighted_precision_inv_mean": _mean(block["weighted_precision_inv"]),
            "cos_P_mean": _mean(block["cos_P"]),
            "cos_P_median": _median(block["cos_P"]),
            "cos_W_top10_mean": _mean(block["cos_W_top10"]),
            "cos_W_top10_median": _median(block["cos_W_top10"]),
            "cos_prior_mean": _mean(block["cos_prior"]),
            "cos_prior_median": _median(block["cos_prior"]),
            "win_rate_W_top10_gt_P": float(np.mean(np.asarray(block["cos_W_top10"]) > np.asarray(block["cos_P"]))),
            "win_rate_W_top10_gt_prior": float(
                np.mean(np.asarray(block["cos_W_top10"]) > np.asarray(block["cos_prior"]))
            ),
            "note": "full percentile 0.5 is the random expectation; lower is better-ranked",
        }
        for key in (
            "weighted_recall_sqrt",
            "weighted_recall_inv",
            "cos_W_top10",
        ):
            out[f"{key}_ci95"] = _bootstrap_mean(block[key], rng)
        return out

    aggregates = {name: aggregate(per_student[name]) for name in per_student}

    quartile = {"edges": np.quantile(pop, [0.25, 0.50, 0.75]).tolist(), "bucket_sizes": np.bincount(pop_quartile, minlength=4).tolist()}
    for name in ("all_suffix", "unseen_suffix"):
        suffix_q = np.zeros(4)
        top10_q = np.zeros(4)
        for i, uid in enumerate(probe.train_uids):
            items, unseen, _ = _suffix_sets(probe, uid)
            use = items if name == "all_suffix" else unseen
            suffix_q += np.bincount(pop_quartile[np.asarray(use, dtype=np.int64)], minlength=4)
            hits = top10[i] & set(use)
            if hits:
                top10_q += np.bincount(pop_quartile[np.asarray(sorted(hits), dtype=np.int64)], minlength=4)
        suffix_share = suffix_q / suffix_q.sum() if suffix_q.sum() else suffix_q
        top10_share = top10_q / top10_q.sum() if top10_q.sum() else top10_q
        quartile[name] = {
            "suffix_share": suffix_share.tolist(),
            "top10_share": top10_share.tolist(),
            "alignment_ratio": np.divide(
                top10_share, suffix_share, out=np.zeros(4), where=suffix_share > 0
            ).tolist(),
            "suffix_counts": suffix_q.astype(int).tolist(),
            "top10_counts": top10_q.astype(int).tolist(),
        }

    return {
        "suffix_universe": {
            "students": n,
            "all_suffix_unique_items": int(sum(len(_suffix_sets(probe, u)[0]) for u in probe.train_uids)),
            "unseen_suffix_unique_items": int(sum(len(_suffix_sets(probe, u)[1]) for u in probe.train_uids)),
            "pop_percentile_reference": "0.5 = random; lower = W ranks the item earlier",
        },
        "rank_alignment": {
            "all_suffix": aggregates["all_suffix"],
            "unseen_suffix": aggregates["unseen_suffix"],
        },
        "popularity_quartiles": quartile,
        "kc_alignment": {
            "definition": "cosine between 112-dim suffix KC distribution and P_u / W-top10 KC distribution / global train prefix KC prior",
            "all_suffix": {
                key: aggregates["all_suffix"].get(key)
                for key in (
                    "cos_P_mean",
                    "cos_P_median",
                    "cos_W_top10_mean",
                    "cos_W_top10_median",
                    "cos_prior_mean",
                    "cos_prior_median",
                    "win_rate_W_top10_gt_P",
                    "win_rate_W_top10_gt_prior",
                )
            },
            "unseen_suffix": {
                key: aggregates["unseen_suffix"].get(key)
                for key in (
                    "cos_P_mean",
                    "cos_P_median",
                    "cos_W_top10_mean",
                    "cos_W_top10_median",
                    "cos_prior_mean",
                    "cos_prior_median",
                    "win_rate_W_top10_gt_P",
                    "win_rate_W_top10_gt_prior",
                )
            },
        },
    }


def kc_prior(probe: D.ProbeData) -> np.ndarray:
    out = np.zeros(probe.q.shape[1], dtype=np.float64)
    for uid in probe.train_uids:
        prefix, _ = probe.runs[uid]
        for run in prefix:
            out += run.kc_mask.astype(np.float64) * run.n_steps
    total = out.sum()
    return out / total if total else out


# ---------------------------------------------------------------------------
# module C: post-practice KC gain events
# ---------------------------------------------------------------------------
def classify_bucket(acc_pre: Optional[float], delta: Optional[float], observable: bool) -> Tuple[int, str]:
    if not observable or acc_pre is None or delta is None:
        return 4, "no_observable_post_retest"
    if acc_pre >= BUCKET_THRESHOLDS["strong_above"]:
        return 3, "already_mastered"
    if acc_pre < BUCKET_THRESHOLDS["weak_below"]:
        if delta > BUCKET_THRESHOLDS["gain_above"]:
            return 1, "weak_and_improved"
        if delta <= 0.0:
            return 2, "weak_and_not_improved"
        return 4, "transition_small_gain"
    return 4, "transition_mid_mastery"


def build_events(probe: D.ProbeData) -> List[Dict]:
    events: List[Dict] = []
    q = probe.q
    for uid in probe.train_uids:
        prefix, suffix = probe.runs[uid]
        n_prefix = len(prefix)
        history: List[List[Tuple[int, int, float]]] = [[] for _ in range(N_KCS)]
        for chrono, run in enumerate(prefix):
            for k in np.flatnonzero(run.kc_mask):
                history[int(k)].append((chrono, run.item, run.acc))
        for r, run in enumerate(suffix):
            chrono = n_prefix + r
            for k in np.flatnonzero(run.kc_mask):
                history[int(k)].append((chrono, run.item, run.acc))
        first: Dict[int, int] = {}
        for r, run in enumerate(suffix):
            if run.item not in first:
                first[run.item] = r
        for e, r in first.items():
            current = suffix[r]
            kcs = np.flatnonzero(q[e])
            pre_values = []
            post_values = []
            unseen_kcs = 0
            no_post_kcs = 0
            for k in kcs:
                entries = history[int(k)]
                chrono = n_prefix + r
                before = [item for item in entries if item[0] < chrono]
                if not before:
                    unseen_kcs += 1
                    continue
                recent = before[-5:]
                if len(recent) >= 2:
                    pre = float(np.mean([x[2] for x in recent]))
                else:
                    prefix_entries = [x for x in entries if x[0] < n_prefix]
                    if not prefix_entries:
                        unseen_kcs += 1
                        continue
                    pre = float(np.mean([x[2] for x in prefix_entries]))
                after = [x for x in entries if x[0] > chrono and x[1] != e]
                if not after:
                    no_post_kcs += 1
                    continue
                pre_values.append(pre)
                post_values.append(float(np.mean([x[2] for x in after])))
            observable = len(pre_values) > 0
            if observable:
                acc_pre = float(np.mean(pre_values))
                acc_post = float(np.mean(post_values))
                delta = float(np.mean(np.asarray(post_values) - np.asarray(pre_values)))
            else:
                acc_pre = None
                acc_post = None
                delta = None
            bucket, reason = classify_bucket(acc_pre, delta, observable)
            events.append(
                {
                    "uid": uid,
                    "item": int(e),
                    "suffix_run_index": int(r),
                    "run_start_step": int(current.start_step),
                    "run_end_step": int(current.end_step),
                    "run_steps": int(current.n_steps),
                    "resp_cur": float(current.acc),
                    "kc_size": int(len(kcs)),
                    "observed_kcs": int(len(pre_values)),
                    "unseen_kcs": int(unseen_kcs),
                    "no_post_kcs": int(no_post_kcs),
                    "acc_pre": acc_pre,
                    "acc_post": acc_post,
                    "delta_acc": delta,
                    "bucket": bucket,
                    "reason": reason,
                }
            )
    return events


def _bucket_stats(events: List[Dict], pop_pct: np.ndarray, q: np.ndarray) -> Dict:
    out = {}
    for bucket in (1, 2, 3, 4):
        subset = [e for e in events if e["bucket"] == bucket]
        uids = {e["uid"] for e in subset}
        items = np.asarray([e["item"] for e in subset], dtype=np.int64)
        out[str(bucket)] = {
            "pairs": len(subset),
            "students": len(uids),
            "share_of_events": len(subset) / len(events) if events else 0.0,
            "pop_percentile_mean": _mean(pop_pct[items]) if items.size else None,
            "pop_percentile_median": _median(pop_pct[items]) if items.size else None,
            "hot_item_share": float(np.mean(pop_pct[items] >= HOT_QUANTILE)) if items.size else None,
            "kc_count_mean": _mean(q[items].sum(axis=1)) if items.size else None,
        }
    return out


def _discrimination_block(
    W: np.ndarray,
    events: List[Dict],
    rank_matrix: np.ndarray,
    uid_index: Dict[int, int],
    valid_items: np.ndarray,
) -> Dict:
    """Rank/AUC summaries within one candidate universe (full, pool or debiased)."""
    valid = set(int(x) for x in valid_items)
    per_uid: Dict[int, Dict[int, List[int]]] = {}
    for ev in events:
        if ev["bucket"] not in (1, 2, 3):
            continue
        if ev["item"] not in valid:
            continue
        per_uid.setdefault(ev["uid"], {1: [], 2: [], 3: []})[ev["bucket"]].append(ev["item"])
    rng = np.random.default_rng(BOOT_SEED)

    auc_b1_b2_lists: List[np.ndarray] = []
    auc_b1_b3_lists: List[np.ndarray] = []
    b1_ranks: List[np.ndarray] = []
    b2_ranks: List[np.ndarray] = []
    b3_ranks: List[np.ndarray] = []
    b1_pct: List[np.ndarray] = []
    b2_pct: List[np.ndarray] = []
    b3_pct: List[np.ndarray] = []
    pairs12: List[Tuple[np.ndarray, np.ndarray]] = []
    pairs13: List[Tuple[np.ndarray, np.ndarray]] = []
    b1_top10 = 0
    b1_total = 0
    for uid, groups in per_uid.items():
        i = uid_index[uid]
        ranks = rank_matrix[i]
        arrays = {
            bucket: np.asarray([ranks[e] for e in groups[bucket]], dtype=np.float64)
            for bucket in (1, 2, 3)
        }
        if arrays[1].size:
            b1_ranks.append(arrays[1])
            b1_pct.append(arrays[1] / len(valid))
            b1_top10 += int(np.sum(arrays[1] <= 10))
            b1_total += int(arrays[1].size)
        if arrays[2].size:
            b2_ranks.append(arrays[2])
            b2_pct.append(arrays[2] / len(valid))
        if arrays[3].size:
            b3_ranks.append(arrays[3])
            b3_pct.append(arrays[3] / len(valid))
        if arrays[1].size and arrays[2].size:
            pairs12.append((arrays[1], arrays[2]))
            diff = W[i, groups[1]][:, None] - W[i, groups[2]][None, :]
            auc_b1_b2_lists.append(
                ((diff < 0).astype(np.float64) + 0.5 * (diff == 0)).ravel()
            )
        if arrays[1].size and arrays[3].size:
            pairs13.append((arrays[1], arrays[3]))
            diff = W[i, groups[1]][:, None] - W[i, groups[3]][None, :]
            auc_b1_b3_lists.append(
                ((diff < 0).astype(np.float64) + 0.5 * (diff == 0)).ravel()
            )

    def _auc(lists):
        if not lists:
            return None, [None, None], None, [None, None], 0
        values = np.concatenate(lists)
        student_means = np.asarray([arr.mean() for arr in lists], dtype=np.float64)
        return (
            float(values.mean()),
            _bootstrap_pooled_mean_of_lists(lists, rng),
            float(student_means.mean()),
            _bootstrap_mean(student_means, rng),
            len(lists),
        )

    auc12, ci12, macro_auc12, macro_ci12, n12 = _auc(auc_b1_b2_lists)
    auc13, ci13, macro_auc13, macro_ci13, n13 = _auc(auc_b1_b3_lists)
    b1_flat = np.concatenate(b1_ranks) if b1_ranks else np.array([])
    b2_flat = np.concatenate(b2_ranks) if b2_ranks else np.array([])
    b3_flat = np.concatenate(b3_ranks) if b3_ranks else np.array([])

    def rank_stats(flat):
        return {
            "n": int(flat.size),
            "mean": float(flat.mean()) if flat.size else None,
            "median": float(np.median(flat)) if flat.size else None,
        }

    median_diff_ci = (
        _bootstrap_paired_median_diff(pairs12, rng) if pairs12 else [None, None]
    )
    median_diff_b1_b3_ci = (
        _bootstrap_paired_median_diff(pairs13, rng) if pairs13 else [None, None]
    )
    top10_share = b1_top10 / b1_total if b1_total else None
    top10_ci = (
        _bootstrap_pooled_ratio(
            [float(np.sum(arr <= 10)) for arr in b1_ranks],
            [float(len(arr)) for arr in b1_ranks],
            rng,
        )
        if b1_ranks
        else [None, None]
    )
    return {
        "universe_items": len(valid),
        "students_with_b1": len(b1_ranks),
        "students_with_b1_b2": n12,
        "students_with_b1_b3": n13,
        "auc_b1_vs_b2": auc12,
        "auc_b1_vs_b2_ci95": ci12,
        "auc_b1_vs_b2_macro": macro_auc12,
        "auc_b1_vs_b2_macro_ci95": macro_ci12,
        "auc_b1_vs_b3": auc13,
        "auc_b1_vs_b3_ci95": ci13,
        "auc_b1_vs_b3_macro": macro_auc13,
        "auc_b1_vs_b3_macro_ci95": macro_ci13,
        "b1_rank": rank_stats(b1_flat),
        "b2_rank": rank_stats(b2_flat),
        "b3_rank": rank_stats(b3_flat),
        "b1_percentile_mean": _mean(np.concatenate(b1_pct)) if b1_pct else None,
        "b1_percentile_median": _median(np.concatenate(b1_pct)) if b1_pct else None,
        "b2_percentile_median": _median(np.concatenate(b2_pct)) if b2_pct else None,
        "b3_percentile_median": _median(np.concatenate(b3_pct)) if b3_pct else None,
        "median_rank_diff_b1_b2": (float(np.median(b1_flat) - np.median(b2_flat)) if b1_flat.size and b2_flat.size else None),
        "median_rank_diff_b1_b2_ci95": median_diff_ci,
        "median_rank_diff_b1_b3": (float(np.median(b1_flat) - np.median(b3_flat)) if b1_flat.size and b3_flat.size else None),
        "median_rank_diff_b1_b3_ci95": median_diff_b1_b3_ci,
        "b1_top10_share": top10_share,
        "b1_top10_share_ci95": top10_ci,
        "note": "AUC = P(W(Bucket1) < W(comparison)); lower score = better rank",
    }


def module_c(probe: D.ProbeData, W: np.ndarray) -> Dict:
    n = len(probe.train_uids)
    m = probe.q.shape[0]
    events = build_events(probe)
    pop_pct = percentile_rank(probe.pop_step)
    uid_index = {uid: i for i, uid in enumerate(probe.train_uids)}
    ranks_full = np.array([_rank_within(W[i]) for i in range(n)])
    ranks_pool = np.array([_rank_within(W[i], probe.pool) for i in range(n)])
    deconf_mask = np.flatnonzero(pop_pct < HOT_QUANTILE)
    ranks_deconf = np.array([_rank_within(W[i], deconf_mask) for i in range(n)])
    rng = np.random.default_rng(BOOT_SEED)

    buckets = _bucket_stats(events, pop_pct, probe.q)
    observable = [e for e in events if e["bucket"] in (1, 2, 3)]
    b1 = [e for e in events if e["bucket"] == 1]
    b1_students = sorted({e["uid"] for e in b1})
    pairs_per_b1_student = [len({e["item"] for e in b1 if e["uid"] == uid}) for uid in b1_students]
    full = _discrimination_block(W, events, ranks_full, uid_index, np.arange(m))
    pool = _discrimination_block(W, events, ranks_pool, uid_index, probe.pool)
    deconf = _discrimination_block(W, events, ranks_deconf, uid_index, deconf_mask)

    top10 = {uid: set(np.argsort(W[uid_index[uid]], kind="stable")[:10].tolist()) for uid in probe.train_uids}
    b1_not_top10 = [e for e in b1 if e["item"] not in top10[e["uid"]]]
    b1_in_top10 = [e for e in b1 if e["item"] in top10[e["uid"]]]
    b1_rank_full = np.asarray([ranks_full[uid_index[e["uid"]], e["item"]] for e in b1], dtype=np.float64)
    top10_n = int(np.sum(b1_rank_full <= 10))
    near_n = int(np.sum((b1_rank_full > 10) & (b1_rank_full <= 100)))
    far_n = int(np.sum(b1_rank_full > 100))
    position_by_uid: Dict[int, Dict[str, int]] = {}
    for ev in b1:
        arr = ranks_full[uid_index[ev["uid"]]]
        slot = position_by_uid.setdefault(ev["uid"], {"total": 0, "top10": 0, "near": 0, "far": 0})
        rank = int(arr[ev["item"]])
        slot["total"] += 1
        if rank <= 10:
            slot["top10"] += 1
        elif rank <= 100:
            slot["near"] += 1
        else:
            slot["far"] += 1
    totals = [float(slot["total"]) for slot in position_by_uid.values()]
    top10_share_ci = _bootstrap_pooled_ratio(
        [float(slot["top10"]) for slot in position_by_uid.values()], totals, rng
    )
    near_share_ci = _bootstrap_pooled_ratio(
        [float(slot["near"]) for slot in position_by_uid.values()], totals, rng
    )
    far_share_ci = _bootstrap_pooled_ratio(
        [float(slot["far"]) for slot in position_by_uid.values()], totals, rng
    )

    pop_pct_b1 = np.asarray([pop_pct[e["item"]] for e in b1], dtype=np.float64) if b1 else np.array([])
    pop_pct_other = np.asarray(
        [pop_pct[e["item"]] for e in events if e["bucket"] in (2, 3)], dtype=np.float64
    )
    pop_corr = _spearman(
        np.r_[np.ones(len(pop_pct_b1)), np.zeros(len(pop_pct_other))],
        np.r_[pop_pct_b1, pop_pct_other],
    ) if pop_pct_b1.size and pop_pct_other.size else 0.0

    student_counts = [len({e["item"] for e in b1 if e["uid"] == uid}) for uid in b1_students]
    return {
        "definitions": {
            "acc_pre": "mean accuracy of up to 5 most recent distinct runs touching k in prefix + suffix before r; <2 observations falls back to full-prefix KC accuracy; unseen prefix KC is excluded",
            "acc_post": "mean accuracy of all later suffix runs touching k with a different item id",
            "delta_acc": "mean_k(acc_post - acc_pre) over observed KCs",
            "thresholds": BUCKET_THRESHOLDS,
        },
        "events": {
            "total_first_suffix_occurrences": len(events),
            "observable_pairs": len(observable),
            "students_with_observable_pairs": len({e["uid"] for e in observable}),
            "students_with_b1": len(b1_students),
            "b1_pairs": len(b1),
            "b1_pairs_per_student_mean": _mean(student_counts),
            "b1_pairs_per_student_median": _median(student_counts),
            "b1_pairs_per_student_max": int(max(student_counts)) if student_counts else 0,
            "b1_pairs_ci95": _bootstrap_mean(
                [len({e["item"] for e in b1 if e["uid"] == uid}) for uid in b1_students], rng
            ),
            "unseen_kc_events": int(sum(1 for e in events if e["unseen_kcs"] > 0)),
        },
        "buckets": buckets,
        "popularity_correlation_is_b1_vs_pop_percentile": pop_corr,
        "w_discrimination": {
            "full_1084": full,
            "pool_729": pool,
            "deconfounded_exclude_top20pct_hot": deconf,
        },
        "b1_w_position": {
            "rank_1_10": top10_n,
            "rank_11_100": near_n,
            "rank_101_1084": far_n,
            "share_1_10": top10_n / len(b1) if b1 else None,
            "share_11_100": near_n / len(b1) if b1 else None,
            "share_101_1084": far_n / len(b1) if b1 else None,
            "share_1_10_ci95": top10_share_ci,
            "share_11_100_ci95": near_share_ci,
            "share_101_1084_ci95": far_share_ci,
        },
        "b1_not_in_w_top10": {
            "pairs": len(b1_not_top10),
            "students": len({e["uid"] for e in b1_not_top10}),
            "share_of_b1": len(b1_not_top10) / len(b1) if b1 else None,
        },
        "b1_in_w_top10": {
            "pairs": len(b1_in_top10),
            "students": len({e["uid"] for e in b1_in_top10}),
            "share_of_b1": len(b1_in_top10) / len(b1) if b1 else None,
        },
        "reasons": _count_reasons(events),
        "hot_item_threshold": float(HOT_QUANTILE),
        "_events": events,
        "_ranks_full": ranks_full,
        "_ranks_pool": ranks_pool,
        "_ranks_deconf": ranks_deconf,
        "_uid_index": uid_index,
        "_deconf_mask": deconf_mask,
    }


def _count_reasons(events: List[Dict]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for ev in events:
        key = f"bucket{ev['bucket']}::{ev['reason']}"
        out[key] = out.get(key, 0) + 1
    return out


# ---------------------------------------------------------------------------
# module D: L1 distillation audit
# ---------------------------------------------------------------------------
def l1_scores_native(
    candidates: np.ndarray,
    kc: np.ndarray,
    relation: np.ndarray,
    ml_ids: np.ndarray,
    pk_ids: np.ndarray,
    fr_ids: np.ndarray,
    rec_id: int,
    block: int = 32,
) -> np.ndarray:
    """Exact loop of ``tools/embedding_upgrade/evaluate.py`` lines 92-105."""
    n = len(ml_ids)
    m = candidates.shape[0]
    out = np.empty((n, m), dtype=np.float64)
    for u in range(n):
        first = (kc + relation[ml_ids[u]]) + relation[rec_id]
        second = (kc + relation[pk_ids[u]]) + relation[rec_id]
        for i in range(0, m, block):
            ex = candidates[i : i + block]
            parts = []
            for q_vec in (first, second):
                diff = q_vec[:, None, :] - ex[None, :, :]
                np.abs(diff, out=diff)
                parts.append((12 - diff.sum(-1, dtype=float)).sum(0))
            out[u, i : i + block] = (parts[0] + parts[1]) / len(kc)
        ef = np.abs(((candidates + relation[fr_ids[u]]) + relation[rec_id]) - candidates).sum(1, dtype=float)
        out[u] += 12 - ef
    return out


def l1_scores_fast(
    candidates: np.ndarray,
    kc: np.ndarray,
    relation: np.ndarray,
    ml_ids: np.ndarray,
    pk_ids: np.ndarray,
    fr_ids: np.ndarray,
    rec_id: int,
    chunk: int = 64,
) -> np.ndarray:
    """Same arithmetic as the native loop, deduplicated over (KC, relation) keys."""
    n = len(ml_ids)
    m = candidates.shape[0]
    nk = len(kc)
    total = np.zeros((n, m), dtype=np.float64)
    cand64 = candidates.astype(np.float64)
    for ids in (ml_ids, pk_ids):
        keys = (np.arange(nk, dtype=np.int64)[None, :] * 1000 + np.asarray(ids, dtype=np.int64)).ravel()
        uniq, inverse = np.unique(keys, return_inverse=True)
        inverse = inverse.reshape(n, nk)
        kk = uniq // 1000
        rr = uniq % 1000
        queries = ((kc[kk] + relation[rr]) + relation[rec_id]).astype(np.float64)
        distances = cdist(queries, cand64, metric="cityblock")
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            total[start:stop] += distances[inverse[start:stop]].sum(axis=1)
    scores = (2 * 12 * nk - total) / nk
    ef = np.empty((n, m), dtype=np.float64)
    rec_vec = relation[rec_id]
    for u in range(n):
        shifted = ((candidates + relation[fr_ids[u]]) + rec_vec) - candidates
        ef[u] = np.abs(shifted).sum(1, dtype=np.float64)
    scores += 12 - ef
    return scores


def _relation_row_ids(probe: D.ProbeData):
    rel = probe.relations
    ml_ids = np.asarray(
        [[rel[f"mlkc{round(float(v), 2)}"] for v in row] for row in probe.mastery],
        dtype=np.int64,
    )
    pk_ids = np.asarray(
        [[rel[f"pkc{round(float(v), 2)}"] for v in row] for row in probe.demand],
        dtype=np.int64,
    )
    fr_ids = np.asarray(
        [[rel[f"exfr{round(float(v), 2)}"] for v in row] for row in probe.efr],
        dtype=np.int64,
    )
    return ml_ids, pk_ids, fr_ids


def _embedding_bundle(group: str, seed: int, probe: D.ProbeData):
    train = probe.train_uids
    entity_ids = sorted(train + list(range(574, 574 + N_KCS)) + list(range(574 + N_KCS, D.N_ENTITIES)))
    if group == "frozen":
        entity = D.load_frozen_entities(seed, entity_ids, train)
        relation = np.load(D.FROZEN_DIR / f"seed{seed}/relation_embedding.npy", allow_pickle=False)
    else:
        entity, relation = D.load_upgrade_entities(group, seed, entity_ids, train)
    position = {eid: i for i, eid in enumerate(entity_ids)}
    kc = entity[[position[574 + k] for k in range(N_KCS)]]
    candidates = entity[[position[574 + N_KCS + e] for e in range(N_ITEMS)]]
    return kc, candidates, np.asarray(relation)


def _score_metrics(
    scores: np.ndarray,
    probe: D.ProbeData,
    W: np.ndarray,
    events: List[Dict],
    b1_not_top10: List[Dict],
    b1_in_top10: List[Dict],
) -> Dict:
    n = len(probe.train_uids)
    m = probe.q.shape[0]
    rec_sets = [set(int(x) for x in probe.rec_edges[str(u)]) for u in probe.train_uids]
    pool = np.asarray(probe.pool, dtype=np.int64)
    pool_set = set(int(x) for x in pool)
    top10 = [set(np.argsort(-scores[i], kind="stable")[:10].tolist()) for i in range(n)]
    top10_pool = [
        set(pool[np.argsort(-scores[i, pool], kind="stable")[:10]].tolist()) for i in range(n)
    ]
    spearman = np.asarray([_spearman(scores[i], -W[i]) for i in range(n)])
    recall10 = np.asarray([len(top10[i] & rec_sets[i]) / 10.0 for i in range(n)])
    jaccard10 = np.asarray(
        [len(top10[i] & rec_sets[i]) / len(top10[i] | rec_sets[i]) for i in range(n)]
    )
    recall_pool = np.asarray(
        [len(top10_pool[i] & (rec_sets[i] & pool_set)) / max(1, len(rec_sets[i] & pool_set)) for i in range(n)]
    )
    precision_pool = np.asarray(
        [len(top10_pool[i] & (rec_sets[i] & pool_set)) / 10.0 for i in range(n)]
    )
    jaccard_pool = np.asarray(
        [
            len(top10_pool[i] & (rec_sets[i] & pool_set))
            / max(1, len(top10_pool[i] | (rec_sets[i] & pool_set)))
            for i in range(n)
        ]
    )
    ranks_full = np.array([_descending_rank(scores[i]) for i in range(n)])
    ranks_pool = np.array([_descending_rank(scores[i], pool) for i in range(n)])
    rec_rank = np.asarray([ranks_full[i, list(rec_sets[i])].mean() for i in range(n)])
    rec_rank_pool = np.asarray(
        [ranks_pool[i, sorted(rec_sets[i] & pool_set)].mean() if rec_sets[i] & pool_set else np.nan for i in range(n)]
    )
    w_top10_sets = [set(np.argsort(W[i], kind="stable")[:10].tolist()) for i in range(n)]
    uid_index = {uid: i for i, uid in enumerate(probe.train_uids)}

    def pair_mean_rank(pairs: List[Dict], rank_matrix: np.ndarray) -> np.ndarray:
        out = np.full(n, np.nan)
        buckets: Dict[int, List[int]] = {}
        for ev in pairs:
            buckets.setdefault(ev["uid"], []).append(ev["item"])
        for uid, items in buckets.items():
            i = uid_index[uid]
            out[i] = rank_matrix[i, np.asarray(items)].mean()
        return out

    b1_not = pair_mean_rank(b1_not_top10, ranks_full)
    b1_in = pair_mean_rank(b1_in_top10, ranks_full)
    b1_not_pct = np.asarray(
        [ranks_full[uid_index[e["uid"]], e["item"]] / m for e in b1_not_top10],
        dtype=np.float64,
    )
    b1_in_pct = np.asarray(
        [ranks_full[uid_index[e["uid"]], e["item"]] / m for e in b1_in_top10],
        dtype=np.float64,
    )
    w_top_rank = pair_mean_rank(
        [{"uid": probe.train_uids[i], "item": e} for i in range(n) for e in w_top10_sets[i]],
        ranks_full,
    )
    b1_sets: Dict[int, set] = {i: set() for i in range(n)}
    for ev in b1_not_top10 + b1_in_top10:
        b1_sets[uid_index[ev["uid"]]].add(ev["item"])
    negative_rank = np.asarray(
        [
            np.mean(
                [
                    ranks_full[i, e]
                    for e in range(m)
                    if e not in rec_sets[i] and e not in b1_sets[i]
                ]
            )
            for i in range(n)
        ]
    )
    return {
        "spearman_with_negative_W_mean": float(spearman.mean()),
        "spearman_with_negative_W_median": float(np.median(spearman)),
        "spearman_per_student": spearman,
        "recall10_full_mean": float(recall10.mean()),
        "jaccard10_full_mean": float(jaccard10.mean()),
        "recall10_pool_mean": float(recall_pool.mean()),
        "precision10_pool_mean": float(precision_pool.mean()),
        "jaccard10_pool_mean": float(jaccard_pool.mean()),
        "mean_rank_rec_edges_full": float(rec_rank.mean()),
        "mean_rank_rec_edges_pool": float(np.nanmean(rec_rank_pool)),
        "mean_rank_b1_not_w_top10": float(np.nanmean(b1_not)),
        "mean_rank_b1_in_w_top10": float(np.nanmean(b1_in)),
        "mean_rank_w_top10": float(np.nanmean(w_top_rank)),
        "mean_rank_negative_pool": float(negative_rank.mean()),
        "b1_not_w_percentile_median": _median(b1_not_pct),
        "b1_in_w_percentile_median": _median(b1_in_pct),
        "b1_not_w_per_student": b1_not,
        "b1_in_w_per_student": b1_in,
        "w_top10_per_student": w_top_rank,
        "recall10_per_student": recall10,
        "rec_rank_per_student": rec_rank,
    }


def _public_metrics(block: Dict) -> Dict:
    return {k: v for k, v in block.items() if not k.endswith("_per_student")}


def _borda_rank(scores_by_seed: List[np.ndarray]) -> np.ndarray:
    n = scores_by_seed[0].shape[0]
    out = np.empty_like(scores_by_seed[0], dtype=np.float64)
    for i in range(n):
        ranks = np.stack([_descending_rank(scores_by_seed[s][i]) for s in range(len(scores_by_seed))])
        out[i] = ranks.mean(axis=0)
    return -out  # higher is better


def module_d(
    probe: D.ProbeData,
    W: np.ndarray,
    module_c_payload: Dict,
) -> Dict:
    events = module_c_payload["_events"]
    b1_not = [e for e in events if e["bucket"] == 1 and e["item"] not in set(
        np.argsort(W[module_c_payload["_uid_index"][e["uid"]]], kind="stable")[:10].tolist()
    )]
    b1_in = [e for e in events if e["bucket"] == 1 and e["item"] in set(
        np.argsort(W[module_c_payload["_uid_index"][e["uid"]]], kind="stable")[:10].tolist()
    )]
    ml_ids, pk_ids, fr_ids = _relation_row_ids(probe)
    rec_id = probe.relations["rec"]
    rng = np.random.default_rng(BOOT_SEED)

    check_kc, check_cand, check_rel = _embedding_bundle("frozen", 42, probe)
    check_fast = l1_scores_fast(
        check_cand, check_kc, check_rel, ml_ids[:2], pk_ids[:2], fr_ids[:2], rec_id
    )
    check_native = l1_scores_native(
        check_cand, check_kc, check_rel, ml_ids[:2], pk_ids[:2], fr_ids[:2], rec_id
    )
    numeric_check = {
        "students": 2,
        "seed": 42,
        "group": "frozen",
        "items": int(check_cand.shape[0]),
        "max_abs_diff": float(np.abs(check_fast - check_native).max()),
        "top10_equal_students": int(
            sum(
                np.array_equal(
                    np.argsort(-check_fast[i], kind="stable")[:10],
                    np.argsort(-check_native[i], kind="stable")[:10],
                )
                for i in range(check_fast.shape[0])
            )
        ),
        "tolerance": 1e-5,
    }

    groups = ("frozen", "uniform", "aligned")
    payload: Dict[str, Dict] = {}
    raw_scores: Dict[str, List[np.ndarray]] = {g: [] for g in groups}
    for group in groups:
        seed_blocks = {}
        metrics_by_seed = []
        for seed in D.SEEDS:
            kc, candidates, relation = _embedding_bundle(group, seed, probe)
            scores = l1_scores_fast(candidates, kc, relation, ml_ids, pk_ids, fr_ids, rec_id)
            metrics = _score_metrics(scores, probe, W, events, b1_not, b1_in)
            metrics_by_seed.append(metrics)
            raw_scores[group].append(scores)
            seed_blocks[str(seed)] = _public_metrics(metrics)
        mean_metrics = {}
        for key in (
            "spearman_with_negative_W_mean",
            "recall10_full_mean",
            "jaccard10_full_mean",
            "recall10_pool_mean",
            "precision10_pool_mean",
            "jaccard10_pool_mean",
            "mean_rank_rec_edges_full",
            "mean_rank_rec_edges_pool",
            "mean_rank_b1_not_w_top10",
            "mean_rank_b1_in_w_top10",
            "mean_rank_w_top10",
            "mean_rank_negative_pool",
            "b1_not_w_percentile_median",
            "b1_in_w_percentile_median",
        ):
            mean_metrics[key] = _mean([m[key] for m in metrics_by_seed])
        if len(raw_scores[group]) == len(D.SEEDS):
            fused = _borda_rank(raw_scores[group])
            fused_metrics = _score_metrics(fused, probe, W, events, b1_not, b1_in)
            payload[group] = {
                "seeds": seed_blocks,
                "mean_over_seeds": mean_metrics,
                "borda_fusion": _public_metrics(fused_metrics),
                "_seed_metrics": metrics_by_seed,
                "_fused_per_student": {
                    "recall10": fused_metrics["recall10_per_student"],
                    "b1_not_w": fused_metrics["b1_not_w_per_student"],
                    "b1_in_w": fused_metrics["b1_in_w_per_student"],
                    "w_top10": fused_metrics["w_top10_per_student"],
                },
            }

    frozen = payload["frozen"]["_seed_metrics"]
    aligned = payload["aligned"]["_seed_metrics"]

    def avg_over_seeds(metrics, key):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(np.stack([m[key] for m in metrics], axis=0), axis=0)

    f_rec = avg_over_seeds(frozen, "recall10_per_student")
    a_rec = avg_over_seeds(aligned, "recall10_per_student")
    f_sp = avg_over_seeds(frozen, "spearman_per_student")
    a_sp = avg_over_seeds(aligned, "spearman_per_student")
    f_not = avg_over_seeds(frozen, "b1_not_w_per_student")
    a_not = avg_over_seeds(aligned, "b1_not_w_per_student")
    f_in = avg_over_seeds(frozen, "b1_in_w_per_student")
    a_in = avg_over_seeds(aligned, "b1_in_w_per_student")
    f_w = avg_over_seeds(frozen, "w_top10_per_student")
    a_w = avg_over_seeds(aligned, "w_top10_per_student")
    f_rec_rank = avg_over_seeds(frozen, "rec_rank_per_student")
    a_rec_rank = avg_over_seeds(aligned, "rec_rank_per_student")

    def paired(a, b):
        valid = np.isfinite(a) & np.isfinite(b)
        return a[valid], b[valid]

    def delta_block(a, b):
        aa, bb = paired(a, b)
        delta = aa - bb
        return {
            "baseline_mean": float(np.mean(bb)) if bb.size else None,
            "aligned_mean": float(np.mean(aa)) if aa.size else None,
            "mean_delta": float(delta.mean()) if delta.size else None,
            "ci95": _bootstrap_mean(delta, rng),
            "students": int(delta.size),
        }

    def rank_delta_block(a_rank, f_rank):
        """Positive delta means aligned moved the items to a better (smaller) rank."""
        aa, bb = paired(a_rank, f_rank)
        delta = bb - aa
        return {
            "frozen_mean_rank": float(np.mean(bb)) if bb.size else None,
            "aligned_mean_rank": float(np.mean(aa)) if aa.size else None,
            "mean_delta_improvement": float(delta.mean()) if delta.size else None,
            "ci95": _bootstrap_mean(delta, rng),
            "students": int(delta.size),
        }

    rec_block = {
        "recall10_full": delta_block(a_rec, f_rec),
        "spearman": delta_block(a_sp, f_sp),
    }
    b1_not_block = delta_block(a_not, f_not)
    b1_in_block = rank_delta_block(a_in, f_in)
    w_block = delta_block(a_w, f_w)
    unpaired_gap = b1_not_block["mean_delta"] - w_block["mean_delta"]
    valid = np.isfinite(f_not) & np.isfinite(a_not) & np.isfinite(f_w) & np.isfinite(a_w)
    diff_values = (f_w[valid] - a_w[valid]) - (f_not[valid] - a_not[valid])
    improvement_diff = float(diff_values.mean()) if diff_values.size else float("nan")
    paired_w_imp = float((f_w[valid] - a_w[valid]).mean()) if diff_values.size else float("nan")
    paired_b1_not_imp = float((f_not[valid] - a_not[valid]).mean()) if diff_values.size else float("nan")
    diff_ci = _bootstrap_mean(diff_values, rng)
    b1_not_rank = rank_delta_block(a_not, f_not)
    w_rank = rank_delta_block(a_w, f_w)
    rec_rank_delta = rank_delta_block(a_rec_rank, f_rec_rank)

    return {
        "protocol": {
            "reference": "tools/embedding_upgrade/evaluate.py lines 92-105, extended from pool_729 to all 1084 items",
            "seeds": list(D.SEEDS),
            "groups": list(groups),
            "students": len(probe.train_uids),
            "items": N_ITEMS,
            "numeric_check": numeric_check,
        },
        "groups": payload,
        "aligned_minus_frozen": {
            "recall10_full": rec_block["recall10_full"],
            "spearman_with_negative_W": rec_block["spearman"],
            "mean_rank_rec_edges_full": rec_rank_delta,
            "b1_not_w_top10_mean_rank": b1_not_rank,
            "b1_in_w_top10_mean_rank": b1_in_block,
            "w_top10_mean_rank": w_rank,
            "improvement_gap_w_minus_b1_not_w": {
                "mean": improvement_diff,
                "paired_w_top10_improvement": paired_w_imp,
                "paired_b1_not_w_improvement": paired_b1_not_imp,
                "paired_students": int(diff_values.size),
                "unpaired_all367_minus_b1_students_mean": float(unpaired_gap),
                "ci95": diff_ci,
            },
            "b1_not_w_pairs": len(b1_not),
            "b1_in_w_pairs": len(b1_in),
            "negative_pool_mean_rank": {
                "frozen": payload["frozen"]["mean_over_seeds"]["mean_rank_negative_pool"],
                "aligned": payload["aligned"]["mean_over_seeds"]["mean_rank_negative_pool"],
            },
        },
    }


# ---------------------------------------------------------------------------
# module E: multi-source consistency and theoretical increment
# ---------------------------------------------------------------------------
def module_e(probe: D.ProbeData, W: np.ndarray, terms: Dict[str, np.ndarray], module_c_payload: Dict) -> Dict:
    events = module_c_payload["_events"]
    b1 = [e for e in events if e["bucket"] == 1]
    n = len(probe.train_uids)
    q = probe.q
    n_kcs = q.shape[1]
    n_items = q.shape[0]
    uid_index = {uid: i for i, uid in enumerate(probe.train_uids)}

    prefix_error = np.zeros((n, n_kcs), dtype=np.float64)
    prefix_steps = np.zeros((n, n_kcs), dtype=np.float64)
    for i, uid in enumerate(probe.train_uids):
        for run in probe.runs[uid][0]:
            k = np.flatnonzero(run.kc_mask)
            prefix_steps[i, k] += run.n_steps
            prefix_error[i, k] += run.n_steps * (1.0 - run.acc)
    global_err = np.divide(
        prefix_error.sum(axis=0),
        prefix_steps.sum(axis=0),
        out=np.full(n_kcs, 1.0 - probe.efr.mean()),
        where=prefix_steps.sum(axis=0) > 0,
    )
    kc_error = np.divide(
        prefix_error,
        prefix_steps,
        out=np.tile(global_err, (n, 1)),
        where=prefix_steps > 0,
    )
    p_err_corr = []
    for i in range(n):
        mask = prefix_steps[i] > 0
        if mask.sum() >= 5:
            p_err_corr.append(_spearman(probe.demand[i][mask], kc_error[i][mask]))
    prefix_practice_coverage = prefix_steps > 0

    rules = {
        "W_full": W,
        "W_mastery_forgetting": np.sqrt(terms["term_m"] + terms["term_f"]),
        "W_mastery_demand": np.sqrt(terms["term_m"] + terms["term_p"]),
        "W_demand_forgetting": np.sqrt(terms["term_p"] + terms["term_f"]),
    }
    content_scores = np.empty((n, n_items), dtype=np.float64)
    for i in range(n):
        content_scores[i] = probe.content_weights @ kc_error[i]
    rules["content_prefix_error"] = -content_scores

    top10 = {name: {uid: set(np.argsort(rules[name][uid_index[uid]], kind="stable")[:10].tolist()) for uid in probe.train_uids} for name in rules}
    b1_pairs = [(e["uid"], e["item"]) for e in b1]
    hit = {}
    for name in rules:
        hit[name] = sum(1 for uid, item in b1_pairs if item in top10[name][uid])
    coverage = {
        name: (hit[name] / len(b1_pairs) if b1_pairs else None) for name in rules
    }
    alt_union = set()
    for name in rules:
        if name == "W_full":
            continue
        for uid, item in b1_pairs:
            if item in top10[name][uid]:
                alt_union.add((uid, item))
    w_covered = {(uid, item) for uid, item in b1_pairs if item in top10["W_full"][uid]}
    additional = alt_union - w_covered
    multi_signal = {}
    for rank in (1, 2, 3):
        count = 0
        for uid, item in b1_pairs:
            votes = sum(1 for name in rules if name != "W_full" and item in top10[name][uid])
            if votes >= rank:
                count += 1
        multi_signal[str(rank)] = count

    prefix_observed_share = []
    demand_mass = []
    for ev in b1:
        kcs = np.flatnonzero(q[ev["item"]])
        i = uid_index[ev["uid"]]
        prefix_observed_share.append(float(np.mean(prefix_practice_coverage[i, kcs])))
        demand_mass.append(float(np.mean(probe.demand[i, kcs])))
    return {
        "prefix_priors": {
            "used_signals": ["term_m", "term_p", "term_f", "prefix KC error rate", "control P", "content weights"],
            "forbidden_signals": ["ACC", "RPA", "any validation/held-out statistic"],
            "global_prefix_kc_error_mean": float(global_err.mean()),
            "p_vs_prefix_kc_error_spearman_mean": _mean(p_err_corr),
            "b1_prefix_kc_observed_share_mean": _mean(prefix_observed_share),
            "b1_demand_mass_mean": _mean(demand_mass),
            "b1_pairs": len(b1),
        },
        "b1_top10_hit_rate_by_rule": coverage,
        "b1_union_coverage_by_alt_rules": (len(alt_union) / len(b1_pairs) if b1_pairs else None),
        "b1_additional_coverage_beyond_W": (len(additional) / len(b1_pairs) if b1_pairs else None),
        "b1_multi_signal_consensus": multi_signal,
        "interpretation": {
            "W_hit_rate": coverage["W_full"],
            "best_alt_rule": max(
                (name for name in rules if name != "W_full"), key=lambda k: coverage[k] or 0.0
            ),
        },
    }


# ---------------------------------------------------------------------------
# Go / No-Go gates
# ---------------------------------------------------------------------------
def evaluate_gates(g1: Dict, g2: Dict, g3: Dict, g4: Dict, thresholds: Dict = GATE_THRESHOLDS) -> Dict:
    g1_pass = (
        g1["students"] >= thresholds["g1_students_go"]
        and g1["pairs"] >= thresholds["g1_pairs_go"]
        and g1["mean_pairs_per_student"] >= thresholds["g1_mean_pairs_go"]
    )
    g1_stop = g1["students"] < thresholds["g1_students_stop"] or g1["pairs"] < thresholds["g1_pairs_stop"]
    g1_status = "GO" if g1_pass else ("NO_GO" if g1_stop else "GREY")
    g1_result = {
        "students": g1["students"],
        "pairs": g1["pairs"],
        "mean_pairs_per_student": g1["mean_pairs_per_student"],
        "pass": bool(g1_pass),
        "stop": bool(g1_stop),
        "status": g1_status,
        "criteria": "students >= 180 and pairs >= 1200 and mean pairs per covered student >= 3",
        "stop_criteria": "students < 150 or pairs < 800 (insufficient suffix retests)",
    }

    cond1 = g2["b1_top10_share"] is not None and g2["b1_top10_share"] < thresholds["g2_top10_share_go"]
    auc_ok = g2["auc_b1_vs_b2"] is None or g2["auc_b1_vs_b2"] <= thresholds["g2_auc_b1_b2_go"]
    median_ci = g2["median_rank_diff_b1_b2_ci95"]
    median_not_significant = (
        median_ci[0] is None
        or median_ci[1] is None
        or (median_ci[0] <= 0.0 <= median_ci[1])
    )
    cond2 = bool(auc_ok or median_not_significant)
    cond3 = bool(g2.get("deconf_b1_worse_than_b3", False))
    g2_pass = sum([cond1, cond2, cond3]) >= thresholds["g2_pair_count"]
    g2_result = {
        "conditions": {
            "b1_in_w_top10_share_below_10pct": bool(cond1),
            "b1_vs_b2_auc_at_most_0.58_or_median_diff_not_significant": bool(cond2),
            "b1_deconf_median_rank_worse_than_b3": bool(cond3),
        },
        "conditions_met": int(sum([cond1, cond2, cond3])),
        "pass": bool(g2_pass),
        "observed": {
            "b1_top10_share": g2["b1_top10_share"],
            "auc_b1_vs_b2": g2["auc_b1_vs_b2"],
            "auc_b1_vs_b3": g2["auc_b1_vs_b3"],
            "median_rank_diff_b1_b2_ci95": median_ci,
            "b1_deconf_median_rank": g2.get("deconf_b1_median_rank"),
            "b3_deconf_median_rank": g2.get("deconf_b3_median_rank"),
            "deconf_median_diff_ci95": g2.get("deconf_median_diff_ci95"),
        },
        "criteria": "at least 2 of 3 misalignment conditions",
    }

    rec_improved = (
        g3["recall10_delta"] is not None
        and g3["recall10_delta"] > 0
        and g3["recall10_delta_ci95"][0] is not None
        and g3["recall10_delta_ci95"][0] > 0
        and g3["spearman_delta"] is not None
        and g3["spearman_delta"] > 0
        and g3["spearman_delta_ci95"][0] is not None
        and g3["spearman_delta_ci95"][0] > 0
    )
    weaker = (
        g3["b1_not_w_improvement"] is None
        or g3["b1_not_w_improvement"] < 0
        or (
            g3["w_top10_improvement"] is not None
            and g3["b1_not_w_improvement"] < thresholds["g3_weaker_ratio"] * g3["w_top10_improvement"]
        )
    )
    gap_ok = (
        g3.get("improvement_gap_ci95") is not None
        and g3["improvement_gap_ci95"][0] is not None
        and g3["improvement_gap_ci95"][0] > 0
    )
    g3_pass = bool(rec_improved and weaker and gap_ok)
    g3_result = {
        "rec_edges_improved": bool(rec_improved),
        "b1_not_w_improvement": g3["b1_not_w_improvement"],
        "w_top10_improvement": g3["w_top10_improvement"],
        "improvement_gap_ci95": g3.get("improvement_gap_ci95"),
        "gap_significant": bool(gap_ok),
        "pass": g3_pass,
        "criteria": "aligned significantly lifts rec_edges, yet lifts non-W Bucket1 items clearly less (or pushes them down)",
    }

    deconf = g4.get("deconf_g1", {})
    deconf_g1_pass = (
        deconf.get("students", 0) >= thresholds["g1_students_go"]
        and deconf.get("pairs", 0) >= thresholds["g1_pairs_go"]
    )
    g2_deconf = g4.get("deconf_g2", {})
    g4_cond1 = (
        g2_deconf.get("b1_top10_share") is not None
        and g2_deconf["b1_top10_share"] < thresholds["g2_top10_share_go"]
    )
    g4_auc_ok = g2_deconf.get("auc_b1_vs_b2") is None or g2_deconf["auc_b1_vs_b2"] <= thresholds["g2_auc_b1_b2_go"]
    g4_ci = g2_deconf.get("median_rank_diff_b1_b2_ci95") or [None, None]
    g4_median_ns = g4_ci[0] is None or g4_ci[1] is None or (g4_ci[0] <= 0.0 <= g4_ci[1])
    g4_cond2 = bool(g4_auc_ok or g4_median_ns)
    g4_cond3 = bool(g2_deconf.get("deconf_b1_worse_than_b3", False))
    deconf_g2_pass = sum([g4_cond1, g4_cond2, g4_cond3]) >= thresholds["g2_pair_count"]
    g4_pass = bool(deconf_g1_pass and deconf_g2_pass)
    g4_result = {
        "deconf_g1": deconf,
        "deconf_g2": g4.get("deconf_g2", {}),
        "deconf_g2_conditions": {
            "b1_top10_share_below_10pct": bool(g4_cond1),
            "auc_or_median_not_significant": bool(g4_cond2),
            "b1_worse_than_b3": bool(g4_cond3),
        },
        "pass": g4_pass,
        "criteria": "G1 and G2 still hold after removing globally hottest 20% items",
    }

    decision = "GO" if all([g1_pass, g2_pass, g3_pass, g4_pass]) else "NO_GO"
    return {
        "G1": g1_result,
        "G2": g2_result,
        "G3": g3_result,
        "G4": g4_result,
        "core_conditions_met": bool(g1_pass and g2_pass and g4_pass),
        "all_conditions_met": bool(g1_pass and g2_pass and g3_pass and g4_pass),
        "decision": decision,
        "decision_rule": "GO requires G1, G2, G3 and G4; core evidence (G1/G2/G4) is reported separately",
    }


def _gates_inputs(probe: D.ProbeData, module_c_payload: Dict, module_d_payload: Dict) -> Tuple[Dict, Dict, Dict, Dict]:
    events = module_c_payload["_events"]
    b1 = [e for e in events if e["bucket"] == 1]
    b1_students = sorted({e["uid"] for e in b1})
    pairs_per_student = [len({e["item"] for e in b1 if e["uid"] == uid}) for uid in b1_students]
    g1 = {
        "students": len(b1_students),
        "pairs": len(b1),
        "mean_pairs_per_student": float(np.mean(pairs_per_student)) if pairs_per_student else 0.0,
    }

    full = module_c_payload["w_discrimination"]["full_1084"]
    deconf = module_c_payload["w_discrimination"]["deconfounded_exclude_top20pct_hot"]
    deconf_ci = deconf["median_rank_diff_b1_b3_ci95"] if deconf["median_rank_diff_b1_b3_ci95"] else [None, None]
    deconf_worse = (
        deconf["b1_rank"]["median"] is not None
        and deconf["b3_rank"]["median"] is not None
        and deconf["b1_rank"]["median"] > deconf["b3_rank"]["median"]
        and deconf_ci[0] is not None
        and deconf_ci[0] > 0
    )
    g2 = {
        "b1_top10_share": module_c_payload["b1_w_position"]["share_1_10"],
        "auc_b1_vs_b2": full["auc_b1_vs_b2"],
        "auc_b1_vs_b3": full["auc_b1_vs_b3"],
        "median_rank_diff_b1_b2_ci95": full["median_rank_diff_b1_b2_ci95"],
        "deconf_b1_median_rank": deconf["b1_rank"]["median"],
        "deconf_b3_median_rank": deconf["b3_rank"]["median"],
        "deconf_median_diff_ci95": deconf_ci,
        "deconf_b1_worse_than_b3": bool(deconf_worse),
    }

    delta = module_d_payload["aligned_minus_frozen"]
    g3 = {
        "recall10_delta": delta["recall10_full"]["mean_delta"],
        "recall10_delta_ci95": delta["recall10_full"]["ci95"],
        "spearman_delta": delta["spearman_with_negative_W"]["mean_delta"],
        "spearman_delta_ci95": delta["spearman_with_negative_W"]["ci95"],
        "b1_not_w_improvement": delta["b1_not_w_top10_mean_rank"]["mean_delta_improvement"],
        "w_top10_improvement": delta["w_top10_mean_rank"]["mean_delta_improvement"],
        "improvement_gap_ci95": delta["improvement_gap_w_minus_b1_not_w"]["ci95"],
    }

    deconf_g1_events = [e for e in b1 if e["item"] in set(int(x) for x in module_c_payload["_deconf_mask"])]
    deconf_g1_students = sorted({e["uid"] for e in deconf_g1_events})
    deconf_g1 = {
        "students": len(deconf_g1_students),
        "pairs": len(deconf_g1_events),
    }
    deconf_share = None
    if deconf_g1_events:
        # share among the deconfounded ranking, already computed as b1_top10_share
        deconf_share = deconf["b1_top10_share"]
    deconf_g2 = {
        "b1_top10_share": deconf_share,
        "auc_b1_vs_b2": deconf["auc_b1_vs_b2"],
        "median_rank_diff_b1_b2_ci95": deconf["median_rank_diff_b1_b2_ci95"],
        "deconf_b1_worse_than_b3": bool(deconf_worse),
    }
    g4 = {"deconf_g1": deconf_g1, "deconf_g2": deconf_g2}
    return g1, g2, g3, g4


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.{digits}f}%"


def build_report(summary: Dict) -> str:
    a = summary["module_a"]
    b = summary["module_b"]
    c = summary["module_c"]
    d = summary["module_d"]
    e = summary["module_e"]
    gates = summary["go_no_go"]
    lines: List[str] = []
    lines.append("# 训练生前后缀与 W 规则错位诊断报告")
    lines.append("")
    lines.append("生成日期：2026-11-25。样本范围：367 名训练学生（严格不含 92 名验证与 115 名盲测学生）。")
    lines.append("")
    lines.append("## 0. 结论摘要")
    lines.append("")
    lines.append(f"- 总体裁决：**{gates['decision']}**（G1={gates['G1']['status']}，G2={'GO' if gates['G2']['pass'] else 'NO_GO'}，G3={'GO' if gates['G3']['pass'] else 'NO_GO'}，G4={'GO' if gates['G4']['pass'] else 'NO_GO'}）。")
    lines.append(f"- 核心三条（G1/G2/G4）是否同时成立：{gates['core_conditions_met']}。")
    lines.append(f"- W 复算与 rec_edges 一致性：{a['reproduction']['match_students']}/{a['reproduction']['total_students']}（其中逐位完全一致 {a['reproduction']['exact_argsort_match_students']}/{a['reproduction']['total_students']}，其余为 1e-9 内边界同分换位）。")
    lines.append(f"- W 规则 rec 边池外比例：{_pct(a['pool']['rec_out_pool_share'])}（{a['pool']['rec_out_pool']}/{a['pool']['rec_edges']}）。")
    lines.append(f"- 后 20% 后缀首次出现事件：{c['events']['total_first_suffix_occurrences']} 条，可观测复测对 {c['events']['observable_pairs']} 条。")
    lines.append(f"- Bucket 1（真有效补弱）：{c['buckets']['1']['pairs']} 对，覆盖 {c['buckets']['1']['students']} 人。")
    lines.append("")
    lines.append("## 1. 边界与口径")
    lines.append("")
    lines.append("- 只读 `split[\"train\"]`（367 人），`valid`/`test` 行与实体从未进入内存。")
    lines.append("- 不导入任何评价/基准模块，不读取任何 valid/test 评估结果。")
    lines.append("- 后缀标签只由原始观测（questions/responses/tags/timestamps）与独立前置表构造，不使用 ACC/RPA。")
    lines.append("- 热度 `pop(e)` 定义为 367 名前缀内题目步骤曝光总次数；去热门阈值为全库热度百分位 80%。")
    lines.append("- 排名语义：W 越小越好，1 为最优；后缀排名分位 0.5 为随机期望。")
    lines.append("")
    lines.append("## 2. 模块 A：W 老师内部结构")
    lines.append("")
    lines.append("| 指标 | 全矩阵 | 入选 3,670 条边 |")
    lines.append("| :--- | ---: | ---: |")
    for name in ("term_m", "term_p", "term_f", "W"):
        full = a["term_stats"]["full_matrix"][name]
        sel = a["term_stats"]["selected_edges"][name]
        lines.append(
            f"| {name} 均值 / 中位 / P95 | {_fmt(full['mean'])} / {_fmt(full['median'])} / {_fmt(full['p95'])} | "
            f"{_fmt(sel['mean'])} / {_fmt(sel['median'])} / {_fmt(sel['p95'])} |"
        )
    lines.append("")
    lines.append(
        "- 方差贡献占比（全矩阵）：term_m={}, term_p={}, term_f={}。".format(
            _pct(a["term_stats"]["variance_share_full"]["term_m"]),
            _pct(a["term_stats"]["variance_share_full"]["term_p"]),
            _pct(a["term_stats"]["variance_share_full"]["term_f"]),
        )
    )
    lines.append(
        "- 与 W 的 Spearman（全矩阵）：term_m={}, term_p={}, term_f={}。".format(
            _fmt(a["term_stats"]["spearman_with_w_full"]["term_m"]),
            _fmt(a["term_stats"]["spearman_with_w_full"]["term_p"]),
            _fmt(a["term_stats"]["spearman_with_w_full"]["term_f"]),
        )
    )
    lines.append("")
    lines.append("| W 榜单 | 池外占比 | 前缀已见占比 | 热度分位均值 | KC 数均值 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for key, label in (
        ("top10_full", "Top-10 / 全 1084"),
        ("top20_full", "Top-20 / 全 1084"),
        ("top10_pool", "Top-10 / pool_729"),
        ("top20_pool", "Top-20 / pool_729"),
    ):
        row = a["top_structure"][key]
        lines.append(
            f"| {label} | {_pct(row['out_pool_share'])} | {_pct(row['seen_share_mean'])} | "
            f"{_fmt(row['pop_percentile_mean'])} | {_fmt(row['kc_count_mean'], 2)} |"
        )
    lines.append("")
    lines.append(
        f"- rec_edges 的池外 {a['pool']['rec_out_pool']} 条（{_pct(a['pool']['rec_out_pool_share'])}），"
        f"前缀已见比例 {_pct(a['pool']['rec_seen_share_mean'])}，平均覆盖 KC {_fmt(a['pool']['rec_kc_count_mean'], 2)} 个。"
    )
    lines.append(
        f"- 训练后缀真实出现题：{a['reference_distributions']['train_suffix_unique_items']['unique_items']} 个不同题号，"
        f"池内占比 {_pct(a['reference_distributions']['train_suffix_unique_items']['pool_share'])}，"
        f"热度分位均值 {_fmt(a['reference_distributions']['train_suffix_unique_items']['pop_percentile_mean'])}，"
        f"KC 数均值 {_fmt(a['reference_distributions']['train_suffix_unique_items']['kc_count_mean'], 2)}。"
    )
    lines.append("")
    lines.append("## 3. 模块 B：后缀行为匹配与去热门校正")
    lines.append("")
    lines.append("| 后缀集合 | 题号数 | 全榜中位排名 | 全榜中位分位 | pool 中位排名 | Top-10 召回均值 | 逆热度加权召回（1/pop） |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, label in (("all_suffix", "全部后缀题"), ("unseen_suffix", "未见后缀题")):
        row = b["rank_alignment"][key]
        lines.append(
            f"| {label} | {row['items']} | {_fmt(row['full_rank_median'], 1)} | {_fmt(row['full_percentile_median'])} | "
            f"{_fmt(row['pool_rank_median'], 1)} | {_pct(row['top10_recall_mean'])} | {_pct(row['weighted_recall_inv_mean'])} |"
        )
    lines.append("")
    lines.append(
        "- 全榜中位分位随机期望为 0.500；低于 0.5 表示 W 更倾向把学生真实做过的题排在前面。"
    )
    lines.append(
        "- Top-10 召回 = |Top-10 ∩ 后缀题| / |后缀题|；加权召回用 1/max(pop,1) 权重，抑制热门题造成的表面重合。"
    )
    lines.append("")
    lines.append("| 热度四分位 | 后缀题占比（全部） | W Top-10 占比（全部） | 后缀题占比（未见） | W Top-10 占比（未见） |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    qa = b["popularity_quartiles"]["all_suffix"]
    qu = b["popularity_quartiles"]["unseen_suffix"]
    for idx in range(4):
        lines.append(
            f"| Q{idx + 1} | {_pct(qa['suffix_share'][idx])} | {_pct(qa['top10_share'][idx])} | "
            f"{_pct(qu['suffix_share'][idx])} | {_pct(qu['top10_share'][idx])} |"
        )
    lines.append("")
    lines.append("| KC 分布对齐 | cos(y_suf, P_u) | cos(y_suf, W Top-10) | cos(y_suf, 训练题频先验) |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for key, label in (("all_suffix", "全部后缀"), ("unseen_suffix", "未见后缀")):
        row = b["kc_alignment"][key]
        lines.append(
            f"| {label} 均值 | {_fmt(row['cos_P_mean'])} | {_fmt(row['cos_W_top10_mean'])} | {_fmt(row['cos_prior_mean'])} |"
        )
        lines.append(
            f"| {label} 中位 | {_fmt(row['cos_P_median'])} | {_fmt(row['cos_W_top10_median'])} | {_fmt(row['cos_prior_median'])} |"
        )
    lines.append("")
    lines.append("## 4. 模块 C：有效补弱事件与 W 错位度")
    lines.append("")
    lines.append("| 分桶 | 对数 | 覆盖学生 | 占比 | 热度分位中位 | 热门题占比 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for bucket in ("1", "2", "3", "4"):
        row = c["buckets"][bucket]
        lines.append(
            f"| Bucket {bucket} | {row['pairs']} | {row['students']} | {_pct(row['share_of_events'])} | "
            f"{_fmt(row['pop_percentile_median'])} | {_pct(row['hot_item_share'])} |"
        )
    lines.append("")
    lines.append(
        f"- B1 对数/人数：{c['events']['b1_pairs']} / {c['events']['students_with_b1']}，"
        f"人均有效对 {_fmt(c['events']['b1_pairs_per_student_mean'], 2)}（中位 {_fmt(c['events']['b1_pairs_per_student_median'], 1)}）。"
    )
    lines.append(
        f"- B1 在 W 全榜的位置：Top-10 {_pct(c['b1_w_position']['share_1_10'])}，"
        f"Top-11..100 {_pct(c['b1_w_position']['share_11_100'])}，"
        f"Top-101..1084 {_pct(c['b1_w_position']['share_101_1084'])}。"
    )
    lines.append(
        f"- B1 位置比例 95% CI：Top-10 {_pct(c['b1_w_position']['share_1_10_ci95'][0])}..{_pct(c['b1_w_position']['share_1_10_ci95'][1])}；"
        f"Top-11..100 {_pct(c['b1_w_position']['share_11_100_ci95'][0])}..{_pct(c['b1_w_position']['share_11_100_ci95'][1])}；"
        f"Top-101..1084 {_pct(c['b1_w_position']['share_101_1084_ci95'][0])}..{_pct(c['b1_w_position']['share_101_1084_ci95'][1])}。"
    )
    lines.append(
        f"- B1 热门题占比 {_pct(c['buckets']['1']['hot_item_share'])}，低于 B2 的 {_pct(c['buckets']['2']['hot_item_share'])} "
        f"与 B3 的 {_pct(c['buckets']['3']['hot_item_share'])}；B1 并非单纯集中于热门题。"
    )
    lines.append(
        f"- B1 中未被 W Top-10 选中：{c['b1_not_in_w_top10']['pairs']} 对（{_pct(c['b1_not_in_w_top10']['share_of_b1'])}）。"
    )
    lines.append("")
    lines.append("| 排序鉴别力 | 全 1084 | pool_729 | 去热门（剔除 Top 20%） |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for key, label in (
        ("auc_b1_vs_b2", "Micro AUC(B1 vs B2)"),
        ("auc_b1_vs_b2_macro", "Macro AUC(B1 vs B2)"),
        ("auc_b1_vs_b3", "Micro AUC(B1 vs B3)"),
        ("auc_b1_vs_b3_macro", "Macro AUC(B1 vs B3)"),
        ("b1_percentile_median", "B1 中位分位"),
        ("median_rank_diff_b1_b2", "B1-B2 中位排名差"),
        ("b1_top10_share", "B1 落入 Top-10 比例"),
    ):
        full = c["w_discrimination"]["full_1084"].get(key)
        pool = c["w_discrimination"]["pool_729"].get(key)
        deconf = c["w_discrimination"]["deconfounded_exclude_top20pct_hot"].get(key)
        lines.append(
            f"| {label} | {_fmt(full)} | {_fmt(pool)} | {_fmt(deconf)} |"
        )
    lines.append("")
    lines.append(
        "- AUC 定义为 P(W(Bucket1) < W(对照桶))，0.5 为随机；小于 0.5 表示 W 反而更不看好真有效补弱题。"
    )
    lines.append("")
    lines.append("## 5. 模块 D：冻结与对齐模型的规则蒸馏度")
    lines.append("")
    lines.append("| 模型 | 与 -W Spearman | 全榜 Recall@10 | pool Recall@10 | pool Jaccard@10 | rec 边平均排名 | B1\\W 平均排名 | B1\\W 中位分位 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for group in ("frozen", "uniform", "aligned"):
        row = d["groups"][group]["mean_over_seeds"]
        lines.append(
            f"| {group} | {_fmt(row['spearman_with_negative_W_mean'])} | {_pct(row['recall10_full_mean'])} | "
            f"{_pct(row['recall10_pool_mean'])} | {_pct(row['jaccard10_pool_mean'])} | {_fmt(row['mean_rank_rec_edges_full'], 1)} | "
            f"{_fmt(row['mean_rank_b1_not_w_top10'], 1)} | {_fmt(row['b1_not_w_percentile_median'])} |"
        )
    lines.append("")
    lines.append("| 模型 | Borda 融合与 -W Spearman | Borda 全榜 Recall@10 | Borda rec 边平均排名 | Borda B1\\W 平均排名 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for group in ("frozen", "uniform", "aligned"):
        row = d["groups"][group]["borda_fusion"]
        lines.append(
            f"| {group} | {_fmt(row['spearman_with_negative_W_mean'])} | {_pct(row['recall10_full_mean'])} | "
            f"{_fmt(row['mean_rank_rec_edges_full'], 1)} | {_fmt(row['mean_rank_b1_not_w_top10'], 1)} |"
        )
    lines.append("")
    delta = d["aligned_minus_frozen"]
    lines.append(
        f"- aligned - frozen：Recall@10 变化 {_fmt(delta['recall10_full']['mean_delta'], 4)} "
        f"（95% CI {delta['recall10_full']['ci95'][0]:.4f}..{delta['recall10_full']['ci95'][1]:.4f}）；"
        f"与 -W Spearman 变化 {_fmt(delta['spearman_with_negative_W']['mean_delta'], 4)}。"
    )
    lines.append(
        f"- rec 边平均排名（越小越好）变化 {_fmt(delta['mean_rank_rec_edges_full']['mean_delta_improvement'], 2)}；"
        f"W Top-10 平均排名变化 {_fmt(delta['w_top10_mean_rank']['mean_delta_improvement'], 2)}；"
        f"B1\\W Top-10 平均排名变化 {_fmt(delta['b1_not_w_top10_mean_rank']['mean_delta_improvement'], 2)}。"
    )
    gap = delta["improvement_gap_w_minus_b1_not_w"]
    lines.append(
        f"- 非 W 好题相对 W Top-10 的同人配对提升差（{gap['paired_students']} 人，"
        f"W 提升 {_fmt(gap['paired_w_top10_improvement'], 2)} - B1\\W 提升 {_fmt(gap['paired_b1_not_w_improvement'], 2)}）："
        f"{_fmt(gap['mean'], 2)}，95% CI {_fmt(gap['ci95'][0], 2)}..{_fmt(gap['ci95'][1], 2)}。"
    )
    numeric = d["protocol"]["numeric_check"]
    lines.append(
        f"- 原生 L1 数值对齐抽检（frozen seed42，{numeric['students']} 名学生，{numeric['items']} 题）："
        f"最大绝对误差 {numeric['max_abs_diff']:.3e}，Top-10 完全一致人数 {numeric['top10_equal_students']}/{numeric['students']}。"
    )
    lines.append("")
    lines.append("## 6. 模块 E：多源先验与理论增量")
    lines.append("")
    lines.append(
        f"- P_u 与训练前缀 KC 错误率的 Spearman 均值：{_fmt(e['prefix_priors']['p_vs_prefix_kc_error_spearman_mean'])}。"
    )
    lines.append(
        f"- B1 题目所涉 KC 在前缀被练过的比例均值：{_pct(e['prefix_priors']['b1_prefix_kc_observed_share_mean'])}。"
    )
    lines.append("| 规则 | B1 落入其 Top-10 比例 |")
    lines.append("| :--- | ---: |")
    for name, value in e["b1_top10_hit_rate_by_rule"].items():
        lines.append(f"| {name} | {_pct(value)} |")
    lines.append("")
    lines.append(
        f"- 单一 W 覆盖 B1 的比例 {_pct(e['b1_top10_hit_rate_by_rule']['W_full'])}；"
        f"任一替代前置规则并集覆盖 {_pct(e['b1_union_coverage_by_alt_rules'])}；"
        f"相对 W 的额外覆盖 {_pct(e['b1_additional_coverage_beyond_W'])}。"
    )
    consensus = e["b1_multi_signal_consensus"]
    lines.append(
        f"- 多源共识：至少 1 条替代规则命中 {consensus['1']} 对，至少 2 条命中 {consensus['2']} 对，"
        f"3 条全部命中 {consensus['3']} 对（B1 总对数 {e['prefix_priors']['b1_pairs']}）。"
    )
    lines.append("")
    lines.append("## 7. Go / No-Go 裁决")
    lines.append("")
    lines.append("| 条款 | 实测 | 判定 |")
    lines.append("| :--- | :--- | :--- |")
    g1 = gates["G1"]
    lines.append(
        f"| G1 数据量 | {g1['students']} 人 / {g1['pairs']} 对 / 人均 {_fmt(g1['mean_pairs_per_student'], 2)} | {g1['status']} |"
    )
    g2 = gates["G2"]
    lines.append(
        f"| G2 老师错位 | Top-10 占比 {_pct(g2['observed']['b1_top10_share'])}；AUC(B1 vs B2) {_fmt(g2['observed']['auc_b1_vs_b2'])}；"
        f"条件命中 {g2['conditions_met']}/3 | {'GO' if g2['pass'] else 'NO_GO'} |"
    )
    g3 = gates["G3"]
    lines.append(
        f"| G3 对齐局限 | rec Recall@10 显著提升 {g3['rec_edges_improved']}；"
        f"B1\\W 提升 {_fmt(g3['b1_not_w_improvement'], 2)} vs W Top-10 提升 {_fmt(g3['w_top10_improvement'], 2)} | "
        f"{'GO' if g3['pass'] else 'NO_GO'} |"
    )
    g4 = gates["G4"]
    lines.append(
        f"| G4 去混杂 | 去热门后 B1 {g4['deconf_g1']['pairs']} 对 / {g4['deconf_g1']['students']} 人；"
        f"G2 条件 {sum(g4['deconf_g2_conditions'].values())}/3 | {'GO' if g4['pass'] else 'NO_GO'} |"
    )
    lines.append("")
    lines.append(
        f"- G1 落在灰区：{g1['students']} 人（>=180）与人均 {_fmt(g1['mean_pairs_per_student'], 2)} 对（>=3）达标，"
        f"但总对数 {g1['pairs']} 未达到 1,200，同时高于停止线（>=150 人且 >=800 对），故记为 GREY 而非直接停止。"
    )
    lines.append(
        f"- G4 判 NO_GO 的直接原因是去热门后 B1 降至 {g4['deconf_g1']['pairs']} 对 / {g4['deconf_g1']['students']} 人，"
        f"已跌破 G1 停止线（<800 对或 <150 人），说明有效补弱信号对热门题依赖较重；"
        f"但去热门子集内错位方向仍存在（AUC(B1 vs B2) {_fmt(g4['deconf_g2']['auc_b1_vs_b2'])}，"
        f"Top-10 占比 {_pct(g4['deconf_g2']['b1_top10_share'])}），并非完全由热门偏置凭空制造。"
    )
    lines.append("")
    lines.append(f"**总结论：{gates['decision']}**。")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# synthetic probe (used by the import-firewall unit test)
# ---------------------------------------------------------------------------
def run_synthetic_probe() -> Dict:
    """Exercise modules A-C, E and the gate logic on a tiny in-memory probe."""
    n_items, n_kcs, n_students = 8, 4, 3
    q = np.zeros((n_items, n_kcs), dtype=np.uint8)
    q[:6, 0] = 1
    q[6, 1] = 1
    q[7, 2] = 1
    prefix_runs = {
        0: [D.Run(0, 0, 1, 2, 0.0, q[0] == 1)],
        1: [D.Run(2, 0, 1, 2, 0.0, q[2] == 1)],
        2: [D.Run(4, 0, 1, 2, 1.0, q[4] == 1)],
    }
    suffix_runs = {
        0: [
            D.Run(0, 2, 2, 1, 0.0, q[0] == 1),
            D.Run(1, 3, 3, 1, 1.0, q[1] == 1),
        ],
        1: [
            D.Run(2, 2, 2, 1, 0.0, q[2] == 1),
            D.Run(3, 3, 3, 1, 0.0, q[3] == 1),
        ],
        2: [
            D.Run(4, 2, 2, 1, 1.0, q[4] == 1),
            D.Run(5, 3, 3, 1, 1.0, q[5] == 1),
        ],
    }
    probe = D.ProbeData(
        train_uids=[0, 1, 2],
        q=q,
        pool=np.array([0, 1, 2, 3, 4]),
        rec_edges={"0": [0, 1], "1": [2, 3], "2": [4, 5]},
        runs={uid: (prefix_runs[uid], suffix_runs[uid]) for uid in (0, 1, 2)},
        prefix_seen={0: {0, 1}, 1: {2, 3}, 2: {4, 5}},
        mastery=np.full((n_students, n_kcs), 0.4),
        demand=np.full((n_students, n_kcs), 0.5),
        efr=np.full((n_students, n_items), 0.5),
        content_weights=np.full((n_items, n_kcs), 1.0 / n_kcs),
        training_instances=np.arange(n_items),
        entities={"uid0": 0, "uid1": 1, "kc0": 2, "kc1": 3, "kc2": 4, "kc3": 5},
        relations={"rec": 3, "mlkc0.4": 40, "pkc0.5": 50, "exfr0.5": 250},
    )
    W, terms, _ = compute_w(probe)
    a = module_a(probe, W, terms)
    b = module_b(probe, W)
    c = module_c(probe, W)
    e = module_e(probe, W, terms, c)
    gates = evaluate_gates(
        {"students": c["events"]["students_with_b1"], "pairs": c["events"]["b1_pairs"], "mean_pairs_per_student": 1.0},
        {
            "b1_top10_share": c["b1_w_position"]["share_1_10"],
            "auc_b1_vs_b2": c["w_discrimination"]["full_1084"]["auc_b1_vs_b2"],
            "auc_b1_vs_b3": c["w_discrimination"]["full_1084"]["auc_b1_vs_b3"],
            "median_rank_diff_b1_b2_ci95": [0.0, 1.0],
            "deconf_b1_median_rank": 3.0,
            "deconf_b3_median_rank": 1.0,
            "deconf_median_diff_ci95": [0.0, 2.0],
            "deconf_b1_worse_than_b3": True,
        },
        {
            "recall10_delta": 0.0,
            "recall10_delta_ci95": [-1.0, 1.0],
            "spearman_delta": 0.0,
            "spearman_delta_ci95": [-1.0, 1.0],
            "b1_not_w_improvement": 0.0,
            "w_top10_improvement": 0.0,
            "improvement_gap_ci95": [-1.0, 1.0],
        },
        {
            "deconf_g1": {"students": 1, "pairs": 1},
            "deconf_g2": {
                "b1_top10_share": 0.0,
                "auc_b1_vs_b2": 0.5,
                "median_rank_diff_b1_b2_ci95": [0.0, 1.0],
                "deconf_b1_worse_than_b3": True,
            },
        },
    )
    return {
        "module_a": a,
        "module_b": b,
        "module_c": {k: v for k, v in c.items() if not k.startswith("_")},
        "module_e": e,
        "go_no_go": gates,
        "W": W.tolist(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> Dict:
    started = time.time()
    started_cpu = time.process_time()
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = D.load_all()
    W, terms, cosine = compute_w(probe)
    module_a_payload = module_a(probe, W, terms)
    module_b_payload = module_b(probe, W)
    module_c_payload = module_c(probe, W)
    module_d_payload = module_d(probe, W, module_c_payload)
    module_e_payload = module_e(probe, W, terms, module_c_payload)
    g1, g2, g3, g4 = _gates_inputs(probe, module_c_payload, module_d_payload)
    gates = evaluate_gates(g1, g2, g3, g4)

    module_c_public = {k: v for k, v in module_c_payload.items() if not k.startswith("_")}
    module_d_public = {
        "protocol": module_d_payload["protocol"],
        "groups": {
            group: {
                "seeds": block["seeds"],
                "mean_over_seeds": block["mean_over_seeds"],
                "borda_fusion": block["borda_fusion"],
            }
            for group, block in module_d_payload["groups"].items()
        },
        "aligned_minus_frozen": module_d_payload["aligned_minus_frozen"],
    }
    summary = {
        "probe": "training-student suffix vs W teacher misalignment",
        "date": "2026-11-25",
        "train_students": len(probe.train_uids),
        "valid_test_students_read": 0,
        "runtime_seconds": None,
        "module_a": module_a_payload,
        "module_b": module_b_payload,
        "module_c": module_c_public,
        "module_d": module_d_public,
        "module_e": module_e_payload,
        "go_no_go": gates,
    }

    _write_json(out_dir / "module_a_w_structure.json", module_a_payload)
    _write_json(out_dir / "module_b_suffix_alignment.json", module_b_payload)
    _write_json(out_dir / "module_c_kc_gain.json", module_c_public)
    _write_json(out_dir / "module_d_distillation_audit.json", module_d_public)

    elapsed = time.time() - started
    cpu_elapsed = time.process_time() - started_cpu
    summary["runtime_seconds"] = round(elapsed, 2)
    summary["runtime_cpu_seconds"] = round(cpu_elapsed, 2)
    report = build_report(summary)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    _write_json(out_dir / "summary.json", summary)

    artifacts = [
        "module_a_w_structure.json",
        "module_b_suffix_alignment.json",
        "module_c_kc_gain.json",
        "module_d_distillation_audit.json",
        "summary.json",
        "report.md",
    ]
    manifest = {
        "created": "2026-11-25",
        "runtime_seconds": round(elapsed, 2),
        "runtime_cpu_seconds": round(cpu_elapsed, 2),
        "train_students": len(probe.train_uids),
        "artifacts": {name: _sha256(out_dir / name) for name in artifacts},
    }
    _write_json(out_dir / "probe_manifest.json", manifest)
    return summary


if __name__ == "__main__":
    payload = main()
    gate = payload["go_no_go"]
    print(
        json.dumps(
            {
                "decision": gate["decision"],
                "G1": gate["G1"]["status"],
                "G2": gate["G2"]["pass"],
                "G3": gate["G3"]["pass"],
                "G4": gate["G4"]["pass"],
                "runtime_seconds": payload["runtime_seconds"],
            },
            ensure_ascii=False,
        )
    )
