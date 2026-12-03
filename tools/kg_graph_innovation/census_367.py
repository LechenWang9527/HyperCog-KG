"""DS-10 census: unmined structure and discrete-relation sparsity of the 367-student KG.

Read-only audit over authorized assets only:
  - data/processed/kg4ex_algebra/Q.csv
  - runs/semantic_fpkc_20261113/graphs/control/{triples.txt,entities.dict,relations.dict}
  - runs/content_local_probe_20261104/content.npz
  - runs/cogeer_cms_fpkc_20261102/{original_steps.npz,forgetting_prefix.npz,baseline_rasch/vectors.npy}
  - runs/semantic_fpkc_20261113/vectors/control.npy
  - runs/pkc_step_set_20261029/student_split.json  (train key only)

Every statistic is computed from the 367 training students' 80% prefix and from
graph assets that were already frozen for training. No unauthorized evaluation
split is read or scored, and no existing tool/run/data file is modified.

Run:  "E:\\apps\\Python 3.10\\python.exe" -B tools/kg_graph_innovation/census_367.py
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

Q_PATH = ROOT / "data/processed/kg4ex_algebra/Q.csv"
GRAPH_DIR = ROOT / "runs/semantic_fpkc_20261113/graphs/control"
TRIPLES_PATH = GRAPH_DIR / "triples.txt"
RELATIONS_PATH = GRAPH_DIR / "relations.dict"
CONTENT_PATH = ROOT / "runs/content_local_probe_20261104/content.npz"
STEPS_PATH = ROOT / "runs/cogeer_cms_fpkc_20261102/original_steps.npz"
FORGET_PATH = ROOT / "runs/cogeer_cms_fpkc_20261102/forgetting_prefix.npz"
MASTERY_PATH = ROOT / "runs/cogeer_cms_fpkc_20261102/baseline_rasch/vectors.npy"
DEMAND_PATH = ROOT / "runs/semantic_fpkc_20261113/vectors/control.npy"
SPLIT_PATH = ROOT / "runs/pkc_step_set_20261029/student_split.json"
OUT_PATH = ROOT / "runs/kg_graph_innovation_20261127/census_367.json"

N_KCS = 112
N_ITEMS = 1084
TRAIN_STUDENTS = 367
EXPECTED_TRIPLES = 483706
FAMILIES = ("mlkc", "pkc", "exfr")
N_BINS = 101  # 0.00 .. 1.00


# --------------------------------------------------------------------------- io
def load_train_uids() -> List[int]:
    """Materialize only the train roster; the other split keys are untouched."""
    payload = json.loads(SPLIT_PATH.read_text(encoding="utf-8-sig"))
    train = sorted(int(u) for u in payload["train"])
    if len(train) != TRAIN_STUDENTS or len(set(train)) != TRAIN_STUDENTS:
        raise ValueError("train roster is not 367 unique students")
    return train


def read_q() -> np.ndarray:
    q = np.loadtxt(Q_PATH, delimiter=",", dtype=np.int8)
    if q.shape != (N_ITEMS, N_KCS):
        raise ValueError(f"unexpected Q shape {q.shape}")
    return q


def read_relations() -> Dict[int, str]:
    table: Dict[int, str] = {}
    with RELATIONS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            rid, name = line.rstrip("\n").split("\t")
            table[int(rid)] = name
    if len(table) != 304:
        raise ValueError("expected 304 base relations")
    return table


def family_bin(name: str) -> Tuple[str, int] | None:
    for fam in FAMILIES:
        if name.startswith(fam):
            value = float(name[len(fam):])
            return fam, int(round(value * 100))
    return None


def read_triples() -> Tuple[collections.Counter, int]:
    per_relation: collections.Counter = collections.Counter()
    total = 0
    with TRIPLES_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            _, r, _ = line.rstrip("\n").split("\t")
            per_relation[r] += 1
            total += 1
    return per_relation, total


def load_train_prefix(train_uids: Sequence[int]):
    """Return per-student train-prefix slices (train roster only)."""
    prefix: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    total_steps = 0
    with np.load(STEPS_PATH, allow_pickle=False) as bundle:
        offsets = bundle["offsets"]
        cuts = bundle["cut_steps"]
        for u in train_uids:
            start = int(offsets[u])
            stop = start + int(cuts[u])
            prefix[int(u)] = (
                bundle["questions"][start:stop].copy(),
                bundle["tags"][start:stop].copy(),
                bundle["responses"][start:stop].copy(),
            )
            total_steps += stop - start
    return {"prefix": prefix, "total_steps": int(total_steps)}


# ------------------------------------------------------------------- bin audit
def _pct(values: np.ndarray) -> Dict[str, float]:
    if values.size == 0:
        return {}
    pts = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    out = {f"p{p}": float(np.percentile(values, p)) for p in pts}
    return {k: round(v, 6) for k, v in out.items()}


def _adjacent_filled(counts: np.ndarray) -> int:
    return int(np.sum((counts[:-1] > 0) & (counts[1:] > 0)))


def audit_relation_bins(
    rel_names: Dict[int, str],
    per_relation: collections.Counter,
    total_triples: int,
    frkc: np.ndarray,
) -> Dict[str, object]:
    fam_counts: Dict[str, np.ndarray] = {}
    for fam in FAMILIES:
        arr = np.zeros(N_BINS, dtype=np.int64)
        for name, count in per_relation.items():
            fb = family_bin(name)
            if fb is not None and fb[0] == fam:
                arr[fb[1]] += count
        fam_counts[fam] = arr

    families: Dict[str, object] = {}
    for fam in FAMILIES:
        arr = fam_counts[fam]
        top5 = sorted(range(N_BINS), key=lambda i: (-int(arr[i]), i))[:5]
        families[fam] = {
            "bins_total": N_BINS,
            "triples": int(arr.sum()),
            "nonzero_bins": int(np.sum(arr > 0)),
            "zero_bins": [int(i) for i in np.flatnonzero(arr == 0)],
            "zero_bins_count": int(np.sum(arr == 0)),
            "lt5_bins": int(np.sum(arr < 5)),
            "lt20_bins": int(np.sum(arr < 20)),
            "zero_bin_ratio": round(float(np.mean(arr == 0)), 6),
            "lt5_bin_ratio": round(float(np.mean(arr < 5)), 6),
            "lt20_bin_ratio": round(float(np.mean(arr < 20)), 6),
            "min_bin_count": int(arr.min()),
            "max_bin_count": int(arr.max()),
            "mean_bin_count": round(float(arr.mean()), 6),
            "median_bin_count": float(np.median(arr)),
            "gini": round(float(_gini(arr)), 6),
            "argmax_bin": round(int(np.argmax(arr)) / 100.0, 2),
            "top5_bins": [{"bin": round(i / 100.0, 2), "count": int(arr[i])} for i in top5],
            "adjacent_pairs_total": N_BINS - 1,
            "adjacent_pairs_filled": _adjacent_filled(arr),
            "adjacent_pairs_filled_ratio": round(_adjacent_filled(arr) / (N_BINS - 1), 6),
            "adjacent_unfilled_pairs": [
                [int(i), int(i + 1)] for i in range(N_BINS - 1) if arr[i] == 0 or arr[i + 1] == 0
            ],
        }

    # FRKC discretisation of the 367 training students onto exfr0.00..1.00
    bins = np.clip(np.rint(frkc * 100).astype(np.int64), 0, N_BINS - 1)
    hist = np.bincount(bins.ravel(), minlength=N_BINS)
    exfr = fam_counts["exfr"]
    both = (hist > 0) & (exfr > 0)
    frkc_only = [int(i) for i in np.flatnonzero((hist > 0) & (exfr == 0))]
    exfr_only = [int(i) for i in np.flatnonzero((hist == 0) & (exfr > 0))]
    p = exfr / exfr.sum()
    q = hist / hist.sum()
    m = 0.5 * (p + q)
    js_bits = 0.0
    for dist in (p, q):
        mask = dist > 0
        js_bits += 0.5 * float(np.sum(dist[mask] * np.log2(dist[mask] / m[mask])))
    top5_hist = sorted(range(N_BINS), key=lambda i: (-int(hist[i]), i))[:5]

    return {
        "families": families,
        "total_triples": int(total_triples),
        "relation_bins_total": len(FAMILIES) * N_BINS,
        "rec_edges": int(per_relation.get("rec", 0)),
        "frkc_vs_exfr": {
            "frkc_values_total": int(frkc.size),
            "frkc_bin_nonzero": int(np.sum(hist > 0)),
            "frkc_bin_zero": int(np.sum(hist == 0)),
            "exfr_bin_nonzero": int(np.sum(exfr > 0)),
            "overlap_bins": int(np.sum(both)),
            "overlap_ratio": round(float(np.mean(both)), 6),
            "frkc_only_bins": frkc_only,
            "exfr_only_bins": exfr_only,
            "frkc_adjacent_pairs_filled": _adjacent_filled(hist),
            "exfr_adjacent_pairs_filled": _adjacent_filled(exfr),
            "frkc_adjacent_unfilled_pairs": [
                [int(i), int(i + 1)] for i in range(N_BINS - 1) if hist[i] == 0 or hist[i + 1] == 0
            ],
            "js_divergence_bits": round(js_bits, 6),
            "frkc_entropy_norm": round(_entropy_norm(hist), 6),
            "frkc_value_min": round(float(frkc.min()), 6),
            "frkc_value_max": round(float(frkc.max()), 6),
            "frkc_value_mean": round(float(frkc.mean()), 6),
            "frkc_value_pcts": _pct(frkc.ravel()),
            "frkc_top5_bins": [{"bin": round(i / 100.0, 2), "count": int(hist[i])} for i in top5_hist],
        },
    }


def _gini(arr: np.ndarray) -> float:
    x = np.sort(np.asarray(arr, dtype=np.float64))
    if x.sum() <= 0:
        return 0.0
    n = x.size
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * x)) / (n * x.sum()) - (n + 1) / n)


def _entropy_norm(arr: np.ndarray) -> float:
    p = np.asarray(arr, dtype=np.float64)
    p = p[p > 0] / p.sum()
    if p.size <= 1:
        return 0.0
    return float(-np.sum(p * np.log(p)) / np.log(arr.size))


# ------------------------------------------------------------------- DAG mine
def mine_prereq_dag(
    train_uids: Sequence[int], prefix: Dict[int, Tuple[np.ndarray, np.ndarray]]
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Faithful re-implementation of the train-only prerequisite DAG miner."""
    pair_order = np.zeros((N_KCS, N_KCS), dtype=np.int64)
    cond_hi: Dict[Tuple[int, int], List[Tuple[float, float]]] = collections.defaultdict(list)
    cond_lo: Dict[Tuple[int, int], List[Tuple[float, float]]] = collections.defaultdict(list)
    kc_recs: List[Tuple[float, Dict[int, float]]] = []

    for u in train_uids:
        _, pt, py = prefix[int(u)]
        py = py.astype(np.float64)
        ov = float(py.mean())
        first: Dict[int, int] = {}
        sk: Dict[int, float] = {}
        for k in range(N_KCS):
            ix = np.flatnonzero(pt[:, k])
            if len(ix) > 0:
                first[k] = int(ix[0])
                if len(ix) >= 5:
                    sk[k] = float(py[ix].mean())
        kc_recs.append((ov, sk))
        ks = list(first.keys())
        for i in range(len(ks)):
            ka = ks[i]
            for j in range(i + 1, len(ks)):
                kb = ks[j]
                if first[ka] < first[kb]:
                    pair_order[ka, kb] += 1
                elif first[kb] < first[ka]:
                    pair_order[kb, ka] += 1

        cn = np.zeros(N_KCS, dtype=np.int64)
        cs = np.zeros(N_KCS, dtype=np.float64)
        shi: Dict[Tuple[int, int], List[float]] = collections.defaultdict(list)
        slo: Dict[Tuple[int, int], List[float]] = collections.defaultdict(list)
        for s_i in range(len(py)):
            act = np.flatnonzero(pt[s_i])
            r_i = float(py[s_i])
            if len(act) > 0:
                seen_a = np.flatnonzero(cn >= 3)
                for kb in act:
                    for ka in seen_a:
                        if pt[s_i, ka] == 0:
                            aa = cs[ka] / cn[ka]
                            if aa >= 0.75:
                                shi[(int(ka), int(kb))].append(r_i)
                            elif aa <= 0.55:
                                slo[(int(ka), int(kb))].append(r_i)
            cn[act] += 1
            cs[act] += r_i
        for key, vals in shi.items():
            cond_hi[key].append((float(np.mean(vals)), ov))
        for key, vals in slo.items():
            cond_lo[key].append((float(np.mean(vals)), ov))

    imp10 = np.zeros((N_KCS, N_KCS), dtype=np.int64)
    imp01 = np.zeros((N_KCS, N_KCS), dtype=np.int64)
    for _, sk in kc_recs:
        ks = list(sk.keys())
        for i in range(len(ks)):
            a = ks[i]
            ma = sk[a]
            for j in range(i + 1, len(ks)):
                b = ks[j]
                mb = sk[b]
                if ma >= 0.75 and mb < 0.65:
                    imp10[a, b] += 1
                    imp01[b, a] += 1
                elif mb >= 0.75 and ma < 0.65:
                    imp01[a, b] += 1
                    imp10[b, a] += 1

    edges: List[Tuple[int, int]] = []
    for a in range(N_KCS):
        for b in range(N_KCS):
            if a == b:
                continue
            ab, ba = int(pair_order[a, b]), int(pair_order[b, a])
            if ab + ba < 20 or ab / (ab + ba) < 0.65:
                continue
            hi = cond_hi.get((a, b), [])
            lo = cond_lo.get((a, b), [])
            if len(hi) < 15 or len(lo) < 15:
                continue
            adj = (float(np.mean([x[0] for x in hi])) - float(np.mean([x[1] for x in hi]))) - (
                float(np.mean([x[0] for x in lo])) - float(np.mean([x[1] for x in lo]))
            )
            if adj >= 0.05 and imp10[a, b] >= imp01[a, b] + 5 and (imp10[a, b] + 1) / (imp01[a, b] + 1) >= 1.5:
                edges.append((a, b))
    nodes = sorted({x for e in edges for x in e})
    return edges, nodes


# ------------------------------------------------------------ coverage audits
def audit_q_coverage(q: np.ndarray) -> Dict[str, object]:
    kc_per_item = q.sum(axis=1).astype(np.int64)
    items_per_kc = q.sum(axis=0).astype(np.int64)
    hist = np.bincount(kc_per_item, minlength=int(kc_per_item.max()) + 1)
    return {
        "items": int(q.shape[0]),
        "kcs": int(q.shape[1]),
        "nonzero_entries": int(q.sum()),
        "density_ratio": round(float(q.mean()), 6),
        "items_per_kc": {
            "min": int(items_per_kc.min()),
            "max": int(items_per_kc.max()),
            "mean": round(float(items_per_kc.mean()), 6),
            "median": float(np.median(items_per_kc)),
            "pcts": _pct(items_per_kc),
            "zero_count": int(np.sum(items_per_kc == 0)),
            "lt5_count": int(np.sum(items_per_kc < 5)),
            "lt10_count": int(np.sum(items_per_kc < 10)),
            "ge100_count": int(np.sum(items_per_kc >= 100)),
        },
        "kc_per_item": {
            "min": int(kc_per_item.min()),
            "max": int(kc_per_item.max()),
            "mean": round(float(kc_per_item.mean()), 6),
            "median": float(np.median(kc_per_item)),
            "variance": round(float(kc_per_item.var()), 6),
            "pcts": _pct(kc_per_item),
            "eq1_count": int(np.sum(kc_per_item == 1)),
            "le2_count": int(np.sum(kc_per_item <= 2)),
            "ge10_count": int(np.sum(kc_per_item >= 10)),
            "histogram": [int(x) for x in hist],
        },
    }


def audit_isolated(
    q: np.ndarray,
    dag_nodes: Sequence[int],
    dag_edges: Sequence[Tuple[int, int]],
    kc_students: np.ndarray,
    kc_steps: np.ndarray,
    mastery: np.ndarray,
    demand: np.ndarray,
) -> Dict[str, object]:
    items_per_kc = q.sum(axis=0).astype(np.int64)
    co = q.T.astype(np.float64) @ q.astype(np.float64)  # (112, 112)
    dag_set = set(int(x) for x in dag_nodes)
    isolated = [k for k in range(N_KCS) if k not in dag_set]

    pmi = np.zeros((N_KCS, N_KCS), dtype=np.float64)
    jac = np.zeros((N_KCS, N_KCS), dtype=np.float64)
    for a in range(N_KCS):
        for b in range(N_KCS):
            if a == b or co[a, b] <= 0:
                continue
            pa = items_per_kc[a] / N_ITEMS
            pb = items_per_kc[b] / N_ITEMS
            pmi[a, b] = np.log((co[a, b] / N_ITEMS) / (pa * pb))
            jac[a, b] = co[a, b] / (items_per_kc[a] + items_per_kc[b] - co[a, b])

    details = []
    for k in isolated:
        if dag_set:
            partner = max(dag_set, key=lambda d: (jac[k, d], -d))
            best_jac = float(jac[k, partner])
            best_pmi = float(pmi[k, partner])
        else:
            partner, best_jac, best_pmi = -1, 0.0, 0.0
        details.append(
            {
                "kc": int(k),
                "items": int(items_per_kc[k]),
                "train_students": int(kc_students[k]),
                "train_steps": int(kc_steps[k]),
                "best_dag_partner": int(partner),
                "best_jaccard": round(best_jac, 6),
                "best_pmi": round(best_pmi, 6),
                "mean_mastery": round(float(mastery[:, k].mean()), 6),
                "mean_demand": round(float(demand[:, k].mean()), 6),
            }
        )

    def linkable(pmi_th: float, jac_th: float) -> int:
        return sum(1 for d in details if d["best_jaccard"] >= jac_th and d["best_pmi"] >= pmi_th)

    zero_overlap = [d["kc"] for d in details if d["best_jaccard"] == 0.0]
    dag_stats = {
        "mean_items": round(float(items_per_kc[dag_nodes].mean()), 6) if dag_nodes else 0.0,
        "mean_train_students": round(float(kc_students[dag_nodes].mean()), 6) if dag_nodes else 0.0,
        "mean_train_steps": round(float(kc_steps[dag_nodes].mean()), 6) if dag_nodes else 0.0,
        "mean_mastery": round(float(mastery[:, list(dag_nodes)].mean()), 6) if dag_nodes else 0.0,
        "mean_demand": round(float(demand[:, list(dag_nodes)].mean()), 6) if dag_nodes else 0.0,
    }
    iso_stats = {
        "mean_items": round(float(np.mean([d["items"] for d in details])), 6),
        "mean_train_students": round(float(np.mean([d["train_students"] for d in details])), 6),
        "mean_train_steps": round(float(np.mean([d["train_steps"] for d in details])), 6),
        "mean_mastery": round(float(np.mean([d["mean_mastery"] for d in details])), 6),
        "mean_demand": round(float(np.mean([d["mean_demand"] for d in details])), 6),
        "never_taught_kcs": [d["kc"] for d in details if d["train_students"] == 0],
    }
    return {
        "kcs": N_KCS,
        "dag_kcs": len(dag_nodes),
        "dag_edges": len(dag_edges),
        "isolated_kcs": len(isolated),
        "isolated_with_zero_q_overlap": zero_overlap,
        "isolated_zero_overlap_count": len(zero_overlap),
        "best_jaccard_pcts": _pct(np.array([d["best_jaccard"] for d in details])),
        "best_pmi_pcts": _pct(np.array([d["best_pmi"] for d in details])),
        "linkable_counts": {
            "pmi_ge_1.0_jaccard_ge_0.10": linkable(1.0, 0.10),
            "pmi_ge_0.5_jaccard_ge_0.05": linkable(0.5, 0.05),
            "pmi_ge_0.3_jaccard_ge_0.03": linkable(0.3, 0.03),
            "jaccard_ge_0.05": sum(1 for d in details if d["best_jaccard"] >= 0.05),
            "jaccard_ge_0.10": sum(1 for d in details if d["best_jaccard"] >= 0.10),
        },
        "dag_profile": dag_stats,
        "isolated_profile": iso_stats,
        "isolated_details": details,
    }


# --------------------------------------------------------- item / content stats
def audit_items(
    item_steps: np.ndarray,
    item_pos: np.ndarray,
    item_users: np.ndarray,
) -> Dict[str, object]:
    seen = item_steps > 0
    p_item = np.full(N_ITEMS, np.nan)
    p_item[seen] = item_pos[seen] / item_steps[seen]
    seen_p = p_item[seen]
    return {
        "items": N_ITEMS,
        "never_seen": int(np.sum(~seen)),
        "seen": int(np.sum(seen)),
        "ge10_steps": int(np.sum(item_steps >= 10)),
        "ge30_steps": int(np.sum(item_steps >= 30)),
        "step_count": {
            "max": int(item_steps.max()),
            "median_seen": float(np.median(item_steps[seen])),
            "pcts_seen": _pct(item_steps[seen]),
        },
        "student_count": {
            "min_seen": int(item_users[seen].min()),
            "max_seen": int(item_users[seen].max()),
            "median_seen": float(np.median(item_users[seen])),
            "ge10_students": int(np.sum(item_users >= 10)),
        },
        "p_item": {
            "min": round(float(np.nanmin(seen_p)), 6),
            "max": round(float(np.nanmax(seen_p)), 6),
            "mean": round(float(np.nanmean(seen_p)), 6),
            "variance": round(float(np.nanvar(seen_p)), 6),
            "std": round(float(np.nanstd(seen_p)), 6),
            "pcts": _pct(seen_p),
            "zero_pass_items": int(np.sum(seen_p == 0.0)),
            "full_pass_items": int(np.sum(seen_p == 1.0)),
        },
        "item_step_counts": [int(x) for x in item_steps],
        "item_pass_rates": [None if np.isnan(x) else round(float(x), 6) for x in p_item],
    }


def audit_content(q: np.ndarray) -> Dict[str, object]:
    payload = np.load(CONTENT_PATH, allow_pickle=False)
    weights = np.asarray(payload["weights"], dtype=np.float32)
    if weights.shape != (N_ITEMS, N_KCS):
        raise ValueError(f"unexpected content shape {weights.shape}")
    norm = np.linalg.norm(weights, axis=1, keepdims=True)
    unit = weights / np.maximum(norm, 1e-12)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -1.0)
    top5 = np.sort(sim, axis=1)[:, -5:]
    top10 = np.sort(sim, axis=1)[:, -10:]
    per_item_top5 = top5.mean(axis=1)
    iu = np.triu_indices(N_ITEMS, 1)
    upper = sim[iu]
    pairs_total = int(upper.size)
    return {
        "definition": "cosine on train-content weights, diagonal excluded",
        "pairs_total": pairs_total,
        "zero_norm_items": int(np.sum(norm.ravel() <= 1e-12)),
        "top5_mean": round(float(top5.mean()), 6),
        "top10_mean": round(float(top10.mean()), 6),
        "per_item_top5_mean_pcts": _pct(per_item_top5),
        "per_item_top5_mean_min": round(float(per_item_top5.min()), 6),
        "per_item_top5_mean_max": round(float(per_item_top5.max()), 6),
        "pairs_gt_0.7": int(np.sum(upper > 0.7)),
        "pairs_gt_0.8": int(np.sum(upper > 0.8)),
        "pairs_gt_0.9": int(np.sum(upper > 0.9)),
        "pairs_gt_0.7_ratio": round(float(np.mean(upper > 0.7)), 6),
        "pairs_gt_0.8_ratio": round(float(np.mean(upper > 0.8)), 6),
        "pairs_gt_0.9_ratio": round(float(np.mean(upper > 0.9)), 6),
        "similarity_pcts": _pct(upper),
        "items_with_top1_gt_0.8": int(np.sum(top5[:, -1] > 0.8)),
        "items_with_top1_gt_0.7": int(np.sum(top5[:, -1] > 0.7)),
    }


# ------------------------------------------------------------- transitions
def _runs(q: np.ndarray, y: np.ndarray) -> List[Tuple[int, float]]:
    if len(q) == 0:
        return []
    cut = np.flatnonzero(q[1:] != q[:-1]) + 1
    starts = np.concatenate(([0], cut))
    stops = np.concatenate((cut, [len(q)]))
    return [(int(q[a]), float(y[a:b].mean())) for a, b in zip(starts, stops)]


def audit_transitions(
    train_uids: Sequence[int],
    prefix: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    q: np.ndarray,
    item_steps: np.ndarray,
    item_pos: np.ndarray,
) -> Dict[str, object]:
    same_kc = (q.astype(np.float32) @ q.T.astype(np.float32)) > 0
    counters: collections.Counter = collections.Counter()
    scaffold: collections.Counter = collections.Counter()
    runs_total = 0
    for u in train_uids:
        qs, _, ys = prefix[int(u)]
        seq = _runs(qs, ys)
        runs_total += len(seq)
        for (ia, aa), (ib, ab) in zip(seq, seq[1:]):
            counters[(ia, ib)] += 1
            if ia != ib and same_kc[ia, ib] and aa < 0.5 and ab >= 0.8:
                scaffold[(ia, ib)] += 1

    p_item = np.full(N_ITEMS, np.nan)
    seen = item_steps > 0
    p_item[seen] = item_pos[seen] / item_steps[seen]
    difficulty = 1.0 - p_item

    trans_total = int(sum(counters.values()))
    same_kc_trans = sum(c for (a, b), c in counters.items() if same_kc[a, b])
    scaf_pairs = [(a, b) for a, b in scaffold if seen[a] and seen[b]]
    deltas = np.array([difficulty[b] - difficulty[a] for a, b in scaf_pairs], dtype=np.float64)
    harder_ratio = float(np.mean(deltas > 0)) if deltas.size else 0.0
    return {
        "runs_total": int(runs_total),
        "transitions_total": trans_total,
        "unique_pairs": len(counters),
        "same_kc_transition_ratio": round(same_kc_trans / max(trans_total, 1), 6),
        "repeat_pair_ratio": round(1.0 - len(counters) / max(trans_total, 1), 6),
        "scaffold_edge_count": len(scaffold),
        "scaffold_occurrences": int(sum(scaffold.values())),
        "scaffold_harder_target_ratio": round(harder_ratio, 6),
        "scaffold_mean_df_start": round(float(np.mean([difficulty[a] for a, _ in scaf_pairs])), 6) if scaf_pairs else 0.0,
        "scaffold_mean_df_target": round(float(np.mean([difficulty[b] for _, b in scaf_pairs])), 6) if scaf_pairs else 0.0,
        "scaffold_mean_delta_df": round(float(deltas.mean()), 6) if deltas.size else 0.0,
        "scaffold_delta_df_pcts": _pct(deltas) if deltas.size else {},
        "scaffold_top_pairs": [
            {"src": int(a), "dst": int(b), "count": int(c)} for (a, b), c in scaffold.most_common(10)
        ],
        "definition": "run = consecutive same-item steps collapsed; df = 1 - empirical pass rate",
    }


# --------------------------------------------------------------------- ZPD
def audit_zpd(
    per_relation_triples: collections.Counter,
    p_student: Dict[int, float],
    item_steps: np.ndarray,
    item_pos: np.ndarray,
) -> Dict[str, object]:
    p_item = np.full(N_ITEMS, np.nan)
    seen = item_steps > 0
    p_item[seen] = item_pos[seen] / item_steps[seen]
    global_mean = float(np.mean(p_item[seen]))

    gap_abs: List[float] = []
    gap_signed: List[float] = []
    null_abs: List[float] = []
    rec_items: collections.Counter = collections.Counter()
    unseen_edges = 0
    with TRIPLES_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            s, r, o = line.rstrip("\n").split("\t")
            if r != "rec":
                continue
            uid = int(s[3:])
            ex = int(o[2:])
            if uid not in p_student:
                continue
            rec_items[ex] += 1
            if np.isnan(p_item[ex]):
                unseen_edges += 1
                continue
            d = p_student[uid] - p_item[ex]
            gap_signed.append(d)
            gap_abs.append(abs(d))
            null_abs.append(abs(p_student[uid] - global_mean))

    abs_arr = np.asarray(gap_abs, dtype=np.float64)
    signed_arr = np.asarray(gap_signed, dtype=np.float64)
    null_gap = float(np.mean(null_abs)) if null_abs else 0.0
    stu = np.asarray(list(p_student.values()), dtype=np.float64)
    return {
        "rec_edges": len(gap_abs),
        "rec_edges_all": int(per_relation_triples.get("rec", 0)),
        "rec_unseen_item_edges": int(unseen_edges),
        "rec_unseen_item_ratio": round(unseen_edges / max(int(per_relation_triples.get("rec", 0)), 1), 6),
        "rec_unique_items": len(rec_items),
        "p_student": {
            "min": round(float(stu.min()), 6),
            "max": round(float(stu.max()), 6),
            "mean": round(float(stu.mean()), 6),
            "variance": round(float(stu.var()), 6),
            "pcts": _pct(stu),
        },
        "global_mean_p_item": round(global_mean, 6),
        "abs_gap_mean": round(float(abs_arr.mean()), 6),
        "abs_gap_median": round(float(np.median(abs_arr)), 6),
        "abs_gap_pcts": _pct(abs_arr),
        "signed_gap_mean": round(float(signed_arr.mean()), 6),
        "signed_gap_median": round(float(np.median(signed_arr)), 6),
        "harder_than_student_ratio": round(float(np.mean(signed_arr > 0.2)), 6),
        "easier_than_student_ratio": round(float(np.mean(signed_arr < -0.2)), 6),
        "within_0.1_ratio": round(float(np.mean(abs_arr <= 0.1)), 6),
        "within_0.2_ratio": round(float(np.mean(abs_arr <= 0.2)), 6),
        "null_abs_gap_mean": round(null_gap, 6),
        "definition": "signed = p_student(prefix accuracy) - p_item; >0 means the recommended item is harder than the student's level",
    }


# -------------------------------------------------------------------- driver
def run_census() -> Dict[str, object]:
    train_uids = load_train_uids()
    q = read_q()
    rel_names = read_relations()
    per_relation, total_triples = read_triples()
    if total_triples != EXPECTED_TRIPLES:
        raise ValueError(f"triple total {total_triples} != {EXPECTED_TRIPLES}")

    steps = load_train_prefix(train_uids)
    prefix = steps["prefix"]
    if steps["total_steps"] <= 0:
        raise ValueError("empty train prefix")

    with np.load(FORGET_PATH, allow_pickle=False) as forget:
        frkc = np.asarray(forget["FRKC"][train_uids], dtype=np.float64)

    mastery_all = np.load(MASTERY_PATH, mmap_mode="r")
    demand_all = np.load(DEMAND_PATH, mmap_mode="r")
    mastery = np.asarray(mastery_all[train_uids], dtype=np.float64)
    demand = np.asarray(demand_all[train_uids], dtype=np.float64)

    # KC-level train exposure
    kc_students = np.zeros(N_KCS, dtype=np.int64)
    kc_steps = np.zeros(N_KCS, dtype=np.int64)
    item_steps = np.zeros(N_ITEMS, dtype=np.int64)
    item_pos = np.zeros(N_ITEMS, dtype=np.int64)
    item_users = np.zeros(N_ITEMS, dtype=np.int64)
    p_student: Dict[int, float] = {}
    for u in train_uids:
        qs, tags, ys = prefix[int(u)]
        kc_students += (tags.sum(axis=0) > 0).astype(np.int64)
        kc_steps += tags.sum(axis=0).astype(np.int64)
        item_steps += np.bincount(qs, minlength=N_ITEMS)
        item_pos += np.bincount(qs[ys == 1], minlength=N_ITEMS)
        item_users[np.unique(qs)] += 1
        p_student[int(u)] = float(ys.mean())

    edges, dag_nodes = mine_prereq_dag(train_uids, prefix)

    rel_audit = audit_relation_bins(rel_names, per_relation, total_triples, frkc)
    q_audit = audit_q_coverage(q)
    gap_audit = audit_isolated(q, dag_nodes, edges, kc_students, kc_steps, mastery, demand)
    item_audit = audit_items(item_steps, item_pos, item_users)
    content_audit = audit_content(q)
    trans_audit = audit_transitions(
        train_uids, prefix, q, item_steps, item_pos,
    )
    zpd_audit = audit_zpd(per_relation, p_student, item_steps, item_pos)

    fam_totals = {fam: int(rel_audit["families"][fam]["triples"]) for fam in FAMILIES}
    census = {
        "meta": {
            "task": "DS-10 367-train KG unmined-structure census",
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "scope": "367 training students, 80% prefix only; authorized assets only",
            "numpy": np.__version__,
        },
        "counts": {
            "train_uids_used": len(train_uids),
            "train_prefix_steps": steps["total_steps"],
            "total_triples": int(total_triples),
            "triples_by_family": fam_totals,
            "rec_edges": int(per_relation.get("rec", 0)),
            "relation_strings_in_file": len(per_relation),
        },
        "relation_bin_audit": rel_audit,
        "q_coverage": q_audit,
        "structural_gap": gap_audit,
        "item_statistics": item_audit,
        "content_topology": content_audit,
        "item_transitions": trans_audit,
        "zpd_match": zpd_audit,
    }

    # invariants (also asserted by the unit test through the JSON)
    assert census["counts"]["train_uids_used"] == TRAIN_STUDENTS
    assert sum(fam_totals.values()) + census["counts"]["rec_edges"] == EXPECTED_TRIPLES
    assert gap_audit["isolated_kcs"] + gap_audit["dag_kcs"] == N_KCS
    return census


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="367-train KG census")
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args(argv)

    census = run_census()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(census, ensure_ascii=False, indent=1), encoding="utf-8")

    rel = census["relation_bin_audit"]["families"]
    gap = census["structural_gap"]
    print(
        "census ok | triples={} | mlkc/pkc/exfr zero bins={}/{}/{} | dag={} isolated={} "
        "linkable={} | unseen items={} | scaffold={} | |ZPD|={:.3f}".format(
            census["counts"]["total_triples"],
            rel["mlkc"]["zero_bins_count"],
            rel["pkc"]["zero_bins_count"],
            rel["exfr"]["zero_bins_count"],
            gap["dag_kcs"], gap["isolated_kcs"],
            gap["linkable_counts"]["pmi_ge_1.0_jaccard_ge_0.10"],
            census["item_statistics"]["never_seen"],
            census["item_transitions"]["scaffold_edge_count"],
            census["zpd_match"]["abs_gap_mean"],
        )
    )
    print(f"json: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
