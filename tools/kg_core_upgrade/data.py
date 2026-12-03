"""Strictly isolated train/valid data, train-only prerequisite DAG, and W_new rec edges."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from tools.embedding_upgrade.data import (
    GRAPH,
    ROOT,
    SEM,
    SOURCE,
    dictionary,
    mixed_rows,
    model_arrays,
    roster,
)
from tools.independent_cognitive_simulators.data import _indices_to_ranges, read_rows

N_KCS = 112
N_ITEMS = 1084


@dataclass
class UpgradeAssets:
    train_uids: List[int]
    valid_uids: List[int]
    q: np.ndarray                   # (1084, 112) uint8
    q_norm: np.ndarray              # (1084, 112) float32 uniform over Q_i
    w_content: np.ndarray           # (1084, 112) float32 train-content normalized (fallback uniform)
    entity_rows: np.ndarray         # sorted global entity ids for train + kc + ex (1563,)
    index: np.ndarray               # global entity id -> local row index (-1 for valid/test)
    train_local_rows: np.ndarray    # (367,) local entity row per train_uids[i]
    kc_local: np.ndarray            # (112,) local entity row
    ex_local: np.ndarray            # (1084,) local entity row
    ex_pos_from_local: np.ndarray   # (1563,) local entity row -> item id 0..1083 (-1 if not ex)
    type_code: np.ndarray           # (1563,) 0=ex, 1=kc, 2=uid
    typed_pools: List[np.ndarray]   # [ex_locals, kc_locals, uid_locals]
    base_triples: np.ndarray        # (M, 3) local_h, rel_id, local_t (mlkc/pkc/exfr/old_rec)
    base_weights: np.ndarray        # (M,) float32
    old_rec_triples: np.ndarray     # (3670, 3)
    state_triples: np.ndarray       # (M_state, 3) mlkc/pkc/exfr triples
    covers_triples: np.ndarray      # (10642, 3) local_ex, rel_covers, local_kc
    covers_weights: np.ndarray      # (10642,) float32 content weight per (ex, kc)
    prereq_triples: np.ndarray      # (P_edges, 3) local_kc_parent, rel_prereq, local_kc_child
    prereq_parents: Dict[int, List[int]]
    prereq_children: Dict[int, List[int]]
    w_new_rec_triples: np.ndarray   # (3670, 3) local_uid, rel_rec, local_ex (legacy W_new Top-10)
    w_v2_cos_triples: np.ndarray    # (3670, 3) local_uid, rel_rec, local_ex (demand cosine * prereq + efr)
    w_v2_fpkc_triples: np.ndarray   # (3670, 3) local_uid, rel_rec, local_ex (D_FPKC + prereq ZPD + gated efr)
    w_v2_dem_triples: np.ndarray    # (3670, 3) local_uid, rel_rec, local_ex (content demand * prereq + gated efr)
    w_v3_h2_triples: np.ndarray     # (3670, 3) top-8 ready old_rec + top-2 W_v2_fpkc
    w_v3_h3_triples: np.ndarray     # (3670, 3) top-7 ready old_rec + top-3 W_v2_fpkc
    w_v3_h5_triples: np.ndarray     # (3670, 3) top-5 ready old_rec + top-5 W_v2_fpkc
    train_pr_ready: np.ndarray      # (367, 1084) train-only DAG parent readiness per (uid, item)
    w_new_active_items: np.ndarray  # items observed in 367 train prefixes (915,)
    ml_train: np.ndarray            # (367, 112) relation id
    pk_train: np.ndarray            # (367, 112) relation id
    fr_train: np.ndarray            # (367, 1084) relation id
    frkc_train: np.ndarray          # (367, 112) relation id mapped to exfr0.00..1.00
    ml_valid: np.ndarray            # (92, 112) relation id
    pk_valid: np.ndarray            # (92, 112) relation id
    fr_valid: np.ndarray            # (92, 1084) relation id
    frkc_valid: np.ndarray          # (92, 112) relation id mapped to exfr0.00..1.00
    rel_rec: int
    rel_covers: int
    rel_prereq: int
    n_relations: int                # 304 base + 2 (covers, prereq) = 306
    train_mastery: np.ndarray       # (367, 112)
    train_demand: np.ndarray        # (367, 112)
    train_efr: np.ndarray           # (367, 1084)
    valid_mastery: np.ndarray       # (92, 112)
    valid_demand: np.ndarray        # (92, 112)


def _read_train_prefix_steps(train_uids: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """Read strictly the 80% prefix steps of the 367 training students only."""
    path = SOURCE / "original_steps.npz"
    ordered = sorted(int(u) for u in train_uids)
    pos = sorted({k for uid in ordered for k in (uid, uid + 1)})
    offsets = read_rows(path, _indices_to_ranges(pos), ("offsets",))["offsets"]
    lookup = dict(zip(pos, offsets))
    cuts = read_rows(path, _indices_to_ranges(ordered), ("cut_steps",))["cut_steps"]
    ranges = [(int(lookup[u]), int(lookup[u] + c)) for u, c in zip(ordered, cuts)]
    vals = read_rows(path, ranges, ("questions", "tags", "responses"))
    qs, ts, ys = vals["questions"], vals["tags"], vals["responses"]

    active_mask = np.zeros(N_ITEMS, dtype=bool)
    prefix_by_uid: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    cursor = 0
    for u, c in zip(ordered, cuts):
        c = int(c)
        q_u = qs[cursor : cursor + c]
        t_u = ts[cursor : cursor + c]
        y_u = ys[cursor : cursor + c]
        cursor += c
        active_mask[q_u] = True
        prefix_by_uid[u] = (t_u, y_u)
    return np.flatnonzero(active_mask), ordered, cuts, prefix_by_uid


def build_train_prereq_dag(
    train_uids: List[int], prefix_by_uid: Dict[int, Tuple[np.ndarray, np.ndarray]]
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], List[Tuple[int, int]]]:
    """Mine asymmetric directed prerequisite DAG strictly from 367 train prefixes."""
    pair_order = np.zeros((N_KCS, N_KCS), dtype=np.int64)
    cond_hi = defaultdict(list)
    cond_lo = defaultdict(list)
    kc_recs = []

    for u in train_uids:
        pt, py = prefix_by_uid[int(u)]
        py = py.astype(np.float64)
        ov = float(py.mean())
        first = {}
        sk = {}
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
        shi = defaultdict(list)
        slo = defaultdict(list)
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
        for p_k, v in shi.items():
            cond_hi[p_k].append((float(np.mean(v)), ov))
        for p_k, v in slo.items():
            cond_lo[p_k].append((float(np.mean(v)), ov))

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

    parents: Dict[int, List[int]] = defaultdict(list)
    children: Dict[int, List[int]] = defaultdict(list)
    edge_list: List[Tuple[int, int]] = []
    for a in range(N_KCS):
        for b in range(N_KCS):
            if a == b:
                continue
            ab, ba = int(pair_order[a, b]), int(pair_order[b, a])
            if ab + ba < 20 or ab / (ab + ba) < 0.65:
                continue
            hi, lo = cond_hi.get((a, b), []), cond_lo.get((a, b), [])
            if len(hi) < 15 or len(lo) < 15:
                continue
            adj = (
                float(np.mean([x[0] for x in hi])) - float(np.mean([x[1] for x in hi]))
            ) - (
                float(np.mean([x[0] for x in lo])) - float(np.mean([x[1] for x in lo]))
            )
            if adj >= 0.05 and imp10[a, b] >= imp01[a, b] + 5 and (imp10[a, b] + 1) / (imp01[a, b] + 1) >= 1.5:
                parents[b].append(a)
                children[a].append(b)
                edge_list.append((a, b))
    return dict(parents), dict(children), edge_list


def compute_w_new_scores(
    q: np.ndarray,
    w_content: np.ndarray,
    mastery: np.ndarray,
    demand: np.ndarray,
    efr: np.ndarray,
    prereq_parents: Dict[int, List[int]],
) -> np.ndarray:
    """Zero-fit cognitive/structural rec teacher (higher = better target).

    Combines prerequisite readiness surplus (parents mastered relative to item KCs),
    timely forgetting (EFR), content-weighted demand alignment (w_i . P_u),
    and a KC-sprawl penalty (-0.3 * log(1 + |Q_i|)).
    """
    q_f = q.astype(np.float64)
    log_kc = np.log1p(q_f.sum(axis=1))  # (1084,)
    mean_mw = mastery @ w_content.T     # (U, 1084)
    demand_dot = demand @ w_content.T   # (U, 1084)

    # For each KC k, prerequisite readiness = mean mastery of its DAG parents (or self if root)
    prereq_kc = np.empty_like(mastery, dtype=np.float64)
    for k in range(N_KCS):
        ps = prereq_parents.get(k)
        if ps:
            prereq_kc[:, k] = mastery[:, ps].mean(axis=1)
        else:
            prereq_kc[:, k] = mastery[:, k]
    q_norm = q_f / q_f.sum(axis=1, keepdims=True)
    pr_ready = prereq_kc @ q_norm.T     # (U, 1084)

    return (pr_ready - mean_mw) + 0.5 * efr + 0.5 * demand_dot - 0.3 * log_kc[None, :]


def compute_w_v2_variants(
    q: np.ndarray,
    w_content: np.ndarray,
    mastery: np.ndarray,
    demand: np.ndarray,
    efr: np.ndarray,
    prereq_parents: Dict[int, List[int]],
) -> Dict[str, np.ndarray]:
    """Compute non-collapsing, demand-gated cognitive rec teachers.

    Zero-fit formulas combining D_FPKC content-demand alignment, train-DAG prerequisite
    readiness (parents mastered), and demand-gated timely forgetting urgency (EFR).
    """
    q_f = q.astype(np.float64)
    q_norm = q_f / q_f.sum(axis=1, keepdims=True)
    mean_mw = mastery @ w_content.T
    dem_w = demand @ w_content.T

    prereq_kc = np.empty_like(mastery, dtype=np.float64)
    for k in range(N_KCS):
        ps = prereq_parents.get(k)
        prereq_kc[:, k] = mastery[:, ps].mean(axis=1) if ps else mastery[:, k]
    pr_ready = prereq_kc @ q_norm.T

    wn = w_content / np.linalg.norm(w_content, axis=1, keepdims=True).clip(min=1e-12)
    pn = demand / np.linalg.norm(demand, axis=1, keepdims=True).clip(min=1e-12)
    cos_d = pn @ wn.T
    dem_gate = np.clip(dem_w / np.maximum(dem_w.max(axis=1, keepdims=True), 1e-8), 0.0, 1.0)

    return {
        "pr_ready": pr_ready,
        "w_v2_cos": cos_d * (0.5 + 0.5 * pr_ready) + 0.15 * cos_d * efr,
        "w_v2_fpkc": -((1.0 - cos_d) ** 2) + 0.25 * cos_d * (pr_ready - mean_mw) + 0.15 * cos_d * efr,
        "w_v2_dem": dem_w * (0.5 + 0.5 * pr_ready) + 0.20 * efr * dem_gate,
    }


def _hybrid_rec_triples(
    old_rec_triples: np.ndarray,
    ex_pos_from_local: np.ndarray,
    train_local_rows: np.ndarray,
    ex_local: np.ndarray,
    rel_rec: int,
    readiness_mat: np.ndarray,
    v2_mat: np.ndarray,
    active_items: np.ndarray,
    k_v2: int,
) -> np.ndarray:
    """Keep top-(10-k_v2) readiness-ranked old_rec items and replace bottom k_v2 with W_v2_fpkc."""
    by_user = {int(ul): [] for ul in train_local_rows.tolist()}
    for u_loc, _, ex_loc in old_rec_triples:
        by_user[int(u_loc)].append(int(ex_pos_from_local[int(ex_loc)]))

    rows = []
    for u_i, u_loc in enumerate(train_local_rows.tolist()):
        old_items = by_user[int(u_loc)]
        # Keep top (10 - k_v2) old items sorted by cognitive readiness + EFR
        old_ranked = sorted(old_items, key=lambda eid: float(readiness_mat[u_i, eid]), reverse=True)
        kept = old_ranked[: max(0, 10 - k_v2)]
        kept_set = set(kept)
        order_v2 = active_items[np.argsort(-v2_mat[u_i, active_items], kind="stable")]
        for eid in order_v2:
            if len(kept) >= 10:
                break
            ieid = int(eid)
            if ieid not in kept_set:
                kept.append(ieid)
                kept_set.add(ieid)
        for eid in kept:
            rows.append((int(u_loc), rel_rec, int(ex_local[eid])))
    return np.asarray(rows, dtype=np.int64)


def _top10_rec_triples(
    score_mat: np.ndarray,
    active_items: np.ndarray,
    train_local_rows: np.ndarray,
    ex_local: np.ndarray,
    rel_rec: int,
) -> np.ndarray:
    rows = []
    for u_i, u_loc in enumerate(train_local_rows.tolist()):
        sub = score_mat[u_i, active_items]
        top10 = active_items[np.argsort(-sub, kind="stable")[:10]]
        for ex_id in top10:
            rows.append((int(u_loc), rel_rec, int(ex_local[ex_id])))
    return np.asarray(rows, dtype=np.int64)


def load_upgrade_assets() -> UpgradeAssets:
    """Load strictly authorized 367 train + 92 valid assets (never touches test)."""
    train_uids, valid_uids = roster()
    allowed_students = {f"uid{u}" for u in train_uids}
    eid = dictionary("entities.dict")
    rid = dictionary("relations.dict")
    rel_rec = int(rid["rec"])
    rel_covers = len(rid)       # 304
    rel_prereq = len(rid) + 1   # 305
    n_relations = len(rid) + 2  # 306

    allowed = {k: v for k, v in eid.items() if not k.startswith("uid") or k in allowed_students}
    entity_rows = np.asarray(sorted(allowed.values()), dtype=np.int64)
    index = np.full(len(eid), -1, dtype=np.int64)
    index[entity_rows] = np.arange(len(entity_rows), dtype=np.int64)
    lookup = {k: int(index[v]) for k, v in allowed.items()}

    type_code = np.empty(len(entity_rows), dtype=np.int64)
    for k, loc in lookup.items():
        type_code[loc] = 2 if k.startswith("uid") else (1 if k.startswith("kc") else 0)
    typed_pools = [np.flatnonzero(type_code == c) for c in range(3)]

    train_local_rows = np.asarray([lookup[f"uid{u}"] for u in train_uids], dtype=np.int64)
    train_row_to_idx = {int(loc): idx for idx, loc in enumerate(train_local_rows)}
    kc_local = np.asarray([lookup[f"kc{k}"] for k in range(N_KCS)], dtype=np.int64)
    ex_local = np.asarray([lookup[f"ex{e}"] for e in range(N_ITEMS)], dtype=np.int64)
    ex_pos_from_local = np.full(len(entity_rows), -1, dtype=np.int64)
    ex_pos_from_local[ex_local] = np.arange(N_ITEMS, dtype=np.int64)

    ml_train = np.full((len(train_uids), N_KCS), -1, dtype=np.int64)
    pk_train = np.full((len(train_uids), N_KCS), -1, dtype=np.int64)
    fr_train = np.full((len(train_uids), N_ITEMS), -1, dtype=np.int64)

    triples = []
    with (GRAPH / "triples.txt").open(encoding="utf-8") as f:
        for line in f:
            h, r, t = line.rstrip("\r\n").split("\t")
            if h not in lookup or t not in lookup:
                raise RuntimeError("Training graph contains non-train entity")
            hi, ri, ti = lookup[h], rid[r], lookup[t]
            if r.startswith("mlkc"):
                ml_train[train_row_to_idx[ti], int(h[2:])] = ri
            elif r.startswith("pkc"):
                pk_train[train_row_to_idx[ti], int(h[2:])] = ri
            elif r.startswith("exfr"):
                fr_train[train_row_to_idx[ti], int(h[2:])] = ri
            triples.append((hi, ri, ti))
    base_triples = np.asarray(triples, dtype=np.int64)
    if len(base_triples) != 483706:
        raise RuntimeError(f"Expected 483706 base triples, got {len(base_triples)}")

    head_freq = Counter((int(h), int(r)) for h, r, t in base_triples)
    tail_freq = Counter((int(r), int(t)) for h, r, t in base_triples)
    base_weights = np.array(
        [1.0 / np.sqrt(head_freq[int(h), int(r)] + tail_freq[int(r), int(t)] + 6) for h, r, t in base_triples],
        dtype=np.float32,
    )
    old_rec_mask = base_triples[:, 1] == rel_rec
    old_rec_triples = base_triples[old_rec_mask]
    state_triples = base_triples[~old_rec_mask]

    q = np.loadtxt(ROOT / "data/processed/kg4ex_algebra/Q.csv", delimiter=",", dtype=np.uint8)
    q_norm = (q / q.sum(axis=1, keepdims=True)).astype(np.float32)
    with np.load(ROOT / "runs/content_local_probe_20261104/content.npz", allow_pickle=False) as cz:
        raw_cw = np.asarray(cz["weights"], dtype=np.float64)
    row_sums = raw_cw.sum(axis=1, keepdims=True)
    w_content = np.where(row_sums > 0, raw_cw / np.where(row_sums > 0, row_sums, 1.0), q_norm).astype(np.float32)

    # Explicit (ex, covers, kc) triples
    ex_ids, kc_ids = np.nonzero(q)
    covers_triples = np.stack([ex_local[ex_ids], np.full(len(ex_ids), rel_covers, dtype=np.int64), kc_local[kc_ids]], axis=1)
    covers_weights = w_content[ex_ids, kc_ids].astype(np.float32)

    # Train-only prefix steps -> active items & 48-node DAG
    active_items, _, _, prefix_by_uid = _read_train_prefix_steps(train_uids)
    prereq_parents, prereq_children, edge_list = build_train_prereq_dag(train_uids, prefix_by_uid)
    prereq_triples = np.asarray(
        [(kc_local[a], rel_prereq, kc_local[b]) for a, b in edge_list], dtype=np.int64
    )

    # Load mastery, demand, EFR, FRKC ONLY for train and valid
    train_mastery = mixed_rows(SOURCE / "baseline_rasch/vectors.npy", train_uids)
    train_demand = mixed_rows(SEM / "vectors/control.npy", train_uids)
    train_efr = mixed_rows(SOURCE / "forgetting_prefix.npz", train_uids, "EFR")
    train_frkc = mixed_rows(SOURCE / "forgetting_prefix.npz", train_uids, "FRKC")

    valid_mastery = mixed_rows(SOURCE / "baseline_rasch/vectors.npy", valid_uids)
    valid_demand = mixed_rows(SEM / "vectors/control.npy", valid_uids)
    valid_efr = mixed_rows(SOURCE / "forgetting_prefix.npz", valid_uids, "EFR")
    valid_frkc = mixed_rows(SOURCE / "forgetting_prefix.npz", valid_uids, "FRKC")

    def to_rel_ids(prefix: str, mat: np.ndarray) -> np.ndarray:
        return np.array([[rid[f"{prefix}{round(float(v), 2)}"] for v in row] for row in mat], dtype=np.int64)

    frkc_train = to_rel_ids("exfr", train_frkc)
    ml_valid = to_rel_ids("mlkc", valid_mastery)
    pk_valid = to_rel_ids("pkc", valid_demand)
    fr_valid = to_rel_ids("exfr", valid_efr)
    frkc_valid = to_rel_ids("exfr", valid_frkc)

    # Build W_new (legacy) and non-collapsing W_v2 rec triples strictly from train-active items (915 items)
    w_new_mat = compute_w_new_scores(
        q, w_content, train_mastery, train_demand, train_efr, prereq_parents
    )
    w_new_rec_triples = _top10_rec_triples(w_new_mat, active_items, train_local_rows, ex_local, rel_rec)
    v2_mats = compute_w_v2_variants(
        q, w_content, train_mastery, train_demand, train_efr, prereq_parents
    )
    w_v2_cos_triples = _top10_rec_triples(v2_mats["w_v2_cos"], active_items, train_local_rows, ex_local, rel_rec)
    w_v2_fpkc_triples = _top10_rec_triples(v2_mats["w_v2_fpkc"], active_items, train_local_rows, ex_local, rel_rec)
    w_v2_dem_triples = _top10_rec_triples(v2_mats["w_v2_dem"], active_items, train_local_rows, ex_local, rel_rec)
    train_pr_ready = v2_mats["pr_ready"]
    readiness_score = train_pr_ready + 0.25 * train_efr
    w_v3_h2_triples = _hybrid_rec_triples(
        old_rec_triples, ex_pos_from_local, train_local_rows, ex_local, rel_rec,
        readiness_score, v2_mats["w_v2_fpkc"], active_items, k_v2=2,
    )
    w_v3_h3_triples = _hybrid_rec_triples(
        old_rec_triples, ex_pos_from_local, train_local_rows, ex_local, rel_rec,
        readiness_score, v2_mats["w_v2_fpkc"], active_items, k_v2=3,
    )
    w_v3_h5_triples = _hybrid_rec_triples(
        old_rec_triples, ex_pos_from_local, train_local_rows, ex_local, rel_rec,
        readiness_score, v2_mats["w_v2_fpkc"], active_items, k_v2=5,
    )

    return UpgradeAssets(
        train_uids=list(train_uids),
        valid_uids=list(valid_uids),
        q=q,
        q_norm=q_norm,
        w_content=w_content,
        entity_rows=entity_rows,
        index=index,
        train_local_rows=train_local_rows,
        kc_local=kc_local,
        ex_local=ex_local,
        ex_pos_from_local=ex_pos_from_local,
        type_code=type_code,
        typed_pools=typed_pools,
        base_triples=base_triples,
        base_weights=base_weights,
        old_rec_triples=old_rec_triples,
        state_triples=state_triples,
        covers_triples=covers_triples,
        covers_weights=covers_weights,
        prereq_triples=prereq_triples,
        prereq_parents=prereq_parents,
        prereq_children=prereq_children,
        w_new_rec_triples=w_new_rec_triples,
        w_v2_cos_triples=w_v2_cos_triples,
        w_v2_fpkc_triples=w_v2_fpkc_triples,
        w_v2_dem_triples=w_v2_dem_triples,
        w_v3_h2_triples=w_v3_h2_triples,
        w_v3_h3_triples=w_v3_h3_triples,
        w_v3_h5_triples=w_v3_h5_triples,
        train_pr_ready=train_pr_ready,
        w_new_active_items=active_items,
        ml_train=ml_train,
        pk_train=pk_train,
        fr_train=fr_train,
        frkc_train=frkc_train,
        ml_valid=ml_valid,
        pk_valid=pk_valid,
        fr_valid=fr_valid,
        frkc_valid=frkc_valid,
        rel_rec=rel_rec,
        rel_covers=rel_covers,
        rel_prereq=rel_prereq,
        n_relations=n_relations,
        train_mastery=train_mastery,
        train_demand=train_demand,
        train_efr=train_efr,
        valid_mastery=valid_mastery,
        valid_demand=valid_demand,
    )
