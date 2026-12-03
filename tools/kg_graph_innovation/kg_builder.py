"""Strictly 367-train KG construction upgrades: concept co-occurrence, item topology, difficulty anchors, and ZPD rec edges."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from tools.embedding_upgrade.data import SOURCE, history, mixed_rows
from tools.independent_cognitive_simulators.data import _indices_to_ranges, read_rows
from tools.kg_core_upgrade.data import N_ITEMS, N_KCS, UpgradeAssets, load_upgrade_assets

N_LVL_BINS = 21  # 0.00, 0.05, ..., 1.00
REL_KCFR_START = 306  # 306..406 (101 bins)
REL_COREQ = 407
REL_SUBSET = 408
REL_SIM_CONTENT = 409
REL_SCAFFOLD = 410
REL_SEQ_PROG = 411
REL_HAS_DIFF = 412
REL_AT_ABILITY = 413
REL_COG_PEER = 414
N_EXT_RELATIONS = 415


@dataclass
class InnovationAssets:
    base: UpgradeAssets
    # Extended entity universe: base 1563 + 21 difficulty/ability level anchors = 1584
    n_ext_entities: int
    lvl_local: np.ndarray               # (21,) local entity ids 1563..1583
    ext_type_code: np.ndarray           # (1584,) 0=ex, 1=kc, 2=uid, 3=lvl
    ext_typed_pools: List[np.ndarray]
    # Dedicated kcfr (306..406) mappings & triples
    kcfr_train_rel: np.ndarray          # (367, 112) in 306..406
    kcfr_valid_rel: np.ndarray          # (92, 112) in 306..406
    kcfr_triples: np.ndarray            # (41104, 3) (kc_local, kcfr_rel, uid_local)
    shared_exfr_kc_triples: np.ndarray  # (41104, 3) (kc_local, exfr_rel, uid_local)
    # Denoised covers (prunes dead zero-weight Q links on 915 train-active items)
    denoised_covers_triples: np.ndarray
    denoised_covers_weights: np.ndarray
    # Multi-relational concept edges (bridging 64 orphan KCs)
    coreq_triples: np.ndarray
    coreq_weights: np.ndarray
    subset_triples: np.ndarray
    # Exercise-exercise topology
    sim_content_triples: np.ndarray
    sim_content_weights: np.ndarray
    scaffold_triples: np.ndarray
    scaffold_weights: np.ndarray
    seq_prog_triples: np.ndarray
    seq_prog_weights: np.ndarray
    # Empirical Bayes item difficulty & student prefix ability level anchors
    p_item_bayes: np.ndarray            # (1084,) strictly from 367 train prefixes
    p_train_stu: np.ndarray             # (367,) train prefix pass rates
    p_valid_stu: np.ndarray             # (92,) valid prefix pass rates from authorized history()
    train_item_steps: np.ndarray        # (1084,) strictly 367 train prefix step counts
    has_diff_triples: np.ndarray        # (1084, 3) (ex_local, REL_HAS_DIFF, lvl_local)
    at_ability_triples: np.ndarray      # (367, 3) (uid_local, REL_AT_ABILITY, lvl_local)
    valid_ability_lvl_local: np.ndarray # (92,) local entity ids 1563..1583
    # Cognitive peer homophily (EdGCL-style train-only peers)
    cog_peer_triples: np.ndarray        # (uid_a, REL_COG_PEER, uid_b)
    cog_peer_weights: np.ndarray
    # Pedagogical ZPD + Prereq rec edge variants
    zpd_reweight_factors: np.ndarray    # (3670,) weight factors for old_rec_triples
    zpd_hybrid1_triples: np.ndarray     # (3670, 3) top-9 ready/ZPD old_rec + top-1 W_ped
    zpd_hybrid2_triples: np.ndarray     # (3670, 3) top-8 ready/ZPD old_rec + top-2 W_ped
    zpd_hybrid3_triples: np.ndarray     # (3670, 3) top-7 ready/ZPD old_rec + top-3 W_ped
    zpd_pure_triples: np.ndarray        # (3670, 3) W_pedagogical Top-10 from active items
    stats: Dict[str, int]


def _read_train_prefix_sequences(train_uids: List[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Read strictly the 80% prefix (questions, tags, responses) of the 367 training students."""
    path = SOURCE / "original_steps.npz"
    ordered = sorted(int(u) for u in train_uids)
    pos = sorted({k for uid in ordered for k in (uid, uid + 1)})
    offsets = read_rows(path, _indices_to_ranges(pos), ("offsets",))["offsets"]
    lookup = dict(zip(pos, offsets))
    cuts = read_rows(path, _indices_to_ranges(ordered), ("cut_steps",))["cut_steps"]
    ranges = [(int(lookup[u]), int(lookup[u] + c)) for u, c in zip(ordered, cuts)]
    vals = read_rows(path, ranges, ("questions", "tags", "responses"))
    qs, ts, ys = vals["questions"], vals["tags"], vals["responses"]
    out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    cursor = 0
    for u, c in zip(ordered, cuts):
        c = int(c)
        out[u] = (qs[cursor : cursor + c], ts[cursor : cursor + c], ys[cursor : cursor + c])
        cursor += c
    return out


def _collapse_runs_with_acc(qs: np.ndarray, ys: np.ndarray) -> List[Tuple[int, float]]:
    if len(qs) == 0:
        return []
    cuts = np.flatnonzero(np.diff(qs) != 0) + 1
    begins = np.r_[0, cuts]
    ends = np.r_[cuts, len(qs)]
    return [(int(qs[b]), float(ys[b:e].mean())) for b, e in zip(begins, ends)]


def _level_bin_index(p: float) -> int:
    return int(np.clip(np.rint(float(p) * (N_LVL_BINS - 1)), 0, N_LVL_BINS - 1))


def load_innovation_assets() -> InnovationAssets:
    """Construct all PT-KG structural, topological, and difficulty-anchored graph components."""
    base = load_upgrade_assets()
    n_base = len(base.entity_rows)  # 1563
    n_ext = n_base + N_LVL_BINS     # 1584
    lvl_local = np.arange(n_base, n_ext, dtype=np.int64)
    ext_type_code = np.empty(n_ext, dtype=np.int64)
    ext_type_code[:n_base] = base.type_code
    ext_type_code[n_base:] = 3
    ext_typed_pools = [np.flatnonzero(ext_type_code == c) for c in range(4)]

    # 1. Dedicated kcfr relation mapping (306..406) from train/valid FRKC
    # Base frkc_train/valid use exfr0.00..1.00 indices (202..302); shift by +(306 - 202) = +104
    kcfr_shift = REL_KCFR_START - 202
    kcfr_train_rel = base.frkc_train + kcfr_shift
    kcfr_valid_rel = base.frkc_valid + kcfr_shift
    kcfr_rows, shared_rows = [], []
    for u_i, u_loc in enumerate(base.train_local_rows.tolist()):
        for k in range(N_KCS):
            kc_loc = int(base.kc_local[k])
            kcfr_rows.append((kc_loc, int(kcfr_train_rel[u_i, k]), int(u_loc)))
            shared_rows.append((kc_loc, int(base.frkc_train[u_i, k]), int(u_loc)))
    kcfr_triples = np.asarray(kcfr_rows, dtype=np.int64)
    shared_exfr_kc_triples = np.asarray(shared_rows, dtype=np.int64)

    # 2. Denoised covers: drop zero-weight dead Q entries on active items while keeping unseen fallback
    with np.load("runs/content_local_probe_20261104/content.npz", allow_pickle=False) as cz:
        raw_cw = np.asarray(cz["weights"], dtype=np.float64)
    active_cw_mask = raw_cw.sum(axis=1) > 0
    kc_pos_map = {int(loc): k for k, loc in enumerate(base.kc_local.tolist())}
    keep_cov = []
    keep_cw = []
    q_f = base.q.astype(np.float64)
    for idx, (ex_loc, rel_c, kc_loc) in enumerate(base.covers_triples):
        ex_id = int(base.ex_pos_from_local[int(ex_loc)])
        cw_val = float(base.covers_weights[idx])
        if active_cw_mask[ex_id]:
            if raw_cw[ex_id, kc_pos_map[int(kc_loc)]] > 0.0:
                keep_cov.append((int(ex_loc), int(rel_c), int(kc_loc)))
                keep_cw.append(cw_val)
        else:
            keep_cov.append((int(ex_loc), int(rel_c), int(kc_loc)))
            keep_cw.append(cw_val)
    denoised_covers_triples = np.asarray(keep_cov, dtype=np.int64)
    denoised_covers_weights = np.asarray(keep_cw, dtype=np.float32)

    # 3. Concept Graph Expansion: coreq (strong PMI/Jaccard bridging orphan KCs) + subset_of
    kc_item_cnt = q_f.sum(axis=0)                     # (112,)
    co = q_f.T @ q_f                                  # (112, 112)
    dag_nodes = set(base.prereq_parents.keys()) | set(base.prereq_children.keys())
    isolated_nodes = set(range(N_KCS)) - dag_nodes

    coreq_pairs = {}
    subset_rows = []
    for a in range(N_KCS):
        if kc_item_cnt[a] <= 0:
            continue
        for b in range(N_KCS):
            if a == b or kc_item_cnt[b] <= 0 or co[a, b] <= 0:
                continue
            jacc = float(co[a, b] / (kc_item_cnt[a] + kc_item_cnt[b] - co[a, b]))
            p_ab = float(co[a, b] / N_ITEMS)
            p_a = float(kc_item_cnt[a] / N_ITEMS)
            p_b = float(kc_item_cnt[b] / N_ITEMS)
            pmi = float(np.log2(p_ab / max(p_a * p_b, 1e-12)))
            if co[a, b] >= 5 and pmi >= 1.0 and jacc >= 0.10:
                coreq_pairs[(a, b)] = max(coreq_pairs.get((a, b), 0.0), jacc)
            if kc_item_cnt[a] >= 3 and co[a, b] == kc_item_cnt[a] and kc_item_cnt[b] > kc_item_cnt[a]:
                subset_rows.append((int(base.kc_local[a]), REL_SUBSET, int(base.kc_local[b])))

    # Guarantee each isolated KC gets its top-2 Jaccard >= 0.10 bridges (covers kc24=0.922!)
    for iso in sorted(isolated_nodes):
        if kc_item_cnt[iso] <= 0:
            continue
        cands = []
        for other in range(N_KCS):
            if other == iso or co[iso, other] <= 0:
                continue
            jacc = float(co[iso, other] / (kc_item_cnt[iso] + kc_item_cnt[other] - co[iso, other]))
            if jacc >= 0.10:
                cands.append((jacc, other))
        for jacc, other in sorted(cands, reverse=True)[:2]:
            coreq_pairs[(iso, other)] = max(coreq_pairs.get((iso, other), 0.0), jacc)
            coreq_pairs[(other, iso)] = max(coreq_pairs.get((other, iso), 0.0), jacc)

    coreq_triples = np.asarray(
        [(int(base.kc_local[a]), REL_COREQ, int(base.kc_local[b])) for a, b in sorted(coreq_pairs)],
        dtype=np.int64,
    )
    coreq_weights = np.asarray([coreq_pairs[k] for k in sorted(coreq_pairs)], dtype=np.float32)
    subset_triples = np.asarray(subset_rows, dtype=np.int64) if subset_rows else np.zeros((0, 3), dtype=np.int64)

    # 4. Content-weighted exercise similarity kNN inside KG
    wn = base.w_content / np.linalg.norm(base.w_content, axis=1, keepdims=True).clip(min=1e-12)
    sim_mat = wn @ wn.T
    np.fill_diagonal(sim_mat, -1.0)
    sim_rows, sim_ws = [], []
    active_set = set(base.w_new_active_items.tolist())
    for i in range(N_ITEMS):
        top_idx = np.argsort(-sim_mat[i], kind="stable")[: (5 if i in active_set else 3)]
        thr = 0.75 if i in active_set else 0.85
        for j in top_idx:
            val = float(sim_mat[i, j])
            if val >= thr:
                sim_rows.append((int(base.ex_local[i]), REL_SIM_CONTENT, int(base.ex_local[int(j)])))
                sim_ws.append(val)
    sim_content_triples = np.asarray(sim_rows, dtype=np.int64)
    sim_content_weights = np.asarray(sim_ws, dtype=np.float32)

    # 5. Strictly 367-train prefix statistics: empirical Bayes item difficulty, transitions & student ability
    seq_by_uid = _read_train_prefix_sequences(base.train_uids)
    item_steps = np.zeros(N_ITEMS, dtype=np.float64)
    item_pos = np.zeros(N_ITEMS, dtype=np.float64)
    kc_steps = np.zeros(N_KCS, dtype=np.float64)
    kc_pos = np.zeros(N_KCS, dtype=np.float64)
    p_train_stu = np.zeros(len(base.train_uids), dtype=np.float64)

    scaffold_cnt: Counter = Counter()
    prog_cnt: Counter = Counter()
    same_kc = (q_f @ q_f.T) > 0

    tot_steps, tot_pos = 0.0, 0.0
    for u_i, uid in enumerate(base.train_uids):
        qs, ts, ys = seq_by_uid[int(uid)]
        yf = ys.astype(np.float64)
        p_train_stu[u_i] = float(yf.mean())
        tot_steps += len(yf)
        tot_pos += float(yf.sum())
        item_steps += np.bincount(qs, minlength=N_ITEMS)
        item_pos += np.bincount(qs, weights=yf, minlength=N_ITEMS)
        kc_steps += ts.sum(axis=0)
        kc_pos += (ts * yf[:, None]).sum(axis=0)

        runs = _collapse_runs_with_acc(qs, yf)
        for (ia, aa), (ib, ab) in zip(runs, runs[1:]):
            if ia != ib and same_kc[ia, ib]:
                if aa < 0.5 and ab >= 0.8:
                    scaffold_cnt[(ia, ib)] += 1
                elif aa >= 0.8:
                    prog_cnt[(ia, ib)] += 1

    global_p = tot_pos / max(tot_steps, 1.0)
    p_kc = (kc_pos + 5.0 * global_p) / (kc_steps + 5.0)
    prior_p = base.w_content @ p_kc
    p_item_bayes = ((item_pos + 10.0 * prior_p) / (item_steps + 10.0)).astype(np.float64)

    scaffold_triples = np.asarray(
        [(int(base.ex_local[a]), REL_SCAFFOLD, int(base.ex_local[b])) for a, b in sorted(scaffold_cnt)],
        dtype=np.int64,
    )
    scaffold_weights = np.asarray(
        [float(np.log1p(scaffold_cnt[k])) for k in sorted(scaffold_cnt)], dtype=np.float32
    )
    prog_pairs = [k for k, c in sorted(prog_cnt.items()) if c >= 3]
    seq_prog_triples = np.asarray(
        [(int(base.ex_local[a]), REL_SEQ_PROG, int(base.ex_local[b])) for a, b in prog_pairs],
        dtype=np.int64,
    )
    seq_prog_weights = np.asarray([float(np.log1p(prog_cnt[k])) for k in prog_pairs], dtype=np.float32)

    # Valid prefix pass rates strictly via authorized 80% valid history (zero suffix/test/metrics)
    n_val, s_val, _, _ = history(base.train_uids, base.valid_uids)
    p_valid_stu = np.divide(
        s_val.sum(axis=1),
        np.maximum(n_val.sum(axis=1), 1.0),
    )

    # 6. Difficulty & Ability Level Anchor triples
    has_diff_triples = np.asarray(
        [(int(base.ex_local[i]), REL_HAS_DIFF, int(lvl_local[_level_bin_index(p_item_bayes[i])])) for i in range(N_ITEMS)],
        dtype=np.int64,
    )
    at_ability_triples = np.asarray(
        [
            (int(base.train_local_rows[u_i]), REL_AT_ABILITY, int(lvl_local[_level_bin_index(p_train_stu[u_i])]))
            for u_i in range(len(base.train_uids))
        ],
        dtype=np.int64,
    )
    valid_ability_lvl_local = np.asarray(
        [int(lvl_local[_level_bin_index(p_valid_stu[u_i])]) for u_i in range(len(base.valid_uids))],
        dtype=np.int64,
    )

    # 7. EdGCL-style Cognitive Peer Homophily among 367 train students
    stu_feat = np.hstack([base.train_mastery, base.train_demand])
    stu_norm = stu_feat / np.linalg.norm(stu_feat, axis=1, keepdims=True).clip(min=1e-12)
    stu_sim = stu_norm @ stu_norm.T
    np.fill_diagonal(stu_sim, -1.0)
    peer_rows, peer_ws = [], []
    for u_i in range(len(base.train_uids)):
        top_p = np.argsort(-stu_sim[u_i], kind="stable")[:3]
        for v_i in top_p:
            sv = float(stu_sim[u_i, v_i])
            if sv >= 0.85:
                peer_rows.append((int(base.train_local_rows[u_i]), REL_COG_PEER, int(base.train_local_rows[int(v_i)])))
                peer_ws.append(sv)
    cog_peer_triples = np.asarray(peer_rows, dtype=np.int64)
    cog_peer_weights = np.asarray(peer_ws, dtype=np.float32)

    # 8. Pedagogical ZPD + Prereq-refined rec weights & hybrid replacements
    train_idx_lookup = {int(loc): idx for idx, loc in enumerate(base.train_local_rows)}
    # ZPD Gaussian difficulty match: sigma = 0.22 (soft penalty on >0.22 gap)
    zpd_mat = np.exp(-((p_train_stu[:, None] - p_item_bayes[None, :]) ** 2) / (2.0 * (0.22 ** 2)))
    seen_item_mask = (item_steps > 0).astype(np.float64)

    raw_factors = []
    for ul, _, el in base.old_rec_triples:
        ui = train_idx_lookup[int(ul)]
        ex_id = int(base.ex_pos_from_local[int(el)])
        pr = float(base.train_pr_ready[ui, ex_id])
        ef = float(base.train_efr[ui, ex_id])
        zpd = float(zpd_mat[ui, ex_id])
        evid = 1.0 if seen_item_mask[ex_id] > 0 else 0.5
        raw_factors.append(evid * zpd * (0.5 + pr + 0.25 * ef))
    zpd_reweight_factors = np.asarray(raw_factors, dtype=np.float32)
    zpd_reweight_factors /= max(float(zpd_reweight_factors.mean()), 1e-8)

    # W_pedagogical = demand cosine * ZPD match * (0.6 + 0.4 * prereq_ready) + 0.15 * cos * EFR
    pn = base.train_demand / np.linalg.norm(base.train_demand, axis=1, keepdims=True).clip(min=1e-12)
    cos_d = pn @ wn.T
    w_ped = cos_d * zpd_mat * (0.6 + 0.4 * base.train_pr_ready) + 0.15 * cos_d * base.train_efr

    by_user = {int(ul): [] for ul in base.train_local_rows.tolist()}
    for u_loc, _, ex_loc in base.old_rec_triples:
        by_user[int(u_loc)].append(int(base.ex_pos_from_local[int(ex_loc)]))

    def build_zpd_hybrid(k_v2: int) -> np.ndarray:
        rows = []
        for u_i, u_loc in enumerate(base.train_local_rows.tolist()):
            if k_v2 >= 10:
                chosen = [
                    int(x) for x in base.w_new_active_items[np.argsort(-w_ped[u_i, base.w_new_active_items], kind="stable")[:10]]
                ]
            else:
                olds = by_user[int(u_loc)]
                # Rank old edges by evidence * ZPD * (prereq_ready + 0.25*efr)
                old_ranked = sorted(
                    olds,
                    key=lambda eid: float(
                        (1.0 if seen_item_mask[eid] > 0 else 0.3)
                        * zpd_mat[u_i, eid]
                        * (0.5 + base.train_pr_ready[u_i, eid] + 0.25 * base.train_efr[u_i, eid])
                    ),
                    reverse=True,
                )
                chosen = old_ranked[: 10 - k_v2]
                c_set = set(chosen)
                for eid in base.w_new_active_items[np.argsort(-w_ped[u_i, base.w_new_active_items], kind="stable")]:
                    if len(chosen) >= 10:
                        break
                    if int(eid) not in c_set:
                        chosen.append(int(eid))
                        c_set.add(int(eid))
            for eid in chosen:
                rows.append((int(u_loc), base.rel_rec, int(base.ex_local[eid])))
        return np.asarray(rows, dtype=np.int64)

    zpd_hybrid1_triples = build_zpd_hybrid(1)
    zpd_hybrid2_triples = build_zpd_hybrid(2)
    zpd_hybrid3_triples = build_zpd_hybrid(3)
    zpd_pure_triples = build_zpd_hybrid(10)

    stats = {
        "n_ext_entities": int(n_ext),
        "kcfr_triples": int(len(kcfr_triples)),
        "denoised_covers_triples": int(len(denoised_covers_triples)),
        "coreq_triples": int(len(coreq_triples)),
        "subset_triples": int(len(subset_triples)),
        "sim_content_triples": int(len(sim_content_triples)),
        "scaffold_triples": int(len(scaffold_triples)),
        "seq_prog_triples": int(len(seq_prog_triples)),
        "has_diff_triples": int(len(has_diff_triples)),
        "at_ability_triples": int(len(at_ability_triples)),
        "cog_peer_triples": int(len(cog_peer_triples)),
    }

    return InnovationAssets(
        base=base,
        n_ext_entities=n_ext,
        lvl_local=lvl_local,
        ext_type_code=ext_type_code,
        ext_typed_pools=ext_typed_pools,
        kcfr_train_rel=kcfr_train_rel,
        kcfr_valid_rel=kcfr_valid_rel,
        kcfr_triples=kcfr_triples,
        shared_exfr_kc_triples=shared_exfr_kc_triples,
        denoised_covers_triples=denoised_covers_triples,
        denoised_covers_weights=denoised_covers_weights,
        coreq_triples=coreq_triples,
        coreq_weights=coreq_weights,
        subset_triples=subset_triples,
        sim_content_triples=sim_content_triples,
        sim_content_weights=sim_content_weights,
        scaffold_triples=scaffold_triples,
        scaffold_weights=scaffold_weights,
        seq_prog_triples=seq_prog_triples,
        seq_prog_weights=seq_prog_weights,
        p_item_bayes=p_item_bayes,
        p_train_stu=p_train_stu,
        p_valid_stu=p_valid_stu,
        train_item_steps=item_steps,
        has_diff_triples=has_diff_triples,
        at_ability_triples=at_ability_triples,
        valid_ability_lvl_local=valid_ability_lvl_local,
        cog_peer_triples=cog_peer_triples,
        cog_peer_weights=cog_peer_weights,
        zpd_reweight_factors=zpd_reweight_factors,
        zpd_hybrid1_triples=zpd_hybrid1_triples,
        zpd_hybrid2_triples=zpd_hybrid2_triples,
        zpd_hybrid3_triples=zpd_hybrid3_triples,
        zpd_pure_triples=zpd_pure_triples,
        stats=stats,
    )
