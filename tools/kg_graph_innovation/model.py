"""PyTorch GPU TransE + Graph-Laplacian relation smoothing + heterogeneous structural KG + ZPD branch."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tools.embedding_upgrade.data import model_arrays
from tools.kg_core_upgrade.data import N_ITEMS, N_KCS
from tools.kg_core_upgrade.model import (
    _build_prereq_parent_matrix,
    _build_truth_and_weights,
    _sample_negatives_fast,
    _transe_loss_torch,
)

from .kg_builder import (
    N_EXT_RELATIONS,
    N_LVL_BINS,
    REL_AT_ABILITY,
    REL_HAS_DIFF,
    REL_KCFR_START,
    InnovationAssets,
)


@dataclass
class InnovationConfig:
    name: str
    # Base Core_Bal035 parameters
    rec_mode: str = "old"               # "old" | "zpd_reweight" | "zpd_h1" | "zpd_h2" | "zpd_h3" | "zpd_pure"
    use_denoised_covers: bool = False
    use_prereq_edges: bool = True
    use_coreq_edges: bool = False
    use_subset_edges: bool = False
    use_sim_content_edges: bool = False
    use_scaffold_edges: bool = False
    use_seq_prog_edges: bool = False
    use_diff_anchors: bool = False
    use_cog_peers: bool = False
    kcfr_mode: str = "shared_unconnected"  # "shared_unconnected" | "shared_connected" | "dedicated"
    # Relation & level-anchor Graph-Laplacian regularization
    laplacian_weight: float = 0.0
    laplacian_second_order: float = 0.5
    # Stratified structural sampling across relation types
    stratified_struct: bool = False
    # Scoring & alignment parameters (matched identically train == eval)
    w_ml: float = 1.0
    w_pk: float = 0.35
    w_fr: float = 0.35
    prereq_hop_weight: float = 0.20
    zpd_branch_weight: float = 0.0
    # Training hyperparameters (exact Core_Bal035 default budget)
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
    # Round-2 backward-compatible extensions (defaults reproduce R1 bit-for-bit)
    kcfr_init_mode: str = "exfr_copy"   # "exfr_copy" | "abelian_diff"
    state_balance_mode: str = "none"    # "none" | "stratified_sqrt"
    lap_ml_scale: float = 1.0
    lap_pk_scale: float = 1.0
    lap_fr_scale: float = 1.0
    lap_kcfr_scale: float = 1.0
    lap_lvl_scale: float = 1.0
    aux_struct_batch: int = 0
    aux_struct_weight: float = 0.50
    entity_lap_weight: float = 0.0
    entity_lap_batch: int = 64
    use_coreq_spectral: bool = False
    use_sim_content_spectral: bool = False
    use_cog_peer_spectral: bool = False
    empirical_centroid_init: bool = False


def _stratified_counts(sizes: List[int], total: int) -> np.ndarray:
    """Deterministic exact integer allocation proportional to sqrt(group size), min 1."""
    sizes_arr = np.asarray(sizes, dtype=np.float64)
    if len(sizes_arr) == 0 or total <= 0:
        return np.zeros((0,), dtype=np.int64)
    probs = np.sqrt(sizes_arr)
    probs /= probs.sum()
    counts = np.maximum(1, np.round(probs * total).astype(np.int64))
    while counts.sum() > total:
        idx = int(np.argmax(counts))
        if counts[idx] <= 1:
            break
        counts[idx] -= 1
    while counts.sum() < total:
        counts[int(np.argmax(sizes_arr))] += 1
    return counts


def initialize_kcfr_relation(
    r_exfr: np.ndarray, r_covers: np.ndarray, mode: str
) -> np.ndarray:
    """Initialize the dedicated kcfr block, preserving the exact R1 copy by default."""
    if mode not in ("exfr_copy", "abelian_diff"):
        raise ValueError(f"Unknown kcfr_init_mode: {mode}")
    if mode == "abelian_diff":
        return r_exfr.astype(np.float32) - r_covers.astype(np.float32)
    return r_exfr.astype(np.float32).copy()


def compute_empirical_centroid_inits(
    e_base: np.ndarray,
    assets: InnovationAssets,
    use_denoised_covers: bool,
    r_covers_default: np.ndarray,
    r_prereq_default: np.ndarray,
    r_tail_default: np.ndarray,
    e_lvl_default: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute zero-fit 367-train pretrained entity centroid initializers for new relations and anchors."""
    base = assets.base
    cov_triples = assets.denoised_covers_triples if use_denoised_covers else base.covers_triples
    cov_weights = assets.denoised_covers_weights if use_denoised_covers else base.covers_weights
    if len(cov_triples) > 0:
        cov_diff = e_base[cov_triples[:, 2]] - e_base[cov_triples[:, 0]]
        w = cov_weights.astype(np.float64)[:, None]
        r_covers = ((cov_diff.astype(np.float64) * w).sum(axis=0) / max(float(w.sum()), 1e-8))[None, :].astype(np.float32)
    else:
        r_covers = r_covers_default.copy()

    if len(base.prereq_triples) > 0:
        pre_diff = e_base[base.prereq_triples[:, 2]] - e_base[base.prereq_triples[:, 0]]
        r_prereq = pre_diff.mean(axis=0, keepdims=True).astype(np.float32)
    else:
        r_prereq = r_prereq_default.copy()

    n_base = len(base.entity_rows)
    dim = e_base.shape[1]
    pop_bins: List[int] = []
    pop_vecs: List[np.ndarray] = []
    ex_bins = assets.has_diff_triples[:, 2] - n_base
    for b in range(N_LVL_BINS):
        mask = ex_bins == b
        if np.any(mask):
            pop_bins.append(b)
            pop_vecs.append(e_base[assets.has_diff_triples[mask, 0]].mean(axis=0))

    if pop_bins:
        pop_arr = np.asarray(pop_bins, dtype=np.float64)
        pop_mat = np.asarray(pop_vecs, dtype=np.float64)
        e_lvl = np.empty((N_LVL_BINS, dim), dtype=np.float32)
        all_b = np.arange(N_LVL_BINS, dtype=np.float64)
        for d in range(dim):
            e_lvl[:, d] = np.interp(all_b, pop_arr, pop_mat[:, d]).astype(np.float32)
    else:
        e_lvl = e_lvl_default.copy()

    r_tail = r_tail_default.copy()
    tail_base = REL_KCFR_START + 101
    if len(assets.has_diff_triples) > 0:
        hd_diff = e_lvl[ex_bins] - e_base[assets.has_diff_triples[:, 0]]
        r_tail[REL_HAS_DIFF - tail_base] = hd_diff.mean(axis=0).astype(np.float32)
    if len(assets.at_ability_triples) > 0:
        u_bins = assets.at_ability_triples[:, 2] - n_base
        ab_diff = e_lvl[u_bins] - e_base[assets.at_ability_triples[:, 0]]
        r_tail[REL_AT_ABILITY - tail_base] = ab_diff.mean(axis=0).astype(np.float32)

    return r_covers, r_prereq, r_tail, e_lvl


def build_state_group_slices(
    state_triples: np.ndarray, n_base_state: int, appended_name: Optional[str]
) -> List[Tuple[str, np.ndarray]]:
    """Partition state rows into mlkc / pkc / exfr plus an optional appended group."""
    groups: List[Tuple[str, np.ndarray]] = []
    base_rels = state_triples[:n_base_state, 1]
    for name, lo, hi in (("mlkc", 0, 100), ("pkc", 101, 201), ("exfr", 202, 302)):
        idx = np.flatnonzero((base_rels >= lo) & (base_rels <= hi))
        if len(idx) > 0:
            groups.append((name, idx.astype(np.int64)))
    if appended_name is not None and len(state_triples) > n_base_state:
        groups.append(
            (appended_name, np.arange(n_base_state, len(state_triples), dtype=np.int64))
        )
    return groups


def compute_entity_spectral_laplacian(
    e: torch.Tensor,
    heads_t: torch.Tensor,
    tails_t: torch.Tensor,
    weights_t: torch.Tensor,
) -> torch.Tensor:
    """Weight-normalized symmetric entity smoothness over spectral edges."""
    if heads_t.numel() == 0:
        return torch.zeros((), dtype=e.dtype, device=e.device)
    w = weights_t.to(e.dtype)
    diff = e[heads_t] - e[tails_t]
    return (w * diff.pow(2).sum(dim=1)).sum() / w.sum().clamp(min=1e-8)


def compute_ordinal_laplacian_loss(
    e: torch.Tensor,
    r: torch.Tensor,
    cfg: InnovationConfig,
    n_base_entities: int,
) -> torch.Tensor:
    """1st + 2nd-order 1D Graph-Laplacian smoothness across 101-bin ordinal relation manifolds & level anchors."""
    device = r.device
    loss = torch.zeros((), dtype=r.dtype, device=device)
    blocks = [
        (r[0:101], cfg.lap_ml_scale),
        (r[101:202], cfg.lap_pk_scale),
        (r[202:303], cfg.lap_fr_scale),
    ]
    if cfg.kcfr_mode == "dedicated":
        blocks.append(
            (r[REL_KCFR_START : REL_KCFR_START + 101], cfg.lap_kcfr_scale)
        )
    for blk, blk_scale in blocks:
        d1 = (blk[1:] - blk[:-1]).pow(2).sum(dim=1).mean()
        d2 = (blk[2:] - 2.0 * blk[1:-1] + blk[:-2]).pow(2).sum(dim=1).mean()
        loss = loss + blk_scale * d1 + blk_scale * cfg.laplacian_second_order * d2
    if cfg.use_diff_anchors and e.shape[0] >= n_base_entities + N_LVL_BINS:
        lvl_e = e[n_base_entities : n_base_entities + N_LVL_BINS]
        ed1 = (lvl_e[1:] - lvl_e[:-1]).pow(2).sum(dim=1).mean()
        ed2 = (lvl_e[2:] - 2.0 * lvl_e[1:-1] + lvl_e[:-2]).pow(2).sum(dim=1).mean()
        loss = loss + cfg.lap_lvl_scale * ed1 + cfg.lap_lvl_scale * cfg.laplacian_second_order * ed2
    return loss


def score_items_innovation_torch(
    e: torch.Tensor,
    r: torch.Tensor,
    kc_local_t: torch.Tensor,
    ex_local_t: torch.Tensor,
    item_weights_t: torch.Tensor,
    ml_ids_t: torch.Tensor,
    pk_ids_t: torch.Tensor,
    frkc_ids_t: torch.Tensor,
    ability_lvl_t: torch.Tensor,  # (U,) local entity id of student level anchor
    rel_rec: int,
    rel_prereq: int,
    cfg: InnovationConfig,
    p_mat_t: torch.Tensor,
    p_mask_t: torch.Tensor,
    block: int = 64,
) -> torch.Tensor:
    """Exact differentiable Q-grounded + prereq-hop + optional KG ZPD difficulty branch."""
    device = e.device
    U = ml_ids_t.shape[0]
    C = ex_local_t.shape[0]
    ex_emb = e[ex_local_t]
    kc_emb = e[kc_local_t]
    rec_vec = r[rel_rec]
    scores = torch.empty((U, C), dtype=e.dtype, device=device)

    has_parents = p_mask_t.sum(dim=1) > 0
    item_has_parent_w = (item_weights_t * has_parents[None, :].to(e.dtype)).sum(dim=1).clamp(min=1e-8)
    has_diff_vec = r[REL_HAS_DIFF]

    for u in range(U):
        aq = (kc_emb + r[ml_ids_t[u]]) + rec_vec
        bq = (kc_emb + r[pk_ids_t[u]]) + rec_vec
        fq = (kc_emb + r[frkc_ids_t[u]]) + rec_vec
        if cfg.prereq_hop_weight > 0:
            parent_states = (kc_emb + r[ml_ids_t[u]]) + r[rel_prereq] + rec_vec
            pq_k = (parent_states[p_mat_t] * p_mask_t[:, :, None]).sum(dim=1)
        if cfg.zpd_branch_weight > 0:
            zpd_target = e[ability_lvl_t[u]] - has_diff_vec

        for start in range(0, C, block):
            sl = slice(start, min(start + block, C))
            ex_b = ex_emb[sl]
            w_b = item_weights_t[sl]
            sm = 12.0 - (aq[:, None, :] - ex_b[None, :, :]).abs().sum(dim=-1)
            sp = 12.0 - (bq[:, None, :] - ex_b[None, :, :]).abs().sum(dim=-1)
            sf = 12.0 - (fq[:, None, :] - ex_b[None, :, :]).abs().sum(dim=-1)
            tot = (w_b * (cfg.w_ml * sm.T + cfg.w_pk * sp.T + cfg.w_fr * sf.T)).sum(dim=1)

            if cfg.prereq_hop_weight > 0:
                sp_hop = 12.0 - (pq_k[:, None, :] - ex_b[None, :, :]).abs().sum(dim=-1)
                w_pr = w_b * has_parents[None, :].to(e.dtype)
                raw_pr = (w_pr * sp_hop.T).sum(dim=1) / item_has_parent_w[sl]
                has_any_pr = (w_pr.sum(dim=1) > 0).to(e.dtype)
                tot = tot + cfg.prereq_hop_weight * raw_pr * has_any_pr

            if cfg.zpd_branch_weight > 0:
                s_zpd = 12.0 - (zpd_target[None, :] - ex_b).abs().sum(dim=1)
                tot = tot + cfg.zpd_branch_weight * s_zpd
            scores[u, sl] = tot
    return scores


def train_innovation_gpu(assets: InnovationAssets, seed: int, cfg: InnovationConfig) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Train PT-KG innovation arm strictly on 367 train data."""
    import time

    started = time.monotonic()
    base = assets.base
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Initialize base 1563 entities and 304 base relations from frozen seed checkpoint
    e_base, r_base = model_arrays(seed, base.entity_rows)
    dim = e_base.shape[1]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126]))
    scale = 1.0 / np.sqrt(dim)

    # First two relation draws match Core_Bal035 RNG order identically
    r_covers = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_prereq = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    # Remaining extended relation vectors 407..414 & level anchors (21 bins)
    n_tail_rels = N_EXT_RELATIONS - (REL_KCFR_START + 101)
    r_tail = rng.uniform(-scale, scale, size=(n_tail_rels, dim)).astype(np.float32)
    e_lvl = rng.uniform(-scale, scale, size=(N_LVL_BINS, dim)).astype(np.float32)
    if cfg.empirical_centroid_init:
        r_covers, r_prereq, r_tail, e_lvl = compute_empirical_centroid_inits(
            e_base, assets, cfg.use_denoised_covers, r_covers, r_prereq, r_tail, e_lvl
        )
    # Dedicated kcfr0..100 (306..406) initialized from exfr or Abelian difference (r_exfr - r_covers)
    r_kcfr = initialize_kcfr_relation(r_base[202:303], r_covers, cfg.kcfr_init_mode)
    r_init = np.vstack([r_base.astype(np.float32), r_covers, r_prereq, r_kcfr, r_tail])
    e_init = np.vstack([e_base.astype(np.float32), e_lvl])

    e = torch.tensor(e_init, dtype=torch.float32, device=device, requires_grad=True)
    r = torch.tensor(r_init, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([e, r], lr=cfg.lr)

    # 1. Select rec triples + state triples
    if cfg.rec_mode in ("old", "zpd_reweight"):
        rec_triples = base.old_rec_triples
    elif cfg.rec_mode == "zpd_h1":
        rec_triples = assets.zpd_hybrid1_triples
    elif cfg.rec_mode == "zpd_h2":
        rec_triples = assets.zpd_hybrid2_triples
    elif cfg.rec_mode == "zpd_h3":
        rec_triples = assets.zpd_hybrid3_triples
    elif cfg.rec_mode == "zpd_pure":
        rec_triples = assets.zpd_pure_triples
    else:
        raise ValueError(f"Unknown rec_mode: {cfg.rec_mode}")

    state_parts = [base.state_triples]
    appended_state_name = None
    if cfg.kcfr_mode == "shared_connected":
        state_parts.append(assets.shared_exfr_kc_triples)
        appended_state_name = "shared_exfr_kc"
    elif cfg.kcfr_mode == "dedicated":
        state_parts.append(assets.kcfr_triples)
        appended_state_name = "kcfr"
    state_triples = np.vstack(state_parts)

    main_triples = np.vstack([rec_triples, state_triples])
    th, tt, main_w = _build_truth_and_weights(main_triples)
    if cfg.rec_mode == "zpd_reweight":
        main_w[: len(rec_triples)] *= assets.zpd_reweight_factors

    rec_rows = np.arange(len(rec_triples))
    state_rows = np.arange(len(rec_triples), len(main_triples))
    if cfg.state_balance_mode not in ("none", "stratified_sqrt"):
        raise ValueError(f"Unknown state_balance_mode: {cfg.state_balance_mode}")
    state_groups = build_state_group_slices(
        state_triples, len(base.state_triples), appended_state_name
    )

    # 2. Structural triple groups (primary covers/prereq + optional auxiliary pool)
    primary_groups: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = []
    aux_groups: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = []
    if cfg.use_denoised_covers:
        primary_groups.append(("covers", assets.denoised_covers_triples, 1.0 + assets.denoised_covers_weights * 2.0))
    else:
        primary_groups.append(("covers", base.covers_triples, 1.0 + base.covers_weights * 2.0))
    if cfg.use_prereq_edges and len(base.prereq_triples) > 0:
        primary_groups.append(("prereq", base.prereq_triples, None))
    if cfg.use_coreq_edges and len(assets.coreq_triples) > 0:
        aux_groups.append(("coreq", assets.coreq_triples, 0.5 + assets.coreq_weights * 1.5))
    if cfg.use_subset_edges and len(assets.subset_triples) > 0:
        aux_groups.append(("subset", assets.subset_triples, None))
    if cfg.use_sim_content_edges and len(assets.sim_content_triples) > 0:
        aux_groups.append(("sim_content", assets.sim_content_triples, assets.sim_content_weights))
    if cfg.use_scaffold_edges and len(assets.scaffold_triples) > 0:
        aux_groups.append(("scaffold", assets.scaffold_triples, assets.scaffold_weights))
    if cfg.use_seq_prog_edges and len(assets.seq_prog_triples) > 0:
        aux_groups.append(("seq_prog", assets.seq_prog_triples, assets.seq_prog_weights))
    if cfg.use_diff_anchors:
        aux_groups.append(("has_diff", assets.has_diff_triples, None))
        aux_groups.append(("at_ability", assets.at_ability_triples, None))
    if cfg.use_cog_peers and len(assets.cog_peer_triples) > 0:
        aux_groups.append(("cog_peer", assets.cog_peer_triples, assets.cog_peer_weights))

    use_aux_pool = cfg.aux_struct_batch > 0
    struct_groups = primary_groups + ([] if use_aux_pool else aux_groups)

    struct_triples = np.vstack([g[1] for g in struct_groups])
    sth, stt, struct_w = _build_truth_and_weights(struct_triples)
    cursor = 0
    group_slices: List[np.ndarray] = []
    for g_name, g_arr, g_mult in struct_groups:
        end = cursor + len(g_arr)
        if g_mult is not None:
            struct_w[cursor:end] *= g_mult
        group_slices.append(np.arange(cursor, end))
        cursor = end

    # Stratified probabilities per group proportional to sqrt(group_size)
    if cfg.stratified_struct and len(group_slices) > 1:
        g_sizes = np.array([len(sl) for sl in group_slices], dtype=np.float64)
        g_probs = np.sqrt(g_sizes)
        g_probs /= g_probs.sum()
        g_counts = np.maximum(1, np.round(g_probs * cfg.struct_batch).astype(int))
        # Trim/pad exact total to struct_batch
        while g_counts.sum() > cfg.struct_batch:
            g_counts[int(np.argmax(g_counts))] -= 1
        while g_counts.sum() < cfg.struct_batch:
            g_counts[int(np.argmax(g_sizes))] += 1
    else:
        g_counts = None

    aux_triples = None
    ath = att = aux_w = None
    aux_slices: List[np.ndarray] = []
    aux_counts = None
    if use_aux_pool and len(aux_groups) > 0:
        aux_triples = np.vstack([g[1] for g in aux_groups])
        ath, att, aux_w = _build_truth_and_weights(aux_triples)
        cursor = 0
        for g_name, g_arr, g_mult in aux_groups:
            end = cursor + len(g_arr)
            if g_mult is not None:
                aux_w[cursor:end] *= g_mult
            aux_slices.append(np.arange(cursor, end))
            cursor = end
        aux_total = min(cfg.aux_struct_batch, len(aux_triples))
        aux_counts = _stratified_counts([len(sl) for sl in aux_slices], aux_total)

    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_local_t = torch.tensor(base.ex_local, dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content, dtype=torch.float32, device=device)
    ml_train_t = torch.tensor(base.ml_train, dtype=torch.long, device=device)
    pk_train_t = torch.tensor(base.pk_train, dtype=torch.long, device=device)
    frkc_train_np = assets.kcfr_train_rel if cfg.kcfr_mode == "dedicated" else base.frkc_train
    frkc_train_t = torch.tensor(frkc_train_np, dtype=torch.long, device=device)
    train_ability_lvl_t = torch.tensor(assets.at_ability_triples[:, 2], dtype=torch.long, device=device)

    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)
    p_mat_t = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32, device=device)
    has_parents_t = p_mask_t.sum(dim=1) > 0

    train_row_to_idx = {int(loc): idx for idx, loc in enumerate(base.train_local_rows)}
    rec_truth_by_uidx: Dict[int, set] = {}
    for u_loc, _, ex_loc in rec_triples:
        rec_truth_by_uidx.setdefault(train_row_to_idx[int(u_loc)], set()).add(int(base.ex_pos_from_local[ex_loc]))

    cand_pool_items = base.w_new_active_items if cfg.rec_mode == "zpd_pure" else np.arange(N_ITEMS)

    batch_rng, neg_rng, q_rng, struct_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, 20261124]).spawn(4)
    ]
    aux_rng, aux_struct_rng, aux_neg_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, 20261128]).spawn(3)
    ]
    spec_rng = np.random.default_rng(np.random.SeedSequence([seed, 20261129]))

    spec_heads = spec_tails = spec_weights = None
    spec_slices: List[np.ndarray] = []
    spec_total = 0
    if cfg.entity_lap_weight > 0:
        spec_sources: List[Tuple[str, np.ndarray, np.ndarray]] = []
        if cfg.use_coreq_spectral and len(assets.coreq_triples) > 0:
            spec_sources.append(("coreq", assets.coreq_triples, assets.coreq_weights))
        if cfg.use_sim_content_spectral and len(assets.sim_content_triples) > 0:
            spec_sources.append(("sim_content", assets.sim_content_triples, assets.sim_content_weights))
        if cfg.use_cog_peer_spectral and len(assets.cog_peer_triples) > 0:
            spec_sources.append(("cog_peer", assets.cog_peer_triples, assets.cog_peer_weights))
        if len(spec_sources) > 0:
            best_edges: Dict[Tuple[int, int], Tuple[float, str]] = {}
            for src_name, src_triples, src_weights in spec_sources:
                for (sh, _, st), sw in zip(src_triples.tolist(), src_weights.tolist()):
                    key = (min(int(sh), int(st)), max(int(sh), int(st)))
                    if key not in best_edges or float(sw) > best_edges[key][0]:
                        best_edges[key] = (float(sw), src_name)
            group_positions: Dict[str, List[int]] = {name: [] for name, _, _ in spec_sources}
            spec_h_list: List[int] = []
            spec_t_list: List[int] = []
            spec_w_list: List[float] = []
            for pos, key in enumerate(sorted(best_edges)):
                sw, src_name = best_edges[key]
                spec_h_list.append(key[0])
                spec_t_list.append(key[1])
                spec_w_list.append(sw)
                group_positions[src_name].append(pos)
            spec_heads = np.asarray(spec_h_list, dtype=np.int64)
            spec_tails = np.asarray(spec_t_list, dtype=np.int64)
            spec_weights = np.asarray(spec_w_list, dtype=np.float32)
            for src_name, _, _ in spec_sources:
                if group_positions[src_name]:
                    spec_slices.append(np.asarray(group_positions[src_name], dtype=np.int64))
            spec_total = min(cfg.entity_lap_batch, len(spec_heads))

    base_losses, align_losses, struct_losses, lap_losses = [], [], [], []
    aux_losses, spec_losses = [], []
    n_base_ent = len(base.entity_rows)

    for step in range(1, cfg.steps + 1):
        opt.zero_grad(set_to_none=True)
        rec_row = batch_rng.choice(rec_rows, cfg.rec_batch, replace=False)
        if cfg.state_balance_mode == "stratified_sqrt" and len(state_groups) > 0:
            state_counts = _stratified_counts(
                [len(g_idx) for _, g_idx in state_groups], cfg.state_batch
            )
            state_row = np.concatenate(
                [
                    state_rows[aux_rng.choice(g_idx, min(int(cnt), len(g_idx)), replace=False)]
                    for (_, g_idx), cnt in zip(state_groups, state_counts)
                ]
            )
        else:
            state_row = batch_rng.choice(state_rows, cfg.state_batch, replace=False)
        row = np.r_[rec_row, state_row]
        h, rel, t = main_triples[row].T
        mode = "head" if step % 2 else "tail"
        neg, ok = _sample_negatives_fast(
            h, rel, t, mode, neg_rng, assets.ext_typed_pools, assets.ext_type_code, th, tt, cfg.n_neg
        )
        loss_base = _transe_loss_torch(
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

        if g_counts is None:
            s_idx = struct_rng.choice(len(struct_triples), min(cfg.struct_batch, len(struct_triples)), replace=False)
        else:
            s_idx = np.concatenate(
                [struct_rng.choice(sl, min(int(cnt), len(sl)), replace=False) for sl, cnt in zip(group_slices, g_counts)]
            )
        sh, sr, st = struct_triples[s_idx].T
        s_mode = "tail" if step % 2 else "head"
        s_neg, s_ok = _sample_negatives_fast(
            sh, sr, st, s_mode, neg_rng, assets.ext_typed_pools, assets.ext_type_code, sth, stt, cfg.n_neg
        )
        loss_struct = _transe_loss_torch(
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

        if use_aux_pool and aux_triples is not None and aux_counts is not None:
            a_idx = np.concatenate(
                [
                    aux_struct_rng.choice(sl, min(int(cnt), len(sl)), replace=False)
                    for sl, cnt in zip(aux_slices, aux_counts)
                ]
            )
            ah, ar, at = aux_triples[a_idx].T
            a_mode = "tail" if step % 2 else "head"
            a_neg, a_ok = _sample_negatives_fast(
                ah, ar, at, a_mode, aux_neg_rng, assets.ext_typed_pools, assets.ext_type_code, ath, att, cfg.n_neg
            )
            loss_aux = _transe_loss_torch(
                e, r,
                torch.tensor(ah, dtype=torch.long, device=device),
                torch.tensor(ar, dtype=torch.long, device=device),
                torch.tensor(at, dtype=torch.long, device=device),
                torch.tensor(a_neg, dtype=torch.long, device=device),
                torch.tensor(aux_w[a_idx], dtype=torch.float32, device=device),
                a_mode,
                torch.tensor(a_ok, dtype=torch.bool, device=device),
            )
            total_loss = total_loss + cfg.aux_struct_weight * loss_aux
            aux_losses.append(float(loss_aux.detach().cpu()))

        if cfg.laplacian_weight > 0:
            loss_lap = compute_ordinal_laplacian_loss(e, r, cfg, n_base_ent)
            total_loss = total_loss + cfg.laplacian_weight * loss_lap
            lap_losses.append(float(loss_lap.detach().cpu()))

        if cfg.entity_lap_weight > 0 and spec_heads is not None and len(spec_heads) > 0:
            n_spec = len(spec_heads)
            if spec_total >= n_spec:
                spec_idx = np.arange(n_spec, dtype=np.int64)
            else:
                spec_counts = _stratified_counts(
                    [len(sl) for sl in spec_slices], spec_total
                )
                spec_idx = np.concatenate(
                    [
                        spec_rng.choice(sl, min(int(cnt), len(sl)), replace=False)
                        for sl, cnt in zip(spec_slices, spec_counts)
                    ]
                )
                if len(spec_idx) < spec_total:
                    remaining = np.setdiff1d(np.arange(n_spec, dtype=np.int64), spec_idx)
                    extra = spec_rng.choice(remaining, spec_total - len(spec_idx), replace=False)
                    spec_idx = np.concatenate([spec_idx, extra])
            loss_spec = compute_entity_spectral_laplacian(
                e,
                torch.tensor(spec_heads[spec_idx], dtype=torch.long, device=device),
                torch.tensor(spec_tails[spec_idx], dtype=torch.long, device=device),
                torch.tensor(spec_weights[spec_idx], dtype=torch.float32, device=device),
            )
            total_loss = total_loss + cfg.entity_lap_weight * loss_spec
            spec_losses.append(float(loss_spec.detach().cpu()))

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
                flat_ids = item_ids_t.reshape(-1)
                ex_b = e[ex_local_t[flat_ids]]
                kc_e = e[kc_local_t]
                rec_v = r[base.rel_rec]
                u_rep = u_idx_t[:, None].expand(-1, item_ids_t.shape[1]).reshape(-1) if item_ids_t.ndim == 2 else u_idx_t
                w_b = item_w_t[flat_ids]
                aq = kc_e[None, :, :] + r[ml_train_t[u_rep]] + rec_v
                bq = kc_e[None, :, :] + r[pk_train_t[u_rep]] + rec_v
                fq = kc_e[None, :, :] + r[frkc_train_t[u_rep]] + rec_v
                sm = 12.0 - (aq - ex_b[:, None, :]).abs().sum(dim=-1)
                sp = 12.0 - (bq - ex_b[:, None, :]).abs().sum(dim=-1)
                sf = 12.0 - (fq - ex_b[:, None, :]).abs().sum(dim=-1)
                tot = (w_b * (cfg.w_ml * sm + cfg.w_pk * sp + cfg.w_fr * sf)).sum(dim=1)
                if cfg.prereq_hop_weight > 0:
                    p_states = kc_e[None, :, :] + r[ml_train_t[u_rep]] + r[base.rel_prereq] + rec_v
                    pq_k = (p_states[:, p_mat_t, :] * p_mask_t[None, :, :, None]).sum(dim=2)
                    sp_hop = 12.0 - (pq_k - ex_b[:, None, :]).abs().sum(dim=-1)
                    w_pr = w_b * has_parents_t[None, :].float()
                    denom = w_pr.sum(dim=1).clamp(min=1e-8)
                    has_any = (w_pr.sum(dim=1) > 0).float()
                    tot = tot + cfg.prereq_hop_weight * ((w_pr * sp_hop).sum(dim=1) / denom) * has_any
                if cfg.zpd_branch_weight > 0:
                    zpd_target = e[train_ability_lvl_t[u_rep]] - r[REL_HAS_DIFF]
                    tot = tot + cfg.zpd_branch_weight * (12.0 - (zpd_target - ex_b).abs().sum(dim=1))
                return tot.reshape(item_ids_t.shape)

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
        raise RuntimeError(f"Non-finite weights in {cfg.name}")

    # Measure ordinal pkc manifold smoothness recovery post-training
    pkc_blk = r_np[101:202]
    norms = np.linalg.norm(pkc_blk, axis=1).clip(min=1e-12)
    u_pkc = pkc_blk / norms[:, None]
    pkc_adj_cos = float(np.mean(np.sum(u_pkc[1:] * u_pkc[:-1], axis=1)))
    pkc_tail_norm = float(norms[98:].mean())

    return e_np, r_np, {
        "name": cfg.name,
        "seed": seed,
        "train_seconds": round(time.monotonic() - started, 3),
        "mean_base_loss": float(np.mean(base_losses)),
        "mean_align_loss": float(np.mean(align_losses)) if align_losses else None,
        "mean_struct_loss": float(np.mean(struct_losses)) if struct_losses else None,
        "mean_aux_struct_loss": float(np.mean(aux_losses)) if aux_losses else None,
        "mean_lap_loss": float(np.mean(lap_losses)) if lap_losses else None,
        "mean_spec_loss": float(np.mean(spec_losses)) if spec_losses else None,
        "pkc_adj_cos": pkc_adj_cos,
        "pkc_zero_tail_norm": pkc_tail_norm,
        "device": str(device),
    }


@torch.no_grad()
def evaluate_valid_innovation_gpu(
    assets: InnovationAssets, e_np: np.ndarray, r_np: np.ndarray, pool: np.ndarray, cfg: InnovationConfig
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Score the 92 validation students over 729 pool and record IN_Q attribution diagnostics."""
    base = assets.base
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_pool_t = torch.tensor(base.ex_local[pool], dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content[pool], dtype=torch.float32, device=device)
    ml_t = torch.tensor(base.ml_valid, dtype=torch.long, device=device)
    pk_t = torch.tensor(base.pk_valid, dtype=torch.long, device=device)
    frkc_np = assets.kcfr_valid_rel if cfg.kcfr_mode == "dedicated" else base.frkc_valid
    frkc_t = torch.tensor(frkc_np, dtype=torch.long, device=device)
    ability_t = torch.tensor(assets.valid_ability_lvl_local, dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)

    scores_t = score_items_innovation_torch(
        e, r, kc_local_t, ex_pool_t, item_w_t, ml_t, pk_t, frkc_t, ability_t,
        base.rel_rec, base.rel_prereq, cfg,
        torch.tensor(p_mat_np, dtype=torch.long, device=device),
        torch.tensor(p_mask_np, dtype=torch.float32, device=device),
    )
    scores = scores_t.cpu().numpy().astype(np.float64)

    ex_emb = e[ex_pool_t]
    kc_emb = e[kc_local_t]
    rec_v = r[base.rel_rec]
    in_corrs, in_var_shares = [], []
    for u in range(len(base.valid_uids)):
        aq = (kc_emb + r[ml_t[u]]) + rec_v
        sm = 12.0 - (aq[:, None, :] - ex_emb[None, :, :]).abs().sum(dim=-1)
        ml_in = (item_w_t.T * sm).sum(dim=0).cpu().numpy()
        s_np = scores_t[u].cpu().numpy()
        in_corrs.append(float(np.corrcoef(ml_in, s_np)[0, 1]) if np.std(ml_in) > 1e-12 else 0.0)
        in_var_shares.append(float(np.var(ml_in) / max(np.var(s_np), 1e-12)))

    return scores, {
        "ml_in_q_corr_mean": float(np.mean(in_corrs)),
        "ml_out_q_corr_mean": 0.0,
        "ml_in_q_var_share": float(np.mean(in_var_shares)),
    }
