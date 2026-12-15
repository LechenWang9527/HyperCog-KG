"""Minimal PurePTKG training and evaluation strictly inside 1563x306 Core_Bal035.

No SoftMin, no ZPD scoring term, no 21 level anchors, and no auxiliary TransE pool.
Applies only three clean graph-side refinements strictly on the 367 training split:
1. Stratified sqrt state sampling + 1D/2D ordinal Laplacian on state relations.
2. Denoised (ex, covers, kc) triples pruning 692 zero-weight dead Q edges.
3. Symmetric entity spectral Laplacian over coreq (+ optional cog_peer) edges.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tools.embedding_upgrade.data import model_arrays
from tools.kg_core_upgrade.data import N_ITEMS, N_KCS
from tools.kg_core_upgrade.model import (
    ArmConfig,
    _build_prereq_parent_matrix,
    _build_truth_and_weights,
    _sample_negatives_fast,
    _transe_loss_torch,
    score_items_q_grounded_torch,
)
from tools.kg_graph_innovation.kg_builder import InnovationAssets
from tools.kg_graph_innovation.model import (
    _stratified_counts,
    build_state_group_slices,
    compute_entity_spectral_laplacian,
)


@dataclass
class CleanPTKGConfig:
    """Exact Core_Bal035 defaults + clean graph-only toggles (1563 x 306)."""

    name: str
    use_denoised_covers: bool = False
    state_balance_mode: str = "none"      # "none" | "stratified_sqrt"
    laplacian_weight: float = 0.0
    laplacian_second_order: float = 0.5
    lap_ml_scale: float = 0.5
    lap_pk_scale: float = 1.5
    lap_fr_scale: float = 0.5
    entity_lap_weight: float = 0.0
    entity_lap_batch: int = 64
    use_coreq_spectral: bool = False
    use_cog_peer_spectral: bool = False
    # Frozen Core_Bal035 backbone defaults
    w_ml: float = 1.0
    w_pk: float = 0.35
    w_fr: float = 0.35
    prereq_hop_weight: float = 0.20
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


def to_arm_config(cfg: CleanPTKGConfig) -> ArmConfig:
    """Convert to the exact frozen Core_Bal035 ArmConfig for unchanged Q-grounded scoring."""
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


def _ordinal_state_laplacian(r: torch.Tensor, cfg: CleanPTKGConfig) -> torch.Tensor:
    """1st + 2nd order 1D Laplacian smoothness across 101-bin mlkc/pkc/exfr relations."""
    loss = torch.zeros((), dtype=r.dtype, device=r.device)
    for blk, scale in (
        (r[0:101], cfg.lap_ml_scale),
        (r[101:202], cfg.lap_pk_scale),
        (r[202:303], cfg.lap_fr_scale),
    ):
        d1 = (blk[1:] - blk[:-1]).pow(2).sum(dim=1).mean()
        d2 = (blk[2:] - 2.0 * blk[1:-1] + blk[:-2]).pow(2).sum(dim=1).mean()
        loss = loss + scale * d1 + scale * cfg.laplacian_second_order * d2
    return loss


def _build_spectral_edges(
    assets: InnovationAssets, cfg: CleanPTKGConfig
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], List[np.ndarray], int]:
    """Deduplicate undirected spectral edges strictly inside 0..1562."""
    if cfg.entity_lap_weight <= 0:
        return None, None, None, [], 0
    sources: List[Tuple[str, np.ndarray, np.ndarray]] = []
    if cfg.use_coreq_spectral and len(assets.coreq_triples) > 0:
        sources.append(("coreq", assets.coreq_triples, assets.coreq_weights))
    if cfg.use_cog_peer_spectral and len(assets.cog_peer_triples) > 0:
        sources.append(("cog_peer", assets.cog_peer_triples, assets.cog_peer_weights))
    if not sources:
        return None, None, None, [], 0

    n_base = len(assets.base.entity_rows)
    best: Dict[Tuple[int, int], Tuple[float, str]] = {}
    for src_name, tri, wts in sources:
        for (h, _, t), w in zip(tri.tolist(), wts.tolist()):
            hi, ti = int(h), int(t)
            if hi >= n_base or ti >= n_base:
                raise ValueError(f"Spectral edge endpoint outside 1563 base space: {(hi, ti)}")
            key = (min(hi, ti), max(hi, ti))
            if key not in best or float(w) > best[key][0]:
                best[key] = (float(w), src_name)
    pos_map: Dict[str, List[int]] = {n: [] for n, _, _ in sources}
    hs, ts, ws = [], [], []
    for pos, key in enumerate(sorted(best)):
        w, src_name = best[key]
        hs.append(key[0])
        ts.append(key[1])
        ws.append(w)
        pos_map[src_name].append(pos)
    slices = [np.asarray(pos_map[n], dtype=np.int64) for n, _, _ in sources if pos_map[n]]
    heads = np.asarray(hs, dtype=np.int64)
    return (
        heads,
        np.asarray(ts, dtype=np.int64),
        np.asarray(ws, dtype=np.float32),
        slices,
        min(cfg.entity_lap_batch, len(heads)),
    )


def train_clean_ptkg_gpu(
    assets: InnovationAssets, seed: int, cfg: CleanPTKGConfig
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Train minimal PurePTKG strictly inside 1563x306 on 367 train prefixes."""
    import time

    started = time.monotonic()
    base = assets.base
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Exact Core_Bal035 initialization & RNG draws (1563 entities x 306 relations)
    e_init, r_base = model_arrays(seed, base.entity_rows)
    dim = e_init.shape[1]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126]))
    scale = 1.0 / np.sqrt(dim)
    r_covers = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_prereq = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_init = np.vstack([r_base.astype(np.float32), r_covers, r_prereq])

    e = torch.tensor(e_init, dtype=torch.float32, device=device, requires_grad=True)
    r = torch.tensor(r_init, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([e, r], lr=cfg.lr)

    rec_triples = base.old_rec_triples
    main_triples = np.vstack([rec_triples, base.state_triples])
    th, tt, main_w = _build_truth_and_weights(main_triples)
    rec_rows = np.arange(len(rec_triples))
    state_rows = np.arange(len(rec_triples), len(main_triples))

    if cfg.state_balance_mode not in ("none", "stratified_sqrt"):
        raise ValueError(f"Unknown state_balance_mode: {cfg.state_balance_mode}")
    state_groups = build_state_group_slices(base.state_triples, len(base.state_triples), None)

    cov_triples = assets.denoised_covers_triples if cfg.use_denoised_covers else base.covers_triples
    cov_weights = assets.denoised_covers_weights if cfg.use_denoised_covers else base.covers_weights
    struct_list = [cov_triples]
    if len(base.prereq_triples) > 0:
        struct_list.append(base.prereq_triples)
    struct_triples = np.vstack(struct_list)
    sth, stt, struct_w = _build_truth_and_weights(struct_triples)
    struct_w[: len(cov_triples)] *= (1.0 + cov_weights * 2.0)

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
        rec_truth_by_uidx.setdefault(train_row_to_idx[int(u_loc)], set()).add(int(base.ex_pos_from_local[ex_loc]))
    cand_pool_items = np.arange(N_ITEMS)

    batch_rng, neg_rng, q_rng, struct_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, 20261124]).spawn(4)
    ]
    bal_rng = np.random.default_rng(np.random.SeedSequence([seed, 20261128]))
    spec_rng = np.random.default_rng(np.random.SeedSequence([seed, 20261129]))
    spec_heads, spec_tails, spec_weights, spec_slices, spec_total = _build_spectral_edges(assets, cfg)

    base_losses, struct_losses, align_losses, lap_losses, spec_losses = [], [], [], [], []
    for step in range(1, cfg.steps + 1):
        opt.zero_grad(set_to_none=True)
        if cfg.state_balance_mode == "stratified_sqrt":
            rec_row = batch_rng.choice(rec_rows, cfg.rec_batch, replace=False)
            counts = _stratified_counts([len(g_idx) for _, g_idx in state_groups], cfg.state_batch)
            state_row = np.concatenate(
                [state_rows[bal_rng.choice(g_idx, min(int(c), len(g_idx)), replace=False)] for (_, g_idx), c in zip(state_groups, counts)]
            )
            row = np.r_[rec_row, state_row]
        else:
            row = np.r_[
                batch_rng.choice(rec_rows, cfg.rec_batch, replace=False),
                batch_rng.choice(state_rows, cfg.state_batch, replace=False),
            ]
        h, rel, t = main_triples[row].T
        mode = "head" if step % 2 else "tail"
        neg, ok = _sample_negatives_fast(
            h, rel, t, mode, neg_rng, base.typed_pools, base.type_code, th, tt, cfg.n_neg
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

        s_idx = struct_rng.choice(len(struct_triples), min(cfg.struct_batch, len(struct_triples)), replace=False)
        sh, sr, st = struct_triples[s_idx].T
        s_mode = "tail" if step % 2 else "head"
        s_neg, s_ok = _sample_negatives_fast(
            sh, sr, st, s_mode, neg_rng, base.typed_pools, base.type_code, sth, stt, cfg.n_neg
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

        if cfg.laplacian_weight > 0:
            loss_lap = _ordinal_state_laplacian(r, cfg)
            total_loss = total_loss + cfg.laplacian_weight * loss_lap
            lap_losses.append(float(loss_lap.detach().cpu()))

        if cfg.entity_lap_weight > 0 and spec_heads is not None and len(spec_heads) > 0:
            n_spec = len(spec_heads)
            if spec_total >= n_spec:
                spec_idx = np.arange(n_spec, dtype=np.int64)
            else:
                scounts = _stratified_counts([len(sl) for sl in spec_slices], spec_total)
                spec_idx = np.concatenate(
                    [spec_rng.choice(sl, min(int(c), len(sl)), replace=False) for sl, c in zip(spec_slices, scounts)]
                )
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
                p_states = kc_e[None, :, :] + r[ml_train_t[u_rep]] + r[base.rel_prereq] + rec_v
                pq_k = (p_states[:, p_mat_t, :] * p_mask_t[None, :, :, None]).sum(dim=2)
                sp_hop = 12.0 - (pq_k - ex_b[:, None, :]).abs().sum(dim=-1)
                w_pr = w_b * has_parents_t[None, :].float()
                denom = w_pr.sum(dim=1).clamp(min=1e-8)
                has_any = (w_pr.sum(dim=1) > 0).float()
                tot = tot + cfg.prereq_hop_weight * ((w_pr * sp_hop).sum(dim=1) / denom) * has_any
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
        "mean_struct_loss": float(np.mean(struct_losses)),
        "mean_align_loss": float(np.mean(align_losses)) if align_losses else None,
        "mean_lap_loss": float(np.mean(lap_losses)) if lap_losses else None,
        "mean_spec_loss": float(np.mean(spec_losses)) if spec_losses else None,
        "pkc_adj_cos": pkc_adj_cos,
        "pkc_zero_tail_norm": pkc_tail_norm,
        "device": str(device),
    }


@torch.no_grad()
def evaluate_valid_clean_ptkg_gpu(
    assets: InnovationAssets, e_np: np.ndarray, r_np: np.ndarray, pool: np.ndarray, cfg: CleanPTKGConfig
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Score the 92 validation students using the exact Core_Bal035 scoring function."""
    base = assets.base
    arm_cfg = to_arm_config(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    kc_local_t = torch.tensor(base.kc_local, dtype=torch.long, device=device)
    ex_pool_t = torch.tensor(base.ex_local[pool], dtype=torch.long, device=device)
    item_w_t = torch.tensor(base.w_content[pool], dtype=torch.float32, device=device)
    ml_t = torch.tensor(base.ml_valid, dtype=torch.long, device=device)
    pk_t = torch.tensor(base.pk_valid, dtype=torch.long, device=device)
    fr_t = torch.tensor(base.fr_valid[:, pool], dtype=torch.long, device=device)
    frkc_t = torch.tensor(base.frkc_valid, dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(base)

    scores_t = score_items_q_grounded_torch(
        e, r, kc_local_t, ex_pool_t, item_w_t, ml_t, pk_t, fr_t, frkc_t,
        base.rel_rec, base.rel_prereq, arm_cfg,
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
