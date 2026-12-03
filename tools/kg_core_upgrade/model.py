"""PyTorch GPU TransE continuation, structural edges, Q-grounded query alignment & scoring."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import N_ITEMS, N_KCS, UpgradeAssets, model_arrays


@dataclass
class ArmConfig:
    name: str
    use_w_new_rec: bool = False
    rec_teacher: str = "old"            # "old" | "w_new" | "w_v2_cos" | "w_v2_fpkc" | "w_v2_dem" | "w_v3_h2" | "w_v3_h3" | "w_v3_h5"
    rec_reweight_prereq: bool = False   # weight rec triples by normalized (0.5 + pr_ready + 0.25*efr)
    use_covers_edges: bool = False
    use_prereq_edges: bool = False
    query_mode: str = "global112"       # "global112" | "q_uniform" | "q_content"
    forgetting_mode: str = "legacy_cancel"  # "legacy_cancel" | "kc_anchor" | "per_kc_frkc"
    w_ml: float = 1.0
    w_pk: float = 1.0
    w_fr: float = 1.0
    use_prereq_hop: bool = False
    prereq_hop_weight: float = 0.25
    steps: int = 256
    lr: float = 1e-4
    align_weight: float = 0.10
    align_temp: float = 3.0
    align_num_negs: int = 1             # number of typed random negatives per positive
    struct_batch: int = 32              # structural (covers + prereq) triples per step
    struct_weight: float = 0.50         # loss multiplier for structural edges
    rec_batch: int = 16
    state_batch: int = 48
    n_neg: int = 16
    device: str = "cuda"


def _transe_loss_torch(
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
    """Exact PyTorch equivalent of tools.embedding_upgrade.train.gradients."""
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


def _sample_negatives_fast(
    h: np.ndarray,
    rel: np.ndarray,
    t: np.ndarray,
    mode: str,
    rng: np.random.Generator,
    typed_pools: list,
    type_code: np.ndarray,
    truth_head: Dict[Tuple[int, int], set],
    truth_tail: Dict[Tuple[int, int], set],
    n_neg: int,
) -> Tuple[np.ndarray, np.ndarray]:
    choose = np.empty((len(h), n_neg), dtype=np.int64)
    mask = np.ones(len(h), dtype=bool)
    endpoint = h if mode == "head" else t
    for i in range(len(h)):
        cands = typed_pools[int(type_code[endpoint[i]])]
        truth = truth_head.get((int(rel[i]), int(t[i])), set()) if mode == "head" else truth_tail.get((int(h[i]), int(rel[i])), set())
        if len(truth) >= len(cands) and all(int(x) in truth for x in cands):
            choose[i] = int(endpoint[i])
            mask[i] = False
            continue
        have = 0
        while have < n_neg:
            samp = cands[rng.integers(0, len(cands), size=max(32, n_neg * 2))]
            valid = [int(j) for j in samp if int(j) not in truth]
            take = min(len(valid), n_neg - have)
            if take > 0:
                choose[i, have : have + take] = valid[:take]
                have += take
    return choose, mask


def _build_truth_and_weights(triples: np.ndarray) -> Tuple[dict, dict, np.ndarray]:
    th = defaultdict(set)
    tt = defaultdict(set)
    hf = Counter()
    tf = Counter()
    for h, r, t in triples:
        hi, ri, ti = int(h), int(r), int(t)
        th[(ri, ti)].add(hi)
        tt[(hi, ri)].add(ti)
        hf[(hi, ri)] += 1
        tf[(ri, ti)] += 1
    w = np.array(
        [1.0 / np.sqrt(hf[(int(h), int(r))] + tf[(int(r), int(t))] + 6) for h, r, t in triples],
        dtype=np.float32,
    )
    return th, tt, w


def _build_prereq_parent_matrix(assets: UpgradeAssets) -> Tuple[np.ndarray, np.ndarray]:
    """Return (112, max_p) parent KC ids and (112, max_p) mask."""
    max_p = max((len(v) for v in assets.prereq_parents.values()), default=1)
    p_mat = np.zeros((N_KCS, max_p), dtype=np.int64)
    p_mask = np.zeros((N_KCS, max_p), dtype=np.float32)
    for k, ps in assets.prereq_parents.items():
        if ps:
            p_mat[k, : len(ps)] = ps
            p_mask[k, : len(ps)] = 1.0 / len(ps)
    return p_mat, p_mask


def score_items_q_grounded_torch(
    e: torch.Tensor,            # (1563, D)
    r: torch.Tensor,            # (306, D)
    kc_local_t: torch.Tensor,   # (112,)
    ex_local_t: torch.Tensor,   # (C,) local entity ids for items
    item_weights_t: torch.Tensor,  # (C, 112) normalized weights over Q_i (sum=1 per item)
    ml_ids_t: torch.Tensor,     # (U, 112)
    pk_ids_t: torch.Tensor,     # (U, 112)
    fr_ids_t: torch.Tensor,     # (U, C)
    frkc_ids_t: torch.Tensor,   # (U, 112)
    rel_rec: int,
    rel_prereq: int,
    cfg: ArmConfig,
    p_mat_t: torch.Tensor,      # (112, max_p)
    p_mask_t: torch.Tensor,     # (112, max_p)
    block: int = 64,
) -> torch.Tensor:
    """Compute exact differentiable Q-grounded or legacy global112 scores (U, C)."""
    device = e.device
    U = ml_ids_t.shape[0]
    C = ex_local_t.shape[0]
    ex_emb = e[ex_local_t]              # (C, D)
    kc_emb = e[kc_local_t]              # (112, D)
    rec_vec = r[rel_rec]                # (D,)
    scores = torch.empty((U, C), dtype=e.dtype, device=device)

    if cfg.forgetting_mode == "kc_anchor":
        kc_center = item_weights_t @ kc_emb  # (C, D)
    has_parents = (p_mask_t.sum(dim=1) > 0)  # (112,)
    item_has_parent_w = (item_weights_t * has_parents[None, :].to(e.dtype)).sum(dim=1).clamp(min=1e-8)

    for u in range(U):
        aq = (kc_emb + r[ml_ids_t[u]]) + rec_vec       # (112, D)
        bq = (kc_emb + r[pk_ids_t[u]]) + rec_vec       # (112, D)
        if cfg.forgetting_mode == "per_kc_frkc":
            fq = (kc_emb + r[frkc_ids_t[u]]) + rec_vec # (112, D)
        if cfg.use_prereq_hop:
            # Parent representation: e_p + r_mlkc(u, p) + r_prereq + r_rec, averaged across parents of k
            parent_states = (kc_emb + r[ml_ids_t[u]]) + r[rel_prereq] + rec_vec  # (112, D)
            # (112, max_p, D) -> weighted mean over parents -> (112, D)
            pq_k = (parent_states[p_mat_t] * p_mask_t[:, :, None]).sum(dim=1)     # (112, D)

        for start in range(0, C, block):
            sl = slice(start, min(start + block, C))
            ex_b = ex_emb[sl]                          # (B, D)
            w_b = item_weights_t[sl]                   # (B, 112)
            # (112, B)
            sm = 12.0 - (aq[:, None, :] - ex_b[None, :, :]).abs().sum(dim=-1)
            sp = 12.0 - (bq[:, None, :] - ex_b[None, :, :]).abs().sum(dim=-1)
            if cfg.query_mode == "global112":
                base = (cfg.w_ml * sm.sum(dim=0) + cfg.w_pk * sp.sum(dim=0)) / float(N_KCS)
            else:
                base = cfg.w_ml * (w_b * sm.T).sum(dim=1) + cfg.w_pk * (w_b * sp.T).sum(dim=1)

            if cfg.forgetting_mode == "legacy_cancel":
                fr_b = r[fr_ids_t[u, sl]]
                ef = ((ex_b + fr_b) + rec_vec - ex_b).abs().sum(dim=1)
                s_fr = cfg.w_fr * (12.0 - ef)
            elif cfg.forgetting_mode == "kc_anchor":
                fr_b = r[fr_ids_t[u, sl]]
                ef = (kc_center[sl] + fr_b + rec_vec - ex_b).abs().sum(dim=1)
                s_fr = cfg.w_fr * (12.0 - ef)
            elif cfg.forgetting_mode == "per_kc_frkc":
                sf = 12.0 - (fq[:, None, :] - ex_b[None, :, :]).abs().sum(dim=-1)
                if cfg.query_mode == "global112":
                    s_fr = cfg.w_fr * (sf.sum(dim=0) / float(N_KCS))
                else:
                    s_fr = cfg.w_fr * (w_b * sf.T).sum(dim=1)
            else:
                raise ValueError(f"Unknown forgetting_mode: {cfg.forgetting_mode}")

            tot = base + s_fr
            if cfg.use_prereq_hop:
                sp_hop = 12.0 - (pq_k[:, None, :] - ex_b[None, :, :]).abs().sum(dim=-1)  # (112, B)
                # Average over KCs in Q_i that have DAG parents (0 if none)
                w_pr = w_b * has_parents[None, :].to(e.dtype)
                raw_pr = (w_pr * sp_hop.T).sum(dim=1) / item_has_parent_w[sl]
                has_any_pr = (w_pr.sum(dim=1) > 0).to(e.dtype)
                tot = tot + cfg.prereq_hop_weight * raw_pr * has_any_pr
            scores[u, sl] = tot
    return scores


def train_arm_gpu(assets: UpgradeAssets, seed: int, cfg: ArmConfig) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Train/continue an arm on GPU strictly using 367 train data."""
    import time

    started = time.monotonic()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Initialize from frozen seed checkpoint (3600 steps, 1000-dim)
    e_init, r_base = model_arrays(seed, assets.entity_rows)
    dim = e_init.shape[1]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126]))

    # Extend relation matrix with covers (304) and prereq (305)
    scale = 1.0 / np.sqrt(dim)
    r_covers_init = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_prereq_init = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    r_init = np.vstack([r_base.astype(np.float32), r_covers_init, r_prereq_init])

    e = torch.tensor(e_init, dtype=torch.float32, device=device, requires_grad=True)
    r = torch.tensor(r_init, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([e, r], lr=cfg.lr)

    # Assemble active rec + state triples
    teacher = "w_new" if (cfg.use_w_new_rec and cfg.rec_teacher == "old") else cfg.rec_teacher
    rec_map = {
        "old": assets.old_rec_triples,
        "w_new": assets.w_new_rec_triples,
        "w_v2_cos": assets.w_v2_cos_triples,
        "w_v2_fpkc": assets.w_v2_fpkc_triples,
        "w_v2_dem": assets.w_v2_dem_triples,
        "w_v3_h2": assets.w_v3_h2_triples,
        "w_v3_h3": assets.w_v3_h3_triples,
        "w_v3_h5": assets.w_v3_h5_triples,
    }
    if teacher not in rec_map:
        raise ValueError(f"Unknown rec_teacher: {teacher}")
    rec_triples = rec_map[teacher]
    main_triples = np.vstack([rec_triples, assets.state_triples])
    th, tt, main_w = _build_truth_and_weights(main_triples)
    train_idx_lookup = {int(loc): idx for idx, loc in enumerate(assets.train_local_rows)}
    if cfg.rec_reweight_prereq:
        factors = np.array(
            [
                0.5 + assets.train_pr_ready[train_idx_lookup[int(ul)], int(assets.ex_pos_from_local[int(el)])]
                + 0.25 * assets.train_efr[train_idx_lookup[int(ul)], int(assets.ex_pos_from_local[int(el)])]
                for ul, _, el in rec_triples
            ],
            dtype=np.float32,
        )
        factors /= max(float(factors.mean()), 1e-8)
        main_w[: len(rec_triples)] *= factors
    rec_rows = np.arange(len(rec_triples))
    state_rows = np.arange(len(rec_triples), len(main_triples))

    # Optional structural edges (covers & prereq)
    struct_list = []
    if cfg.use_covers_edges:
        struct_list.append(assets.covers_triples)
    if cfg.use_prereq_edges and len(assets.prereq_triples) > 0:
        struct_list.append(assets.prereq_triples)
    if struct_list:
        struct_triples = np.vstack(struct_list)
        sth, stt, struct_w = _build_truth_and_weights(struct_triples)
        # Weight covers triples by content share when available
        if cfg.use_covers_edges:
            struct_w[: len(assets.covers_triples)] *= (1.0 + assets.covers_weights * 2.0)

    # Static tensors for fast alignment scoring
    kc_local_t = torch.tensor(assets.kc_local, dtype=torch.long, device=device)
    ex_local_t = torch.tensor(assets.ex_local, dtype=torch.long, device=device)
    if cfg.query_mode == "q_content":
        item_w_np = assets.w_content
    else:
        item_w_np = assets.q_norm
    item_w_t = torch.tensor(item_w_np, dtype=torch.float32, device=device)

    ml_train_t = torch.tensor(assets.ml_train, dtype=torch.long, device=device)
    pk_train_t = torch.tensor(assets.pk_train, dtype=torch.long, device=device)
    fr_train_t = torch.tensor(assets.fr_train, dtype=torch.long, device=device)
    frkc_train_t = torch.tensor(assets.frkc_train, dtype=torch.long, device=device)

    p_mat_np, p_mask_np = _build_prereq_parent_matrix(assets)
    p_mat_t = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32, device=device)
    has_parents_t = p_mask_t.sum(dim=1) > 0

    train_row_to_idx = {int(loc): idx for idx, loc in enumerate(assets.train_local_rows)}
    rec_truth_by_uidx = {}
    for u_loc, _, ex_loc in rec_triples:
        rec_truth_by_uidx.setdefault(train_row_to_idx[int(u_loc)], set()).add(int(assets.ex_pos_from_local[ex_loc]))

    cand_pool_items = assets.w_new_active_items if teacher in {"w_new", "w_v2_cos", "w_v2_fpkc", "w_v2_dem"} else np.arange(N_ITEMS)

    batch_rng, neg_rng, q_rng, struct_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, 20261124]).spawn(4)
    ]

    base_losses, align_losses, struct_losses = [], [], []
    for step in range(1, cfg.steps + 1):
        opt.zero_grad(set_to_none=True)
        row = np.r_[
            batch_rng.choice(rec_rows, cfg.rec_batch, replace=False),
            batch_rng.choice(state_rows, cfg.state_batch, replace=False),
        ]
        h, rel, t = main_triples[row].T
        mode = "head" if step % 2 else "tail"
        neg, ok = _sample_negatives_fast(
            h, rel, t, mode, neg_rng, assets.typed_pools, assets.type_code, th, tt, cfg.n_neg
        )
        loss_base = _transe_loss_torch(
            e,
            r,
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

        if struct_list:
            s_idx = struct_rng.choice(len(struct_triples), min(cfg.struct_batch, len(struct_triples)), replace=False)
            sh, sr, st = struct_triples[s_idx].T
            s_mode = "tail" if step % 2 else "head"
            s_neg, s_ok = _sample_negatives_fast(
                sh, sr, st, s_mode, neg_rng, assets.typed_pools, assets.type_code, sth, stt, cfg.n_neg
            )
            loss_struct = _transe_loss_torch(
                e,
                r,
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
            # Query alignment on the 16 rec positives (uid, rec, ex) in this batch
            u_locs = h[: cfg.rec_batch]
            pos_ex_locs = t[: cfg.rec_batch]
            pos_items = assets.ex_pos_from_local[pos_ex_locs]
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
                # item_ids_t: (B,) or (B, M) -> score shape matching input
                flat_ids = item_ids_t.reshape(-1)
                ex_b = e[ex_local_t[flat_ids]]                                  # (N, D)
                kc_e = e[kc_local_t]                                            # (112, D)
                rec_v = r[assets.rel_rec]
                # Expand user indices to match flat_ids
                if item_ids_t.ndim == 2:
                    u_rep = u_idx_t[:, None].expand(-1, item_ids_t.shape[1]).reshape(-1)
                else:
                    u_rep = u_idx_t
                if cfg.query_mode == "global112":
                    k_sub = torch.tensor(q_rng.choice(N_KCS, 16, replace=False), dtype=torch.long, device=device)
                    aq = kc_e[k_sub][None, :, :] + r[ml_train_t[u_rep][:, k_sub]] + rec_v
                    bq = kc_e[k_sub][None, :, :] + r[pk_train_t[u_rep][:, k_sub]] + rec_v
                    d_ml = (aq - ex_b[:, None, :]).abs().sum(dim=-1).mean(dim=1)
                    d_pk = (bq - ex_b[:, None, :]).abs().sum(dim=-1).mean(dim=1)
                    s_base = -(cfg.w_ml * d_ml + cfg.w_pk * d_pk)
                else:
                    w_b = item_w_t[flat_ids]                                    # (N, 112)
                    aq = kc_e[None, :, :] + r[ml_train_t[u_rep]] + rec_v        # (N, 112, D)
                    bq = kc_e[None, :, :] + r[pk_train_t[u_rep]] + rec_v        # (N, 112, D)
                    sm = 12.0 - (aq - ex_b[:, None, :]).abs().sum(dim=-1)       # (N, 112)
                    sp = 12.0 - (bq - ex_b[:, None, :]).abs().sum(dim=-1)       # (N, 112)
                    s_base = (w_b * (cfg.w_ml * sm + cfg.w_pk * sp)).sum(dim=1)

                if cfg.forgetting_mode == "legacy_cancel":
                    fr_b = r[fr_train_t[u_rep, flat_ids]]
                    s_fr = cfg.w_fr * (-(fr_b + rec_v).abs().sum(dim=1) if cfg.query_mode == "global112" else (12.0 - (fr_b + rec_v).abs().sum(dim=1)))
                elif cfg.forgetting_mode == "kc_anchor":
                    fr_b = r[fr_train_t[u_rep, flat_ids]]
                    kc_c = item_w_t[flat_ids] @ kc_e
                    s_fr = cfg.w_fr * (12.0 - (kc_c + fr_b + rec_v - ex_b).abs().sum(dim=1))
                elif cfg.forgetting_mode == "per_kc_frkc":
                    fq = kc_e[None, :, :] + r[frkc_train_t[u_rep]] + rec_v
                    sf = 12.0 - (fq - ex_b[:, None, :]).abs().sum(dim=-1)
                    if cfg.query_mode == "global112":
                        s_fr = cfg.w_fr * sf.mean(dim=1)
                    else:
                        s_fr = cfg.w_fr * (item_w_t[flat_ids] * sf).sum(dim=1)
                else:
                    raise ValueError(cfg.forgetting_mode)

                tot = s_base + s_fr
                if cfg.use_prereq_hop and cfg.query_mode != "global112":
                    p_states = kc_e[None, :, :] + r[ml_train_t[u_rep]] + r[assets.rel_prereq] + rec_v
                    pq_k = (p_states[:, p_mat_t, :] * p_mask_t[None, :, :, None]).sum(dim=2)
                    sp_hop = 12.0 - (pq_k - ex_b[:, None, :]).abs().sum(dim=-1)
                    w_pr = item_w_t[flat_ids] * has_parents_t[None, :].float()
                    denom = w_pr.sum(dim=1).clamp(min=1e-8)
                    has_any = (w_pr.sum(dim=1) > 0).float()
                    tot = tot + cfg.prereq_hop_weight * ((w_pr * sp_hop).sum(dim=1) / denom) * has_any
                return tot.reshape(item_ids_t.shape)

            s_pos = batch_query_score(pos_item_t)                               # (B,)
            s_neg = batch_query_score(neg_item_t)                               # (B, M)
            loss_align = F.softplus((s_neg - s_pos[:, None]) / cfg.align_temp).mean()
            total_loss = total_loss + cfg.align_weight * loss_align
            align_losses.append(float(loss_align.detach().cpu()))

        total_loss.backward()
        opt.step()

    e_np = e.detach().cpu().numpy()
    r_np = r.detach().cpu().numpy()
    if not (np.isfinite(e_np).all() and np.isfinite(r_np).all()):
        raise RuntimeError(f"Non-finite weights in arm {cfg.name}")

    return e_np, r_np, {
        "name": cfg.name,
        "seed": seed,
        "train_seconds": round(time.monotonic() - started, 3),
        "mean_base_loss": float(np.mean(base_losses)),
        "mean_align_loss": float(np.mean(align_losses)) if align_losses else None,
        "mean_struct_loss": float(np.mean(struct_losses)) if struct_losses else None,
        "device": str(device),
    }


@torch.no_grad()
def evaluate_valid_scores_gpu(
    assets: UpgradeAssets, e_np: np.ndarray, r_np: np.ndarray, pool: np.ndarray, cfg: ArmConfig
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Score the 92 validation students over 729 pool and compute IN_Q / OUT_Q correlation."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    kc_local_t = torch.tensor(assets.kc_local, dtype=torch.long, device=device)
    ex_pool_t = torch.tensor(assets.ex_local[pool], dtype=torch.long, device=device)

    if cfg.query_mode == "q_content":
        item_w_np = assets.w_content[pool]
    else:
        item_w_np = assets.q_norm[pool]
    item_w_t = torch.tensor(item_w_np, dtype=torch.float32, device=device)

    ml_t = torch.tensor(assets.ml_valid, dtype=torch.long, device=device)
    pk_t = torch.tensor(assets.pk_valid, dtype=torch.long, device=device)
    fr_t = torch.tensor(assets.fr_valid[:, pool], dtype=torch.long, device=device)
    frkc_t = torch.tensor(assets.frkc_valid, dtype=torch.long, device=device)
    p_mat_np, p_mask_np = _build_prereq_parent_matrix(assets)
    p_mat_t = torch.tensor(p_mat_np, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(p_mask_np, dtype=torch.float32, device=device)

    scores_t = score_items_q_grounded_torch(
        e, r, kc_local_t, ex_pool_t, item_w_t, ml_t, pk_t, fr_t, frkc_t,
        assets.rel_rec, assets.rel_prereq, cfg, p_mat_t, p_mask_t
    )
    scores = scores_t.cpu().numpy().astype(np.float64)

    # Measure IN_Q vs OUT_Q attribution fidelity across the 92 valid students
    q_pool_t = torch.tensor(assets.q[pool].T, dtype=torch.bool, device=device)  # (112, 729)
    ex_emb = e[ex_pool_t]
    kc_emb = e[kc_local_t]
    rec_v = r[assets.rel_rec]
    in_corrs, out_corrs, in_var_shares = [], [], []
    for u in range(len(assets.valid_uids)):
        aq = (kc_emb + r[ml_t[u]]) + rec_v
        sm = 12.0 - (aq[:, None, :] - ex_emb[None, :, :]).abs().sum(dim=-1)  # (112, 729)
        if cfg.query_mode == "global112":
            ml_in = (sm * q_pool_t).sum(dim=0) / float(N_KCS)
            ml_out = (sm * (~q_pool_t)).sum(dim=0) / float(N_KCS)
        else:
            ml_in = (item_w_t.T * sm).sum(dim=0)
            ml_out = torch.zeros_like(ml_in)
        s_u = scores_t[u]
        ml_in_np, ml_out_np, s_np = ml_in.cpu().numpy(), ml_out.cpu().numpy(), s_u.cpu().numpy()
        in_corrs.append(float(np.corrcoef(ml_in_np, s_np)[0, 1]) if np.std(ml_in_np) > 1e-12 else 0.0)
        out_corrs.append(float(np.corrcoef(ml_out_np, s_np)[0, 1]) if np.std(ml_out_np) > 1e-12 else 0.0)
        in_var_shares.append(float(np.var(ml_in_np) / max(np.var(s_np), 1e-12)))

    diag = {
        "ml_in_q_corr_mean": float(np.mean(in_corrs)),
        "ml_out_q_corr_mean": float(np.mean(out_corrs)),
        "ml_in_q_var_share": float(np.mean(in_var_shares)),
    }
    return scores, diag
