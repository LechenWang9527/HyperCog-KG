"""Phase 1: Strictly isolated, prefix-only forward inference for frozen KG mainline tracks.

Hard firewall guarantees:
- NEVER imports HeldOut, Validation, tools.embedding_upgrade.evaluate, cogeer_acc, or po_seen.
- NEVER reads stability/test/results.npz, reference.npz, or any suffix step rows.
- In dev55 mode, physically refuses to read any byte belonging to lock60 UIDs.
- Acquires an exclusive atomic lock per track so sealed track predictions cannot be overwritten.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch

from tools.embedding_upgrade.data import ROOT, SEM, SOURCE, dictionary, history, mixed_rows
from tools.kg_core_upgrade.data import (
    N_ITEMS,
    N_KCS,
    _read_train_prefix_steps,
    build_train_prereq_dag,
)
from tools.kg_graph_innovation.kg_builder import N_LVL_BINS
from tools.kg_graph_innovation.model import InnovationConfig, score_items_innovation_torch
from tools.kg_ptkg_hypercog_joint.joint import JointConfig, score_items_joint_torch

from .registry import TrackSpec, sha256_file, verify_track_frozen_hashes

POOL_729_JSON = ROOT / "runs/kg_edu_baselines_20261124/inputs/pool_729.json"
CONTENT_NPZ = ROOT / "runs/content_local_probe_20261104/content.npz"
Q_CSV = ROOT / "data/processed/kg4ex_algebra/Q.csv"
EXPANDED_PREFIX = SOURCE / "prefix_sequences.npz"
TRAIN_SOURCE = SOURCE / "original_steps.npz"
FORGETTING_NPZ = SOURCE / "forgetting_prefix.npz"
MASTERY_NPY = SOURCE / "baseline_rasch/vectors.npy"
DEMAND_NPY = SEM / "vectors/control.npy"


@dataclass(frozen=True)
class StaticTrainPrior:
    """Strictly 367-train and static item/KC prior arrays (zero valid/test dependency)."""

    q: np.ndarray               # (1084, 112) uint8
    w_content: np.ndarray       # (1084, 112) float32
    pool: np.ndarray            # (729,) int64 sorted ascending
    kc_local: np.ndarray        # (112,) int64
    ex_local: np.ndarray        # (1084,) int64
    n_base_entities: int        # 1563
    rel_rec: int                # 303
    rel_prereq: int             # 305
    p_mat: np.ndarray           # (112, max_deg) int64
    p_mask: np.ndarray          # (112, max_deg) float32
    rid: Dict[str, int]


@dataclass(frozen=True)
class AuthorizedPrefixFeatures:
    """Strictly 80% prefix features for the authorized evaluation UIDs only."""

    eval_uids: np.ndarray           # (N,) int64
    ml_ids: np.ndarray              # (N, 112) int64
    pk_ids: np.ndarray              # (N, 112) int64
    frkc_ids: np.ndarray            # (N, 112) int64
    ability_lvl_local: np.ndarray   # (N,) int64 in 1563..1583
    prefix_audit: Dict[str, object]


def _build_parent_matrix_from_dict(prereq_parents: Dict[int, List[int]]) -> Tuple[np.ndarray, np.ndarray]:
    max_deg = max((len(v) for v in prereq_parents.values()), default=1)
    max_deg = max(max_deg, 1)
    p_mat = np.zeros((N_KCS, max_deg), dtype=np.int64)
    p_mask = np.zeros((N_KCS, max_deg), dtype=np.float32)
    for k, parents in prereq_parents.items():
        if parents:
            w = 1.0 / len(parents)
            for slot, p_id in enumerate(parents):
                p_mat[k, slot] = int(p_id)
                p_mask[k, slot] = float(w)
    return p_mat, p_mask


def load_train_static_prior(train_uids: Tuple[int, ...], root: Path = ROOT) -> StaticTrainPrior:
    """Build static item/KC maps and 367-train prerequisite DAG without touching valid or test."""
    allowed_students = {f"uid{u}" for u in train_uids}
    eid = dictionary("entities.dict")
    rid = dictionary("relations.dict")
    rel_rec = int(rid["rec"])
    rel_prereq = len(rid) + 1  # 305

    allowed = {k: v for k, v in eid.items() if not k.startswith("uid") or k in allowed_students}
    entity_rows = np.asarray(sorted(allowed.values()), dtype=np.int64)
    index = np.full(len(eid), -1, dtype=np.int64)
    index[entity_rows] = np.arange(len(entity_rows), dtype=np.int64)
    lookup = {k: int(index[v]) for k, v in allowed.items()}
    if len(entity_rows) != 1563:
        raise RuntimeError(f"Expected 1563 base entities (367 train + 112 kc + 1084 ex), got {len(entity_rows)}")

    kc_local = np.asarray([lookup[f"kc{k}"] for k in range(N_KCS)], dtype=np.int64)
    ex_local = np.asarray([lookup[f"ex{i}"] for i in range(N_ITEMS)], dtype=np.int64)

    q = np.loadtxt(root / "data/processed/kg4ex_algebra/Q.csv", delimiter=",", dtype=np.uint8)
    q_norm = (q / q.sum(axis=1, keepdims=True)).astype(np.float32)
    with np.load(root / "runs/content_local_probe_20261104/content.npz", allow_pickle=False) as cz:
        raw_cw = np.asarray(cz["weights"], dtype=np.float64)
    row_sums = raw_cw.sum(axis=1, keepdims=True)
    w_content = np.where(row_sums > 0, raw_cw / np.where(row_sums > 0, row_sums, 1.0), q_norm).astype(np.float32)

    pool_raw = json.loads((root / "runs/kg_edu_baselines_20261124/inputs/pool_729.json").read_text(encoding="utf-8-sig"))
    pool_list = pool_raw["pool"] if isinstance(pool_raw, dict) else pool_raw
    pool = np.asarray(pool_list, dtype=np.int64)
    if len(pool) != 729 or np.any(np.diff(pool) <= 0):
        raise ValueError("Invalid static pool_729.json")

    _, _, _, prefix_by_uid = _read_train_prefix_steps(list(train_uids))
    prereq_parents, _, _ = build_train_prereq_dag(list(train_uids), prefix_by_uid)
    p_mat, p_mask = _build_parent_matrix_from_dict(prereq_parents)

    return StaticTrainPrior(
        q=q,
        w_content=w_content,
        pool=pool,
        kc_local=kc_local,
        ex_local=ex_local,
        n_base_entities=len(entity_rows),
        rel_rec=rel_rec,
        rel_prereq=rel_prereq,
        p_mat=p_mat,
        p_mask=p_mask,
        rid=rid,
    )


def audit_eval_prefix_and_frkc(
    eval_uids: List[int],
    frkc_stored: np.ndarray,
    *,
    train_source: Path = TRAIN_SOURCE,
    expanded_prefix: Path = EXPANDED_PREFIX,
) -> Dict[str, object]:
    """Verify 80% prefix cutoff and exact FRKC reconstruction from expanded prefixes only."""
    positions = sorted({p for u in eval_uids for p in (int(u), int(u) + 1)})
    original = dict(zip(positions, mixed_rows(train_source, positions, "offsets")))
    expanded = dict(zip(positions, mixed_rows(expanded_prefix, positions, "offsets")))
    cuts = mixed_rows(train_source, eval_uids, "cut_steps")
    lengths = np.asarray([original[u + 1] - original[u] for u in eval_uids], dtype=np.int64)
    np.testing.assert_array_equal(cuts, np.floor(0.8 * lengths).astype(np.int64))

    orig_rows = [i for u, cut in zip(eval_uids, cuts) for i in range(original[u], original[u] + int(cut))]
    exp_rows = [i for u in eval_uids for i in range(expanded[u], expanded[u + 1])]
    expected = mixed_rows(train_source, orig_rows, "source_rows")
    raw = mixed_rows(expanded_prefix, exp_rows, "source_rows")
    concept = mixed_rows(expanded_prefix, exp_rows, "concepts")
    times = mixed_rows(expanded_prefix, exp_rows, "timestamps")
    starts = np.r_[0, np.cumsum([expanded[u + 1] - expanded[u] for u in eval_uids])]

    max_frkc_diff = 0.0
    for row, (begin, end) in enumerate(zip(starts, starts[1:])):
        steps = raw[begin:end]
        selected = steps[np.r_[True, steps[1:] != steps[:-1]]]
        stop = int(cuts[:row].sum())
        np.testing.assert_array_equal(selected, expected[stop : stop + int(cuts[row])])

        state = np.ones(N_KCS, dtype=np.float64)
        last: Dict[int, int] = {}
        written: Dict[int, int] = {}
        for k, t in zip(concept[begin:end], times[begin:end]):
            k, t = int(k), int(t)
            if k not in written or written[k] < t:
                gap = round((t - last[k]) / 600000.0, 3) if k in last else 0.0
                state[k] = round(1.0 - float(np.exp(-gap)), 2)
                written[k] = t
            last[k] = t
        diff = float(np.max(np.abs(state.astype(np.float32) - frkc_stored[row].astype(np.float32))))
        max_frkc_diff = max(max_frkc_diff, diff)
        if diff > 1e-6:
            raise ValueError(f"Stored FRKC disagrees with 80% prefix state for uid={eval_uids[row]}: max_diff={diff}")

    return {
        "eval_students": len(eval_uids),
        "original_prefix_steps": len(orig_rows),
        "expanded_prefix_events": len(exp_rows),
        "cut_rule_verified": True,
        "expanded_source_rows_equal": True,
        "frkc_exact_prefix_match": True,
        "frkc_max_abs_diff": float(max_frkc_diff),
    }


def _level_bin_index(p: float) -> int:
    return int(np.clip(np.rint(float(p) * (N_LVL_BINS - 1)), 0, N_LVL_BINS - 1))


def load_authorized_prefix_features(
    train_uids: Tuple[int, ...],
    eval_uids: Tuple[int, ...],
    forbidden_uids: frozenset[int],
    rid: Dict[str, int],
    n_base_entities: int,
    *,
    run_prefix_audit: bool = True,
) -> AuthorizedPrefixFeatures:
    """Load strictly 80% prefix features for eval_uids only, enforcing zero forbidden access."""
    eval_list = [int(u) for u in eval_uids]
    if set(eval_list) & set(forbidden_uids):
        raise PermissionError("Requested eval_uids intersects forbidden lock60 UIDs")
    if set(eval_list) & set(train_uids):
        raise ValueError("Requested eval_uids intersects train_uids")

    m_eval = mixed_rows(MASTERY_NPY, eval_list)
    p_eval = mixed_rows(DEMAND_NPY, eval_list)
    frkc_eval = mixed_rows(FORGETTING_NPZ, eval_list, "FRKC")

    audit = (
        audit_eval_prefix_and_frkc(eval_list, frkc_eval)
        if run_prefix_audit
        else {"eval_students": len(eval_list), "skipped_in_synthetic_test": True}
    )

    # 80% prefix pass rate strictly from authorized eval_uids (used only by tracks with zpd_branch_weight > 0)
    n_eval, s_eval, _, _ = history(list(train_uids), eval_list)
    p_stu = np.divide(s_eval.sum(axis=1), np.maximum(n_eval.sum(axis=1), 1.0))
    ability_lvl_local = np.asarray(
        [n_base_entities + _level_bin_index(p_stu[i]) for i in range(len(eval_list))],
        dtype=np.int64,
    )

    def to_rel_ids(prefix: str, mat: np.ndarray) -> np.ndarray:
        return np.array([[rid[f"{prefix}{round(float(v), 2)}"] for v in row] for row in mat], dtype=np.int64)

    return AuthorizedPrefixFeatures(
        eval_uids=np.asarray(eval_list, dtype=np.int64),
        ml_ids=to_rel_ids("mlkc", m_eval),
        pk_ids=to_rel_ids("pkc", p_eval),
        frkc_ids=to_rel_ids("exfr", frkc_eval),
        ability_lvl_local=ability_lvl_local,
        prefix_audit=audit,
    )


def _initial_anchor_slice(seed: int, dim: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126]))
    scale = 1.0 / np.sqrt(dim)
    _ = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    _ = rng.uniform(-scale, scale, size=(1, dim)).astype(np.float32)
    _ = rng.uniform(-scale, scale, size=(8, dim)).astype(np.float32)
    return rng.uniform(-scale, scale, size=(N_LVL_BINS, dim)).astype(np.float32)


@torch.no_grad()
def score_frozen_checkpoint(
    spec: TrackSpec,
    e_np: np.ndarray,
    r_np: np.ndarray,
    prior: StaticTrainPrior,
    feats: AuthorizedPrefixFeatures,
    *,
    device_str: str = "cuda",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Pure read-only forward scoring on authorized prefix features (zero gradient, zero state mutation)."""
    if e_np.shape != (prior.n_base_entities + N_LVL_BINS, 1000):
        raise ValueError(f"Unexpected entity matrix shape for {spec.track_id}: {e_np.shape}")
    if r_np.shape != (415, 1000):
        raise ValueError(f"Unexpected relation matrix shape for {spec.track_id}: {r_np.shape}")

    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    e = torch.tensor(e_np, dtype=torch.float32, device=device)
    r = torch.tensor(r_np, dtype=torch.float32, device=device)
    kc_local_t = torch.tensor(prior.kc_local, dtype=torch.long, device=device)
    ex_pool_t = torch.tensor(prior.ex_local[prior.pool], dtype=torch.long, device=device)
    item_w_t = torch.tensor(prior.w_content[prior.pool], dtype=torch.float32, device=device)
    ml_t = torch.tensor(feats.ml_ids, dtype=torch.long, device=device)
    pk_t = torch.tensor(feats.pk_ids, dtype=torch.long, device=device)
    frkc_t = torch.tensor(feats.frkc_ids, dtype=torch.long, device=device)
    ability_t = torch.tensor(feats.ability_lvl_local, dtype=torch.long, device=device)
    p_mat_t = torch.tensor(prior.p_mat, dtype=torch.long, device=device)
    p_mask_t = torch.tensor(prior.p_mask, dtype=torch.float32, device=device)

    if spec.scorer_kind == "innovation":
        cfg = InnovationConfig(**spec.config_overrides, device=str(device))
        scores_t = score_items_innovation_torch(
            e, r, kc_local_t, ex_pool_t, item_w_t, ml_t, pk_t, frkc_t, ability_t,
            prior.rel_rec, prior.rel_prereq, cfg, p_mat_t, p_mask_t,
        )
    elif spec.scorer_kind == "joint":
        cfg = JointConfig(**spec.config_overrides, device=str(device))
        scores_t = score_items_joint_torch(
            e, r, kc_local_t, ex_pool_t, item_w_t, ml_t, pk_t, frkc_t, ability_t,
            prior.rel_rec, prior.rel_prereq, cfg, p_mat_t, p_mask_t,
        )
    else:
        raise ValueError(f"Unknown scorer_kind: {spec.scorer_kind}")

    scores = scores_t.cpu().numpy().astype(np.float64)
    if not np.isfinite(scores).all():
        raise RuntimeError(f"Non-finite scores produced by {spec.track_id}")

    # Compute IN_Q ml attribution diagnostic (OUT_Q is strictly 0.0 by construction)
    ex_emb = e[ex_pool_t]
    kc_emb = e[kc_local_t]
    rec_v = r[prior.rel_rec]
    in_corrs, in_var_shares = [], []
    for u in range(len(feats.eval_uids)):
        aq = (kc_emb + r[ml_t[u]]) + rec_v
        sm = 12.0 - (aq[:, None, :] - ex_emb[None, :, :]).abs().sum(dim=-1)
        ml_in = (item_w_t.T * sm).sum(dim=0).cpu().numpy()
        s_np = scores[u]
        in_corrs.append(float(np.corrcoef(ml_in, s_np)[0, 1]) if np.std(ml_in) > 1e-12 else 0.0)
        in_var_shares.append(float(np.var(ml_in) / max(np.var(s_np), 1e-12)))

    return scores, {
        "ml_in_q_corr_mean": float(np.mean(in_corrs)),
        "ml_out_q_corr_mean": 0.0,
        "ml_in_q_var_share": float(np.mean(in_var_shares)),
    }


def run_track_prediction(
    spec: TrackSpec,
    prior: StaticTrainPrior,
    feats: AuthorizedPrefixFeatures,
    track_out_dir: Path,
    *,
    mode: str,
    root: Path = ROOT,
    device_str: str = "cuda",
) -> Path:
    """Atomically lock, hash-verify, score, and seal one isolated track's predictions."""
    lock_path = track_out_dir / "track_run.lock"
    if lock_path.exists():
        raise FileExistsError(f"Track lock already exists (refusing overwrite): {lock_path}")
    verified_inputs = verify_track_frozen_hashes(spec, root=root)
    track_out_dir.mkdir(parents=True, exist_ok=True)

    with lock_path.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "track_id": spec.track_id,
                "mode": mode,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "n_eval_students": int(len(feats.eval_uids)),
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    ckpt_dir = (root / spec.checkpoint_dir).resolve()
    seed_scores: List[np.ndarray] = []
    seed_diags: List[Dict[str, float]] = []
    lvl_deltas: List[float] = []

    for seed in spec.seeds:
        with np.load(ckpt_dir / f"seed{seed}.npz", allow_pickle=False) as z:
            e_np = z["entity"].copy()
            r_np = z["relation"].copy()
        lvl_delta = float(np.max(np.abs(e_np[prior.n_base_entities :] - _initial_anchor_slice(seed, e_np.shape[1]))))
        lvl_deltas.append(lvl_delta)
        if spec.expected_lvl_delta_zero and lvl_delta > 0.0:
            raise AssertionError(
                f"Expected untouched 21 anchors for {spec.track_id} seed{seed}, got max_delta={lvl_delta}"
            )
        sc, diag = score_frozen_checkpoint(spec, e_np, r_np, prior, feats, device_str=device_str)
        seed_scores.append(sc)
        seed_diags.append(diag)

    scores_3s = np.stack(seed_scores, axis=0)
    pred_path = track_out_dir / "predictions.npz"
    np.savez_compressed(
        pred_path,
        uids=feats.eval_uids,
        pool=prior.pool,
        seeds=np.asarray(spec.seeds, dtype=np.int64),
        scores=scores_3s,
    )

    manifest = {
        "track_id": spec.track_id,
        "display_name": spec.display_name,
        "family": spec.family,
        "scorer_kind": spec.scorer_kind,
        "mode": mode,
        "n_eval_students": int(len(feats.eval_uids)),
        "pool_size": int(len(prior.pool)),
        "seeds": list(spec.seeds),
        "uses_ability_anchor": spec.uses_ability_anchor,
        "is_reference_anchor": spec.is_reference_anchor,
        "notes": spec.notes,
        "config_overrides": spec.config_overrides,
        "lvl_anchor_max_abs_delta_per_seed": lvl_deltas,
        "attribution_per_seed": seed_diags,
        "attribution_mean": {
            "ml_in_q_corr_mean": float(np.mean([d["ml_in_q_corr_mean"] for d in seed_diags])),
            "ml_out_q_corr_mean": 0.0,
            "ml_in_q_var_share": float(np.mean([d["ml_in_q_var_share"] for d in seed_diags])),
        },
        "prefix_audit": feats.prefix_audit,
        "verified_input_hashes": verified_inputs,
        "predictions_sha256": sha256_file(pred_path),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = track_out_dir / "track_manifest.json"
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return pred_path
