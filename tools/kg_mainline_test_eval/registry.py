"""Immutable track registry and SHA-256 verification for frozen KG mainline checkpoints.

Future candidate architectures can be registered by appending a new TrackSpec
without modifying or re-running any previously sealed track.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
SEEDS: Tuple[int, ...] = (42, 43, 44)


@dataclass(frozen=True)
class TrackSpec:
    """Frozen specification for one physically isolated evaluation track."""

    track_id: str
    display_name: str
    family: str
    scorer_kind: str  # "innovation" | "joint"
    checkpoint_dir: str  # repo-root relative path
    hashes_json: str     # repo-root relative path to source artifact_hashes.json
    seeds: Tuple[int, ...] = SEEDS
    uses_ability_anchor: bool = False
    expected_lvl_delta_zero: bool = False
    is_reference_anchor: bool = False
    notes: str = ""
    config_overrides: Dict[str, Any] = field(default_factory=dict)


DEFAULT_TRACKS: Tuple[TrackSpec, ...] = (
    TrackSpec(
        track_id="track_00_corebal035",
        display_name="Core_Bal035",
        family="Layer-1 Backbone (Ref)",
        scorer_kind="innovation",
        checkpoint_dir="runs/kg_graph_innovation_20261127/confirm_3seed/Core_Bal035",
        hashes_json="runs/kg_graph_innovation_20261127/artifact_hashes.json",
        uses_ability_anchor=False,
        expected_lvl_delta_zero=True,
        is_reference_anchor=True,
        notes="Frozen Layer-1 Q-grounded backbone (1563 active entities, zpd=0.0).",
        config_overrides={
            "name": "Core_Bal035",
            "use_diff_anchors": False,
            "zpd_branch_weight": 0.0,
            "w_ml": 1.0,
            "w_pk": 0.35,
            "w_fr": 0.35,
            "prereq_hop_weight": 0.20,
        },
    ),
    TrackSpec(
        track_id="track_A1_strip00",
        display_name="PTKG_Strip00_PureConcept",
        family="Route A1 (Pure Graph Minimal)",
        scorer_kind="innovation",
        checkpoint_dir="runs/kg_ptkg_strip_zpd_20261215/confirm_3seed/Strip_00_NoAnchors_NoZPD",
        hashes_json="runs/kg_ptkg_strip_zpd_20261215/artifact_hashes.json",
        uses_ability_anchor=False,
        expected_lvl_delta_zero=True,
        is_reference_anchor=False,
        notes="StratLap + denoised covers + coreq/subset aux + spectral; 0 new entities, 0 scoring edits (zpd=0.0).",
        config_overrides={
            "name": "Strip_00_NoAnchors_NoZPD",
            "use_denoised_covers": True,
            "use_coreq_edges": True,
            "use_subset_edges": True,
            "use_diff_anchors": False,
            "zpd_branch_weight": 0.0,
            "w_ml": 1.0,
            "w_pk": 0.35,
            "w_fr": 0.35,
            "prereq_hop_weight": 0.20,
        },
    ),
    TrackSpec(
        track_id="track_A2_strip01",
        display_name="PTKG_Strip01_WithAnchors",
        family="Route A2 (Pure Graph Complete)",
        scorer_kind="innovation",
        checkpoint_dir="runs/kg_ptkg_strip_zpd_20261215/confirm_3seed/Strip_01_KeepAnchors_NoZPD",
        hashes_json="runs/kg_ptkg_strip_zpd_20261215/artifact_hashes.json",
        uses_ability_anchor=False,
        expected_lvl_delta_zero=False,
        is_reference_anchor=False,
        notes="Strip_00 + 21 train-only difficulty/ability anchor edges; 0 scoring edits (zpd=0.0).",
        config_overrides={
            "name": "Strip_01_KeepAnchors_NoZPD",
            "use_denoised_covers": True,
            "use_coreq_edges": True,
            "use_subset_edges": True,
            "use_diff_anchors": True,
            "zpd_branch_weight": 0.0,
            "w_ml": 1.0,
            "w_pk": 0.35,
            "w_fr": 0.35,
            "prereq_hop_weight": 0.20,
        },
    ),
    TrackSpec(
        track_id="track_B_joint_sharp",
        display_name="Joint_SharpL045",
        family="Route B (Graph + HyperCog SoftMin)",
        scorer_kind="joint",
        checkpoint_dir="runs/kg_ptkg_hypercog_joint_20261208/confirm_3seed/Joint_04_Joint_SharpL045",
        hashes_json="runs/kg_ptkg_hypercog_joint_20261208/artifact_hashes.json",
        uses_ability_anchor=True,
        expected_lvl_delta_zero=False,
        is_reference_anchor=False,
        notes="Frozen 12/08 PTKG_Unified + HyperCog SoftMin (lambda=0.45, tau=0.8, zpd=0.05).",
        config_overrides={
            "name": "Joint_04_Joint_SharpL045",
            "use_denoised_covers": True,
            "use_coreq_edges": True,
            "use_subset_edges": True,
            "use_diff_anchors": True,
            "zpd_branch_weight": 0.05,
            "w_ml": 1.0,
            "w_pk": 0.35,
            "w_fr": 0.35,
            "prereq_hop_weight": 0.20,
            "agg_mode": "softmin",
            "conj_lambda": 0.45,
            "conj_tau": 0.8,
        },
    ),
)

TRACK_BY_ID: Dict[str, TrackSpec] = {spec.track_id: spec for spec in DEFAULT_TRACKS}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_tracks(track_ids: List[str] | None = None) -> List[TrackSpec]:
    """Return requested tracks in canonical order."""
    if not track_ids:
        return list(DEFAULT_TRACKS)
    resolved = []
    seen = set()
    for tid in track_ids:
        if tid not in TRACK_BY_ID:
            raise KeyError(f"Unknown track_id: {tid}. Available: {list(TRACK_BY_ID)}")
        if tid in seen:
            raise ValueError(f"Duplicate track_id requested: {tid}")
        seen.add(tid)
        resolved.append(TRACK_BY_ID[tid])
    return resolved


def verify_track_frozen_hashes(spec: TrackSpec, root: Path = ROOT) -> Dict[str, str]:
    """Verify every frozen seed checkpoint of a track against its sealed artifact_hashes.json."""
    hash_path = (root / spec.hashes_json).resolve()
    if not hash_path.is_file():
        raise FileNotFoundError(f"Missing sealed artifact_hashes.json for {spec.track_id}: {hash_path}")
    manifest = json.loads(hash_path.read_text(encoding="utf-8-sig"))
    entries = manifest.get("files", manifest)
    if not isinstance(entries, dict):
        raise ValueError(f"Malformed artifact_hashes.json: {hash_path}")

    hash_dir = hash_path.parent
    ckpt_dir = (root / spec.checkpoint_dir).resolve()
    verified: Dict[str, str] = {}
    for seed in spec.seeds:
        ckpt_path = ckpt_dir / f"seed{seed}.npz"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing frozen checkpoint: {ckpt_path}")
        rel_root = ckpt_path.relative_to(root.resolve()).as_posix()
        rel_dir = ckpt_path.relative_to(hash_dir).as_posix()
        if rel_root in entries:
            expected = entries[rel_root]
        elif rel_dir in entries:
            expected = entries[rel_dir]
        else:
            raise KeyError(
                f"Checkpoint {rel_root} (or {rel_dir}) not registered in {spec.hashes_json}"
            )
        actual = sha256_file(ckpt_path)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {rel_root}: expected {expected}, got {actual}"
            )
        verified[rel_root] = actual
    verified[hash_path.relative_to(root.resolve()).as_posix()] = sha256_file(hash_path)
    return verified
