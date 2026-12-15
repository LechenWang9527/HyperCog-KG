"""CLI entrypoint for isolated, zero-leakage held-out evaluation of frozen KG mainline tracks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.kg_mainline_test_eval.registry import (
    DEFAULT_TRACKS,
    resolve_tracks,
    verify_track_frozen_hashes,
)
from tools.kg_mainline_test_eval.vault import MODES, authorize_eval_split

OUT_ROOT = ROOT / "runs/kg_mainline_test_20261215"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated held-out evaluation for frozen KG mainline tracks."
    )
    parser.add_argument("--mode", choices=MODES, default="dev55")
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=None,
        help=f"Track IDs to evaluate (default: all {[t.track_id for t in DEFAULT_TRACKS]}).",
    )
    parser.add_argument(
        "--phase",
        choices=("preflight", "predict", "score", "all"),
        default="preflight",
    )
    parser.add_argument("--authorize-test", action="store_true")
    parser.add_argument("--authorize-full-test", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    specs = resolve_tracks(args.tracks)

    if args.phase == "preflight":
        print(f"=== Preflight gate (read-only, zero test data access): mode={args.mode} ===")
        for spec in specs:
            verified = verify_track_frozen_hashes(spec, root=ROOT)
            print(
                f"[OK] {spec.track_id:24s} ({spec.display_name:24s}) "
                f"scorer={spec.scorer_kind:10s} zpd={spec.config_overrides.get('zpd_branch_weight', 0.0):.2f} "
                f"verified_files={len(verified)}"
            )
        print(f"All {len(specs)} frozen track checkpoint SHA-256 hashes verified cleanly.")
        return

    # Real phases require explicit authorization before reading any test split data
    split = authorize_eval_split(
        args.mode,
        authorize_test=args.authorize_test,
        authorize_full_test=args.authorize_full_test,
        out_root=args.out_root,
    )
    mode_dir = args.out_root / split.mode

    if args.phase in ("predict", "all"):
        from tools.kg_mainline_test_eval.predict import (
            load_authorized_prefix_features,
            load_train_static_prior,
            run_track_prediction,
        )

        prior = load_train_static_prior(split.train_uids, root=ROOT)
        feats = load_authorized_prefix_features(
            split.train_uids, split.eval_uids, split.forbidden_uids, prior.rid, prior.n_base_entities
        )
        print(
            f"[PREFIX AUDIT OK] mode={split.mode} students={len(feats.eval_uids)} "
            f"orig_steps={feats.prefix_audit['original_prefix_steps']} "
            f"frkc_max_diff={feats.prefix_audit['frkc_max_abs_diff']:.2e}",
            flush=True,
        )
        for spec in specs:
            track_dir = mode_dir / "tracks" / spec.track_id
            pred_path = run_track_prediction(
                spec, prior, feats, track_dir, mode=split.mode, root=ROOT, device_str=args.device
            )
            print(f"[PREDICTED] {spec.track_id:24s} -> {pred_path}", flush=True)

    if args.phase in ("score", "all"):
        from tools.kg_mainline_test_eval.score import score_and_compare_tracks

        summary_path = score_and_compare_tracks(
            specs, split, mode_dir, root=ROOT, device_str=args.device
        )
        print(f"[SCORED & MERGED] summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
