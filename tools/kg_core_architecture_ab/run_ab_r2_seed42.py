"""Seed-42 Round-2 comparison of the refined CogBox / CogFunc arms.

Round 2 replaces the Round-1 box radius defaults with the L1-scale ``delta_init``
and adds the asym_query_box family (asymmetric query boxes, point candidate
items).  On the functional side it exposes per-family Sobolev weights and a
residual-norm penalty, so the 303-bin anchor and the continuous residual can be
balanced explicitly.

Every arm keeps the frozen Core_Bal035 budget (384 steps, lr 1e-4, alignment
weight 0.10 with 8 typed negatives, structural batch 64) and is scored on the 92
authorized validation students only.  This is the only module in the package
that touches the evaluation chain.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.embedding_upgrade.evaluate import Validation
from tools.kg_core_architecture_ab.cogbox import (
    CogBoxConfig,
    evaluate_cogbox_valid_gpu,
    train_cogbox_gpu,
)
from tools.kg_core_architecture_ab.cogfunc import (
    CogFuncConfig,
    evaluate_cogfunc_valid_gpu,
    train_cogfunc_gpu,
)
from tools.kg_core_architecture_ab.common import load_ab_assets
from tools.kg_core_upgrade.run_pilot import (
    kge_plus_sameq_picks,
    raw_kge_picks,
    summarize_metrics,
)

OUT_DIR = ROOT / "runs/kg_core_architecture_ab_20261127"
SEED = 42
BASELINE = "R2_00_CoreBal035_Baseline"


def build_arms() -> List[tuple]:
    """(name, family, config) in run order; the baseline comes first."""
    balance = dict(w_ml=1.0, w_pk=0.35, w_fr=0.35, prereq_hop_weight=0.20, steps=384, device="cuda")
    arms = [
        (BASELINE, "box", CogBoxConfig(name=BASELINE, box_mode="none", **balance)),
        (
            "R2_01_CogBox_SymQ2B_L1Scale",
            "box",
            CogBoxConfig(
                name="R2_01_CogBox_SymQ2B_L1Scale",
                box_mode="sym_q2b",
                delta_init=0.012,
                alpha_in=0.25,
                box_lr=0.015,
                vol_reg_weight=0.0005,
                **balance,
            ),
        ),
        (
            "R2_02_CogBox_AsymQuery_NoContain",
            "box",
            CogBoxConfig(
                name="R2_02_CogBox_AsymQuery_NoContain",
                box_mode="asym_query_box",
                delta_init=0.012,
                alpha_in=0.25,
                box_lr=0.015,
                vol_reg_weight=0.0005,
                prereq_contain_weight=0.0,
                **balance,
            ),
        ),
        (
            "R2_03_CogBox_AsymQuery_Contain",
            "box",
            CogBoxConfig(
                name="R2_03_CogBox_AsymQuery_Contain",
                box_mode="asym_query_box",
                delta_init=0.012,
                alpha_in=0.25,
                box_lr=0.015,
                vol_reg_weight=0.0005,
                prereq_contain_weight=0.04,
                **balance,
            ),
        ),
        (
            "R2_04_CogBox_AsymQuery_MildInside",
            "box",
            CogBoxConfig(
                name="R2_04_CogBox_AsymQuery_MildInside",
                box_mode="asym_query_box",
                delta_init=0.015,
                alpha_in=0.50,
                box_lr=0.015,
                vol_reg_weight=0.0005,
                prereq_contain_weight=0.0,
                **balance,
            ),
        ),
        (
            "R2_05_CogFunc_ChebPure_M32_Sob",
            "func",
            CogFuncConfig(
                name="R2_05_CogFunc_ChebPure_M32_Sob",
                func_mode="cheb_pure",
                cheb_order=32,
                sobolev_weights=(0.02, 0.80, 0.10),
                func_lr=1e-4,
                **balance,
            ),
        ),
        (
            "R2_06_CogFunc_ChebGated_M32_Active",
            "func",
            CogFuncConfig(
                name="R2_06_CogFunc_ChebGated_M32_Active",
                func_mode="cheb_gated",
                cheb_order=32,
                sobolev_weights=(0.02, 0.80, 0.10),
                func_lr=5e-4,
                gate_scale=0.30,
                gate_reg=0.0005,
                **balance,
            ),
        ),
        (
            "R2_07_CogFunc_ResGated_MatchedLR",
            "func",
            CogFuncConfig(
                name="R2_07_CogFunc_ResGated_MatchedLR",
                func_mode="cheb_residual_gated",
                cheb_order=16,
                func_lr=1e-4,
                gate_scale=0.30,
                gate_reg=0.0005,
                res_reg=0.005,
                **balance,
            ),
        ),
        (
            "R2_08_CogFunc_ResGated_GateActive",
            "func",
            CogFuncConfig(
                name="R2_08_CogFunc_ResGated_GateActive",
                func_mode="cheb_residual_gated",
                cheb_order=16,
                func_lr=5e-4,
                gate_scale=0.35,
                gate_reg=0.0005,
                res_reg=0.02,
                **balance,
            ),
        ),
    ]
    return arms


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _delta(compare: Dict[str, Dict[str, object]], metric: str) -> float:
    return float(compare[metric]["delta"])


def _print_dry_run() -> None:
    print("=== r2 dry run: 9 arms ===", flush=True)
    for name, family, cfg in build_arms():
        print(f"{name:40s} family={family:5s} mode={getattr(cfg, 'box_mode', None) or cfg.func_mode}", flush=True)


def main() -> None:
    if "--dry-run" in sys.argv:
        _print_dry_run()
        return

    assets = load_ab_assets()
    validation = Validation()
    run_dir = OUT_DIR / "r2_seed42"
    run_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, object] = {
        "seed": SEED,
        "round": 2,
        "budget": {
            "steps": 384,
            "lr": 1e-4,
            "align_weight": 0.10,
            "align_num_negs": 8,
            "struct_batch": 64,
            "w_ml": 1.0,
            "w_pk": 0.35,
            "w_fr": 0.35,
        },
        "baseline": BASELINE,
        "arms": [],
    }
    baseline_raw = None
    baseline_full = None

    table: List[str] = []
    for name, family, cfg in build_arms():
        started = time.monotonic()
        if family == "box":
            ckpt, meta = train_cogbox_gpu(assets, SEED, cfg)
            scores, diag = evaluate_cogbox_valid_gpu(assets, ckpt, validation.pool, cfg)
        else:
            ckpt, meta = train_cogfunc_gpu(assets, SEED, cfg)
            scores, diag = evaluate_cogfunc_valid_gpu(assets, ckpt, validation.pool, cfg)

        raw_stats = validation.metric(raw_kge_picks(scores, validation.pool))
        full_stats = validation.metric(validation.rank(scores[None, ...]))
        sameq_stats = validation.metric(kge_plus_sameq_picks(scores, validation))

        if name == BASELINE:
            baseline_raw, baseline_full = raw_stats, full_stats
        delta_full = validation.compare(full_stats, baseline_full)
        delta_raw = validation.compare(raw_stats, baseline_raw)

        arm_dir = run_dir / name
        arm_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            arm_dir / "seed42.npz",
            scores=scores,
            raw_stats=raw_stats,
            full_stats=full_stats,
            sameq_stats=sameq_stats,
            **{key: value for key, value in ckpt.items()},
        )

        if "n_state_params" in meta:
            n_params = int(meta["n_state_params"])
        else:
            n_params = int(sum(value.size for key, value in ckpt.items() if key.startswith("rho_")))
        entry = {
            "name": name,
            "family": family,
            "config": cfg.__dict__,
            "meta": meta,
            "raw": summarize_metrics(raw_stats),
            "full": summarize_metrics(full_stats),
            "sameq": summarize_metrics(sameq_stats),
            "delta_full_vs_baseline": delta_full,
            "delta_raw_vs_baseline": delta_raw,
            "in_q": float(diag["ml_in_q_corr_mean"]),
            "out_q": float(diag["ml_out_q_corr_mean"]),
            "in_q_var_share": float(diag["ml_in_q_var_share"]),
            "n_params": int(n_params),
            "delta_mean": float(meta.get("delta_mean", 0.0)),
            "wall_seconds": round(time.monotonic() - started, 2),
        }
        summary["arms"].append(entry)

        rk, fk = entry["raw"], entry["full"]
        table.append(
            f"{name:40s} RAW({rk['ACC@10']:.4f}/{rk['ACC@20']:.4f} | {rk['RPA@10']:.4f}/{rk['RPA@20']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['ACC@20']:.4f} | {fk['RPA@10']:.4f}/{fk['RPA@20']:.4f}) "
            f"dCoreFULL=({_delta(delta_full, 'ACC@10'):+.4f},{_delta(delta_full, 'RPA@10'):+.4f}) "
            f"dCoreRAW=({_delta(delta_raw, 'ACC@10'):+.4f},{_delta(delta_raw, 'RPA@10'):+.4f}) "
            f"IN_Q={entry['in_q']:+.3f} n_params={entry['n_params']} d_mean={entry['delta_mean']:.5f}"
        )
        print(f"[{name}] done in {entry['wall_seconds']}s", flush=True)

    summary_path = OUT_DIR / "r2_seed42_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    hashes = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
            hashes[str(path.relative_to(OUT_DIR)).replace("\\", "/")] = sha256_file(path)
    (run_dir / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    print("\n=== seed42 Round-2 nine-arm comparison (92 valid, 384 steps) ===", flush=True)
    for line in table:
        print(line, flush=True)
    print(f"\nSaved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
