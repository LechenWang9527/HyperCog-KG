"""Seed-42 ten-arm comparison of CogBox-KG and CogFunc-KG against Core_Bal035.

Every arm shares the frozen Core_Bal035 budget (384 steps, lr 1e-4, alignment
weight 0.10 with 8 typed negatives, structural batch 64) and is scored on the 92
authorized validation students only.  This is the only module in the package that
touches the evaluation chain.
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
BASELINE = "AB_00_CoreBal035_Baseline"


def build_arms() -> List[tuple]:
    """(name, family, config) in run order; the baseline comes first."""
    balance = dict(w_ml=1.0, w_pk=0.35, w_fr=0.35, prereq_hop_weight=0.20, steps=384, device="cuda")
    arms = [
        (BASELINE, "box", CogBoxConfig(name=BASELINE, box_mode="none", **balance)),
        ("AB_01_CogBox_SymQ2B", "box", CogBoxConfig(name="AB_01_CogBox_SymQ2B", box_mode="sym_q2b", **balance)),
        (
            "AB_02_CogBox_AsymZPD",
            "box",
            CogBoxConfig(
                name="AB_02_CogBox_AsymZPD",
                box_mode="asym_zpd_box",
                prereq_contain_weight=0.04,
                **balance,
            ),
        ),
        (
            "AB_03_CogBox_AsymZPD_NoHop",
            "box",
            CogBoxConfig(
                name="AB_03_CogBox_AsymZPD_NoHop",
                box_mode="asym_zpd_box",
                prereq_contain_weight=0.04,
                **{**balance, "prereq_hop_weight": 0.0},
            ),
        ),
        (
            "AB_04_CogBox_AsymZPD_NoContain",
            "box",
            CogBoxConfig(
                name="AB_04_CogBox_AsymZPD_NoContain",
                box_mode="asym_zpd_box",
                prereq_contain_weight=0.0,
                **balance,
            ),
        ),
        (
            "AB_05_CogFunc_ChebPure_M16",
            "func",
            CogFuncConfig(name="AB_05_CogFunc_ChebPure_M16", func_mode="cheb_pure", cheb_order=16, **balance),
        ),
        (
            "AB_06_CogFunc_ChebPure_M24",
            "func",
            CogFuncConfig(name="AB_06_CogFunc_ChebPure_M24", func_mode="cheb_pure", cheb_order=24, **balance),
        ),
        (
            "AB_07_CogFunc_ChebGated_M16",
            "func",
            CogFuncConfig(name="AB_07_CogFunc_ChebGated_M16", func_mode="cheb_gated", cheb_order=16, **balance),
        ),
        (
            "AB_08_CogFunc_ChebGated_M24",
            "func",
            CogFuncConfig(name="AB_08_CogFunc_ChebGated_M24", func_mode="cheb_gated", cheb_order=24, **balance),
        ),
        (
            "AB_09_CogFunc_ResGated",
            "func",
            CogFuncConfig(name="AB_09_CogFunc_ResGated", func_mode="cheb_residual_gated", cheb_order=16, **balance),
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


def main() -> None:
    assets = load_ab_assets()
    validation = Validation()
    run_dir = OUT_DIR / "r1_seed42"
    run_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, object] = {
        "seed": SEED,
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
            f"{name:32s} RAW({rk['ACC@10']:.4f}/{rk['ACC@20']:.4f} | {rk['RPA@10']:.4f}/{rk['RPA@20']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['ACC@20']:.4f} | {fk['RPA@10']:.4f}/{fk['RPA@20']:.4f}) "
            f"dCoreFULL=({_delta(delta_full, 'ACC@10'):+.4f},{_delta(delta_full, 'RPA@10'):+.4f}) "
            f"dCoreRAW=({_delta(delta_raw, 'ACC@10'):+.4f},{_delta(delta_raw, 'RPA@10'):+.4f}) "
            f"IN_Q={entry['in_q']:+.3f} n_params={entry['n_params']} d_mean={entry['delta_mean']:.5f}"
        )
        print(f"[{name}] done in {entry['wall_seconds']}s", flush=True)

    summary_path = OUT_DIR / "r1_seed42_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    hashes = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
            hashes[str(path.relative_to(OUT_DIR)).replace("\\", "/")] = sha256_file(path)
    (run_dir / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    print("\n=== seed42 ten-arm comparison (92 valid, 384 steps) ===", flush=True)
    for line in table:
        print(line, flush=True)
    print(f"\nSaved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
