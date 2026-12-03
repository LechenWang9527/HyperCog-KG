"""Round-1 Seed-42 1-by-1 Knowledge Graph construction innovation ablations (92 valid)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.embedding_upgrade.evaluate import Validation
from tools.kg_core_upgrade.run_pilot import kge_plus_sameq_picks, raw_kge_picks, summarize_metrics
from tools.kg_graph_innovation.kg_builder import load_innovation_assets
from tools.kg_graph_innovation.model import (
    InnovationConfig,
    evaluate_valid_innovation_gpu,
    train_innovation_gpu,
)

OUT_DIR = ROOT / "runs/kg_graph_innovation_20261127"


def build_r1_arms() -> List[InnovationConfig]:
    return [
        InnovationConfig(name="R1_00_CoreBal035_Parity"),
        InnovationConfig(name="R1_01_Dedicated_KCFR", kcfr_mode="dedicated"),
        InnovationConfig(name="R1_02_Ordinal_Laplacian", laplacian_weight=0.05),
        InnovationConfig(name="R1_03_KCFR_Plus_Lap", kcfr_mode="dedicated", laplacian_weight=0.05),
        InnovationConfig(name="R1_04_Denoised_Covers", use_denoised_covers=True),
        InnovationConfig(
            name="R1_05_Concept_Coreq_Sub",
            use_coreq_edges=True, use_subset_edges=True, stratified_struct=True,
        ),
        InnovationConfig(
            name="R1_06_Item_Sim_Scaffold",
            use_sim_content_edges=True, use_scaffold_edges=True, stratified_struct=True,
        ),
        InnovationConfig(
            name="R1_07_Diff_Anchors_Struct",
            use_diff_anchors=True, stratified_struct=True, zpd_branch_weight=0.0,
        ),
        InnovationConfig(
            name="R1_08_Diff_Anchors_ZPD015",
            use_diff_anchors=True, stratified_struct=True, zpd_branch_weight=0.15,
        ),
        InnovationConfig(
            name="R1_09_Cog_Peers_EdGCL",
            use_cog_peers=True, stratified_struct=True,
        ),
        InnovationConfig(name="R1_10_ZPD_SoftReweight", rec_mode="zpd_reweight"),
        InnovationConfig(name="R1_11_ZPD_Hybrid2", rec_mode="zpd_h2"),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1_dir = OUT_DIR / "ablation_r1_seed42"
    r1_dir.mkdir(parents=True, exist_ok=True)

    assets = load_innovation_assets()
    v = Validation()
    print("Asset graph counts:", assets.stats, flush=True)

    with np.load(ROOT / "runs/embedding_upgrade_20261124/aligned/seed42/valid.npz", allow_pickle=False) as az:
        aligned_ref_scores = az["scores"]
    aligned_raw = v.metric(raw_kge_picks(aligned_ref_scores, v.pool))
    aligned_full = v.metric(v.rank(aligned_ref_scores[None, ...]))

    results = {"asset_stats": assets.stats, "arms": []}
    parity_full = None
    parity_raw = None

    for cfg in build_r1_arms():
        e_np, r_np, meta = train_innovation_gpu(assets, 42, cfg)
        scores, diag = evaluate_valid_innovation_gpu(assets, e_np, r_np, v.pool, cfg)
        raw_st = v.metric(raw_kge_picks(scores, v.pool))
        sameq_st = v.metric(kge_plus_sameq_picks(scores, v))
        full_st = v.metric(v.rank(scores[None, ...]))
        if cfg.name == "R1_00_CoreBal035_Parity":
            parity_full = full_st
            parity_raw = raw_st

        np.savez_compressed(r1_dir / f"{cfg.name}.npz", scores=scores, raw_stats=raw_st, full_stats=full_st)
        rk, fk = summarize_metrics(raw_st), summarize_metrics(full_st)
        entry = {
            "name": cfg.name,
            "train": meta,
            "raw_kge": rk,
            "kge_sameq": summarize_metrics(sameq_st),
            "full_pipeline": fk,
            "delta_raw_vs_aligned": v.compare(raw_st, aligned_raw),
            "delta_full_vs_aligned": v.compare(full_st, aligned_full),
            "delta_full_vs_corebal035": v.compare(full_st, parity_full),
            "delta_raw_vs_corebal035": v.compare(raw_st, parity_raw),
            "attribution": diag,
        }
        results["arms"].append(entry)
        df = entry["delta_full_vs_corebal035"]
        dr = entry["delta_raw_vs_corebal035"]
        print(
            f"[{cfg.name:27s}] RAW({rk['ACC@10']:.4f}/{rk['ACC@20']:.4f} | {rk['RPA@10']:.4f}/{rk['RPA@20']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['ACC@20']:.4f} | {fk['RPA@10']:.4f}/{fk['RPA@20']:.4f}) "
            f"dCoreFULL=({df['ACC@10']['delta']:+.4f}/{df['RPA@10']['delta']:+.4f}) "
            f"dCoreRAW=({dr['ACC@10']['delta']:+.4f}/{dr['RPA@10']['delta']:+.4f}) "
            f"pkcCos={meta['pkc_adj_cos']:.3f} ({meta['train_seconds']:.1f}s)",
            flush=True,
        )

    out_path = OUT_DIR / "ablation_r1_seed42_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved R1 summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
