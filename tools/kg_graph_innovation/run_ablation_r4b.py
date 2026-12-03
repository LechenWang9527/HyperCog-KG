"""Quick 4-arm Seed-42 check of DenoisedCovers synergy with ZPD005, ZPD_H1, and DedKCFR (92 valid)."""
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sub_dir = OUT_DIR / "ablation_r4b_seed42"
    sub_dir.mkdir(parents=True, exist_ok=True)
    assets = load_innovation_assets()
    v = Validation()

    with np.load(OUT_DIR / "ablation_r4_seed42/R4_00_CoreBal035_Parity.npz", allow_pickle=False) as pz:
        parity_full = pz["full_stats"]
        parity_raw = pz["raw_stats"]

    mild_lap = dict(
        laplacian_weight=0.015, lap_ml_scale=0.5, lap_pk_scale=1.5,
        lap_fr_scale=0.5, lap_kcfr_scale=1.0, lap_lvl_scale=1.0,
    )
    clean_topo = dict(
        use_denoised_covers=True, use_coreq_edges=True, use_subset_edges=True,
        aux_struct_batch=32, aux_struct_weight=0.40,
        entity_lap_weight=0.03, entity_lap_batch=64,
        use_coreq_spectral=True, use_cog_peer_spectral=True,
        use_diff_anchors=True, zpd_branch_weight=0.08,
    )

    arms: List[InnovationConfig] = [
        InnovationConfig(
            name="R4b_01_PTKG_Unconn_DenCov_ZPD005",
            rec_mode="old",
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **{**clean_topo, "zpd_branch_weight": 0.05},
        ),
        InnovationConfig(
            name="R4b_02_PTKG_Unconn_DenCov_ZPDRew",
            rec_mode="zpd_reweight",
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        InnovationConfig(
            name="R4b_03_PTKG_Unconn_DenCov_ZPDH1",
            rec_mode="zpd_h1",
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        InnovationConfig(
            name="R4b_04_DedKCFR_DenCov_ZPDRew",
            rec_mode="zpd_reweight",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            empirical_centroid_init=True,
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
    ]

    results = {"arms": []}
    for cfg in arms:
        e_np, r_np, meta = train_innovation_gpu(assets, 42, cfg)
        scores, diag = evaluate_valid_innovation_gpu(assets, e_np, r_np, v.pool, cfg)
        raw_st = v.metric(raw_kge_picks(scores, v.pool))
        sameq_st = v.metric(kge_plus_sameq_picks(scores, v))
        full_st = v.metric(v.rank(scores[None, ...]))
        np.savez_compressed(sub_dir / f"{cfg.name}.npz", scores=scores, raw_stats=raw_st, full_stats=full_st)
        rk, fk = summarize_metrics(raw_st), summarize_metrics(full_st)
        df = v.compare(full_st, parity_full)
        dr = v.compare(raw_st, parity_raw)
        entry = {
            "name": cfg.name,
            "train": meta,
            "raw_kge": rk,
            "kge_sameq": summarize_metrics(sameq_st),
            "full_pipeline": fk,
            "delta_full_vs_corebal035": df,
            "delta_raw_vs_corebal035": dr,
            "attribution": diag,
        }
        results["arms"].append(entry)
        print(
            f"[{cfg.name:31s}] RAW({rk['ACC@10']:.4f}/{rk['ACC@20']:.4f} | {rk['RPA@10']:.4f}/{rk['RPA@20']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['ACC@20']:.4f} | {fk['RPA@10']:.4f}/{fk['RPA@20']:.4f}) "
            f"dFULL=({df['ACC@10']['delta']:+.4f}/{df['ACC@20']['delta']:+.4f}|{df['RPA@10']['delta']:+.4f}/{df['RPA@20']['delta']:+.4f}) "
            f"dRAW=({dr['ACC@10']['delta']:+.4f}/{dr['ACC@20']['delta']:+.4f}|{dr['RPA@10']['delta']:+.4f}/{dr['RPA@20']['delta']:+.4f}) "
            f"pkcCos={meta['pkc_adj_cos']:.3f} inQ={diag['ml_in_q_corr_mean']:.3f} ({meta['train_seconds']:.1f}s)",
            flush=True,
        )

    out_path = OUT_DIR / "ablation_r4b_seed42_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved R4b summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
