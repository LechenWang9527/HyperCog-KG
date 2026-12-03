"""Round-3 Seed-42 surgical decomposition, clean PT-KG integration, and compute-parity ablations (92 valid)."""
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


def build_r3_arms() -> List[InnovationConfig]:
    mild_lap = dict(
        laplacian_weight=0.015,
        lap_ml_scale=0.5,
        lap_pk_scale=1.5,
        lap_fr_scale=0.5,
        lap_kcfr_scale=1.0,
        lap_lvl_scale=1.0,
    )
    clean_topo = dict(
        use_coreq_edges=True,
        use_subset_edges=True,
        aux_struct_batch=32,
        aux_struct_weight=0.40,
        entity_lap_weight=0.03,
        entity_lap_batch=64,
        use_coreq_spectral=True,
        use_cog_peer_spectral=True,
        use_diff_anchors=True,
        zpd_branch_weight=0.08,
    )
    return [
        # 0-1: Parity & equal-compute struct_batch=96 baseline control
        InnovationConfig(name="R3_00_CoreBal035_Parity"),
        InnovationConfig(name="R3_01_CoreBal035_Batch96", struct_batch=96),
        # 2-4: Isolate Pillar I sub-factors (stratified state vs mild lap vs empirical centroid init)
        InnovationConfig(name="R3_02_StratState_Only", state_balance_mode="stratified_sqrt"),
        InnovationConfig(
            name="R3_03_StratState_MildLap",
            state_balance_mode="stratified_sqrt",
            **mild_lap,
        ),
        InnovationConfig(name="R3_04_EmpCentroid_Only", empirical_centroid_init=True),
        # 5-7: Isolate clean concept/peer topology (no item blurring) & exact equal-compute budget (40+24=64)
        InnovationConfig(
            name="R3_05_CoreqSub_CoreqSpec",
            use_coreq_edges=True,
            use_subset_edges=True,
            aux_struct_batch=32,
            aux_struct_weight=0.40,
            entity_lap_weight=0.03,
            entity_lap_batch=64,
            use_coreq_spectral=True,
        ),
        InnovationConfig(
            name="R3_06_CoreqSub_CoreqPeerSpec",
            use_coreq_edges=True,
            use_subset_edges=True,
            aux_struct_batch=32,
            aux_struct_weight=0.40,
            entity_lap_weight=0.03,
            entity_lap_batch=64,
            use_coreq_spectral=True,
            use_cog_peer_spectral=True,
        ),
        InnovationConfig(
            name="R3_07_CoreqSub_EqualCompute64",
            use_coreq_edges=True,
            use_subset_edges=True,
            struct_batch=40,
            aux_struct_batch=24,
            aux_struct_weight=0.40,
        ),
        # 8-12: Clean PT-KG (shared_unconnected) across rec modes
        InnovationConfig(
            name="R3_08_CleanPTKG_Unconn_Old",
            rec_mode="old",
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        InnovationConfig(
            name="R3_09_CleanPTKG_Unconn_ZPDRew",
            rec_mode="zpd_reweight",
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        InnovationConfig(
            name="R3_10_CleanPTKG_Unconn_ZPDH1",
            rec_mode="zpd_h1",
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        InnovationConfig(
            name="R3_11_CleanPTKG_Unconn_ZPDH2",
            rec_mode="zpd_h2",
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        InnovationConfig(
            name="R3_12_CleanPTKG_EmpUnconn_ZPDH1",
            rec_mode="zpd_h1",
            empirical_centroid_init=True,
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        # 13-15: Dedicated KCFR + Clean Topo + ZPD integration
        InnovationConfig(
            name="R3_13_DedKCFR_CleanTopo_ZPDRew",
            rec_mode="zpd_reweight",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            empirical_centroid_init=True,
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        InnovationConfig(
            name="R3_14_DedKCFR_CleanTopo_ZPDH1",
            rec_mode="zpd_h1",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            empirical_centroid_init=True,
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
        InnovationConfig(
            name="R3_15_DedKCFR_CleanNoEmp_ZPDH1",
            rec_mode="zpd_h1",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            empirical_centroid_init=False,
            state_balance_mode="stratified_sqrt",
            **mild_lap,
            **clean_topo,
        ),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r3_dir = OUT_DIR / "ablation_r3_seed42"
    r3_dir.mkdir(parents=True, exist_ok=True)

    assets = load_innovation_assets()
    v = Validation()

    with np.load(ROOT / "runs/embedding_upgrade_20261124/aligned/seed42/valid.npz", allow_pickle=False) as az:
        aligned_ref_scores = az["scores"]
    aligned_raw = v.metric(raw_kge_picks(aligned_ref_scores, v.pool))
    aligned_full = v.metric(v.rank(aligned_ref_scores[None, ...]))

    results = {"arms": []}
    parity_full = None
    parity_raw = None

    for cfg in build_r3_arms():
        e_np, r_np, meta = train_innovation_gpu(assets, 42, cfg)
        scores, diag = evaluate_valid_innovation_gpu(assets, e_np, r_np, v.pool, cfg)
        raw_st = v.metric(raw_kge_picks(scores, v.pool))
        sameq_st = v.metric(kge_plus_sameq_picks(scores, v))
        full_st = v.metric(v.rank(scores[None, ...]))
        if cfg.name == "R3_00_CoreBal035_Parity":
            parity_full = full_st
            parity_raw = raw_st

        np.savez_compressed(r3_dir / f"{cfg.name}.npz", scores=scores, raw_stats=raw_st, full_stats=full_st)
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
            f"[{cfg.name:30s}] RAW({rk['ACC@10']:.4f}/{rk['ACC@20']:.4f} | {rk['RPA@10']:.4f}/{rk['RPA@20']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['ACC@20']:.4f} | {fk['RPA@10']:.4f}/{fk['RPA@20']:.4f}) "
            f"dFULL=({df['ACC@10']['delta']:+.4f}/{df['ACC@20']['delta']:+.4f}|{df['RPA@10']['delta']:+.4f}/{df['RPA@20']['delta']:+.4f}) "
            f"dRAW=({dr['ACC@10']['delta']:+.4f}/{dr['ACC@20']['delta']:+.4f}|{dr['RPA@10']['delta']:+.4f}/{dr['RPA@20']['delta']:+.4f}) "
            f"pkcCos={meta['pkc_adj_cos']:.3f} inQ={diag['ml_in_q_corr_mean']:.3f} ({meta['train_seconds']:.1f}s)",
            flush=True,
        )

    out_path = OUT_DIR / "ablation_r3_seed42_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved R3 summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
