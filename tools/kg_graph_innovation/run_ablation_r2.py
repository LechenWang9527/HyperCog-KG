"""Round-2 Seed-42 composition ablations for PT-KG architecture (92 valid)."""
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


def build_r2_arms() -> List[InnovationConfig]:
    p2_topo = dict(
        use_subset_edges=True,
        use_scaffold_edges=True,
        use_seq_prog_edges=True,
        aux_struct_batch=24,
        aux_struct_weight=0.35,
        entity_lap_weight=0.05,
        entity_lap_batch=64,
        use_coreq_spectral=True,
        use_sim_content_spectral=True,
        use_cog_peer_spectral=True,
    )
    p2_diff_zpd = dict(
        **p2_topo,
        use_diff_anchors=True,
        zpd_branch_weight=0.10,
        empirical_centroid_init=True,
    )
    p1_mild_lap = dict(
        laplacian_weight=0.015,
        lap_ml_scale=0.5,
        lap_pk_scale=1.5,
        lap_fr_scale=0.5,
        lap_kcfr_scale=1.0,
        lap_lvl_scale=1.0,
        state_balance_mode="stratified_sqrt",
    )
    return [
        InnovationConfig(name="R2_00_CoreBal035_Parity"),
        # Pillar I fixes: balanced state sampling, empirical Abelian kcfr init, mild targeted Laplacian
        InnovationConfig(
            name="R2_01_KCFR_Abelian_StratLap",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            empirical_centroid_init=True,
            **p1_mild_lap,
        ),
        InnovationConfig(
            name="R2_02_SharedConn_StratLap",
            kcfr_mode="shared_connected",
            empirical_centroid_init=True,
            **p1_mild_lap,
        ),
        InnovationConfig(
            name="R2_03_SharedUnconn_StratLap",
            kcfr_mode="shared_unconnected",
            empirical_centroid_init=True,
            **p1_mild_lap,
        ),
        # Pillar II fixes: decoupled covers, symmetric spectral Laplacian, directed topo + ZPD anchors
        InnovationConfig(
            name="R2_04_CoreqSub_Decoupled",
            use_coreq_edges=True,
            use_subset_edges=True,
            aux_struct_batch=32,
            aux_struct_weight=0.40,
        ),
        InnovationConfig(
            name="R2_05_Spectral_DirectedTopo",
            **p2_topo,
        ),
        InnovationConfig(
            name="R2_06_Spectral_Topo_DiffZPD010",
            **p2_diff_zpd,
            laplacian_weight=0.010,
        ),
        # Pillar III: single worst edge ZPD replacement
        InnovationConfig(
            name="R2_07_ZPD_Hybrid1",
            rec_mode="zpd_h1",
        ),
        # Multi-pillar PT-KG compositions
        InnovationConfig(
            name="R2_08_PTKG_DedKCFR_OldRec",
            rec_mode="old",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            **p1_mild_lap,
            **p2_diff_zpd,
        ),
        InnovationConfig(
            name="R2_09_PTKG_DedKCFR_ZPDRew",
            rec_mode="zpd_reweight",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            **p1_mild_lap,
            **p2_diff_zpd,
        ),
        InnovationConfig(
            name="R2_10_PTKG_DedKCFR_ZPDH1",
            rec_mode="zpd_h1",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            **p1_mild_lap,
            **p2_diff_zpd,
        ),
        InnovationConfig(
            name="R2_11_PTKG_DedKCFR_ZPDH2",
            rec_mode="zpd_h2",
            kcfr_mode="dedicated",
            kcfr_init_mode="abelian_diff",
            **p1_mild_lap,
            **p2_diff_zpd,
        ),
        InnovationConfig(
            name="R2_12_PTKG_Unconn_Topo_ZPDRew",
            rec_mode="zpd_reweight",
            kcfr_mode="shared_unconnected",
            **p1_mild_lap,
            **p2_diff_zpd,
        ),
        InnovationConfig(
            name="R2_13_PTKG_SharedConn_ZPDH1",
            rec_mode="zpd_h1",
            kcfr_mode="shared_connected",
            **p1_mild_lap,
            **p2_diff_zpd,
        ),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r2_dir = OUT_DIR / "ablation_r2_seed42"
    r2_dir.mkdir(parents=True, exist_ok=True)

    assets = load_innovation_assets()
    v = Validation()

    with np.load(ROOT / "runs/embedding_upgrade_20261124/aligned/seed42/valid.npz", allow_pickle=False) as az:
        aligned_ref_scores = az["scores"]
    aligned_raw = v.metric(raw_kge_picks(aligned_ref_scores, v.pool))
    aligned_full = v.metric(v.rank(aligned_ref_scores[None, ...]))

    results = {"arms": []}
    parity_full = None
    parity_raw = None

    for cfg in build_r2_arms():
        e_np, r_np, meta = train_innovation_gpu(assets, 42, cfg)
        scores, diag = evaluate_valid_innovation_gpu(assets, e_np, r_np, v.pool, cfg)
        raw_st = v.metric(raw_kge_picks(scores, v.pool))
        sameq_st = v.metric(kge_plus_sameq_picks(scores, v))
        full_st = v.metric(v.rank(scores[None, ...]))
        if cfg.name == "R2_00_CoreBal035_Parity":
            parity_full = full_st
            parity_raw = raw_st

        np.savez_compressed(r2_dir / f"{cfg.name}.npz", scores=scores, raw_stats=raw_st, full_stats=full_st)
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
            f"[{cfg.name:28s}] RAW({rk['ACC@10']:.4f}/{rk['ACC@20']:.4f} | {rk['RPA@10']:.4f}/{rk['RPA@20']:.4f}) "
            f"FULL({fk['ACC@10']:.4f}/{fk['ACC@20']:.4f} | {fk['RPA@10']:.4f}/{fk['RPA@20']:.4f}) "
            f"dCoreFULL=({df['ACC@10']['delta']:+.4f}/{df['RPA@10']['delta']:+.4f}) "
            f"dCoreRAW=({dr['ACC@10']['delta']:+.4f}/{dr['RPA@10']['delta']:+.4f}) "
            f"pkcCos={meta['pkc_adj_cos']:.3f} inQ={diag['ml_in_q_corr_mean']:.3f} ({meta['train_seconds']:.1f}s)",
            flush=True,
        )

    out_path = OUT_DIR / "ablation_r2_seed42_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved R2 summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
