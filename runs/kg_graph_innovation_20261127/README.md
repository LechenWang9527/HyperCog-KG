# kg_graph_innovation_20261127 (valid-only exploratory)

PT-KG (Pedagogical-Topological Knowledge Graph) multi-round `seed42` exploratory ablations, 367-train structural census, and 3-seed (`42, 43, 44`) repeated runs on the 92 authorized validation students (`729` item pool). Zero test-split leakage, zero frozen-file edits, and zero metric arbitrage.

## Key Artifacts

- `census_367.json`: Verified 367-train structural audit (`483,706` base triples, `exfr` 82.87% state monopoly, `pkc` Gini `0.9114` with `0.98..1.00` dead tail, `64/112` isolated orphan KCs in prereq DAG, `8.09%` unseen `rec` edges).
- `ablation_r1_seed42_summary.json` .. `ablation_r4b_seed42_summary.json`: Multi-round `seed42` exploratory ablations (54 candidate arms total).
- `confirm_3seed_summary.json` & `confirm_3seed/`: Original 3-seed `(42, 43, 44)` outputs across 7 systems (`Core_Bal035`, `PTKG_Pillar1_StratLap`, `PTKG_Pillar2_ConceptSpec`, `PTKG_Unified`, `PTKG_Unified_Eq64`, `PTKG_Unified_ZPDH1`, `PTKG_DedKCFR_Abelian`), plus `artifact_hashes.json` (82 files, untouched).
- Read-only Tier-1B post-hoc verification (`G+sameQ`, `KGE-only`, `vs aligned ACC@20`, full-branch dual AOPC on `w_content > 0`, 20-trial Adebayo & `+1.4344` root cause): stored in `../kg_core_architecture_ab_20261127/posthoc_audit/posthoc_audit_summary.json`.

## Honest 3-Seed Exploratory Findings (92 valid, conditional on 54-arm valid selection)

- **Zero-KGE (`G_content + same-Q`)**: `FULL (0.8249/0.8167 | 0.3488/0.3310)`; all KGE models lose `0.027~0.032` `FULL RPA@10` vs zero-KGE while gaining `0.015~0.020` `FULL ACC@10`.
- **`Core_Bal035` baseline replay**: `RAW (0.8415/0.8186 | 0.2018/0.2108)`, `FULL (0.8402/0.8274 | 0.3214/0.3068)`, full AOPC `top=+0.9554, bot=+0.5763`.
- **`PTKG_Unified` (`160` edge terms/step = 2.5x)**: `RAW (0.8394/0.8213 | 0.2110/0.2204)` (`+0.0092/+0.0096` Raw RPA over `Core_Bal035`), `FULL (0.8430/0.8305 | 0.3191/0.3055)` (`+0.0028 [-0.0000,+0.0059]` ACC@10 and `+0.0031 [+0.0004,+0.0064]` ACC@20 over `Core_Bal035`; vs `aligned` ACC@20 `-0.0017`). Note `PTKG_Unified_Eq64` retains `entity_lap_batch=64` (`128` edge terms/step = 2.0x), not strict 64-edge parity, and `FULL ACC@10` drops to `+0.0013 [-0.0022,+0.0049]`.
- **`PTKG_DedKCFR_Abelian` (`160` edge terms/step)**: Highest `FULL (0.8444/0.8342 | 0.3184/0.3052)` (`+0.0041/+0.0067` over `Core_Bal035`, `vs aligned` ACC@20 `+0.0020`), `pkcCos=0.901`, `IN_Q=+0.908`; **however `RAW RPA@10/20` drops significantly (`-0.0199 / -0.0159`)**, full AOPC drops to `+0.7630`, and the legacy single-trial Adebayo `+1.4344` was a random-tail artifact (20-trial legacy mean `-0.3793`, full-branch mean `+0.9877 ± 0.4985`).
- All systems score `B1_AUC = 0.459~0.490` (<0.50 random on 367 train suffix) and lower `FULL RPA` (`-0.0015~-0.0030` @10) vs `Core_Bal035`. Unbiased confirmation requires the held-out 115-student test set.

Formal analysis report: `../../documents/07_改进方向研究/PTKG_知识图谱结构与构图创新研究报告_20261127.md`.
