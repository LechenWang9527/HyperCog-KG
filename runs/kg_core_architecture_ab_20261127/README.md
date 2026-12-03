# kg_core_architecture_ab_20261127 (valid-only exploratory)

Exploratory architectural head-to-head study directly on top of `Core_Bal035` across three concentrated single-mechanism families (`92` authorized validation students, `729` pool, zero test-split leakage, zero frozen-file edits):

- **Plan A (`CogBox-KG`)**: Differentiable cognitive intervals (`sym_q2b`, `asym_query_box`, `asym_zpd_box`). *Known un-retrained training caveat*: `box_transe_loss` (`cogbox.py:359-367`) swapped argument order in the `head` branch so half of training steps have zero box-radius gradient (scoring path unaffected).
- **Plan B (`CogFunc-KG`)**: Unquantized continuous warped Chebyshev state operators with dense-grid Sobolev regularization (`cheb_pure`, `cheb_gated`, `cheb_residual_gated`).
- **Plan C (`HyperCog-KG`)**: Strict $Q_i$-internal masked LogSumExp `SoftMin` conjunctive mixture over the 3-branch composite (`linear`, `softmin`, `softmin_learnable`, with `prereq_hop` added outside).

## Artifacts

- `r1_seed42/`, `r2_seed42/`, `r3_seed42/` & summaries (`artifact_hashes.json` intact: 10, 9, 7 files).
- `confirm_3seed/` & `confirm_3seed_summary.json`: Original 3-seed `(42, 43, 44)` outputs across 6 systems + `artifact_hashes.json` (22 files, untouched).
- `posthoc_audit/`: Read-only Tier-1B post-hoc verification (`posthoc_audit_summary.json`, `posthoc_audit_hashes.json` covering 58 files): 100% zero-KGE (`G+sameQ`), `KGE-only` rank endpoints, exact full-branch reconstruction (`max_err = 9.34e-7`), clean-support (`w_content > 0`) dual AOPC (`top_gain` + `bot_lift_gain`, 10k CI), controlled counterfactual, and 20-trial Adebayo audit.

## Honest 3-Seed Exploratory Findings (92 valid, conditional on 26-arm valid selection)

- **Zero-KGE (`G_content + same-Q`)**: `FULL (0.8249/0.8167 | 0.3488/0.3310)`; KGE trades `FULL RPA` (`-0.0274`) for `FULL ACC` (`+0.0153~+0.0176`).
- **`Core_Bal035` replay**: `RAW (0.8415/0.8186 | 0.2018/0.2108)`, `FULL (0.8402/0.8274 | 0.3214/0.3068)`, full-branch AOPC `top=+0.9547, bot=+0.5769` (`bot/top=0.604`), `B1AUC=0.488` (<0.50 random).
- **`HyperCog_SoftMin_SharpL045` (0 extra params, +29.7% wall-clock)**: `FULL (0.8425/0.8334 | 0.3214/0.3061)` (`+0.0023` ACC@10 cross-zero; significant `+0.0060 [+0.0023,+0.0106]` ACC@20 over `Core_Bal035`; vs `aligned` ACC@20 `+0.0012`); `RAW (0.8434/0.8227 | 0.1971/0.2053)` (`RAW ACC@10 +0.0018` crosses zero, `RAW ACC@20 +0.0042` significant, `RAW RPA@20 -0.0055` significant drop); `bot/top=0.790` (`top=+0.6644, bot=+0.5249`), `B1AUC=0.495` (below random 0.50). `HyperCog_SoftMin_L030` has `FULL (0.8410/0.8295 | 0.3215/0.3069)` (all cross zero vs Core) and `RAW RPA@20 -0.0020` significant drop.
- **`CogBox_AsymQuery_D004`**: `RAW RPA@10 +0.0054 [+0.0025,+0.0086]`, full AOPC `top=+1.1267, bot=+0.6731`, ties `FULL ACC (+0.0001/+0.0009)`, `FULL RPA -0.0017/-0.0015` (under 30x `box_lr`, 3.39x wall-clock, and head-branch bug).
- **`CogFunc_ChebPure_M32`**: `-68.3%` state params (`96k`), `FULL (0.8387/0.8258 | 0.3172/0.3036)`; 20-trial Adebayo retains global entity popularity consensus (`RAW ACC10=0.7801`, `R^2` rises `0.716->0.877`). `CogFunc_ResGated_Active` (`5x func_lr`, `399k` params) peaks `RAW RPA@10 = 0.2185 (+0.0168)` at `RAW ACC@20 -0.0088` and lower `FULL`.

Report: `../../documents/07_改进方向研究/CogBox_CogFunc_HyperCog_核心架构对比与实证报告_20261127.md`.
