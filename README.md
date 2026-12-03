# HyperCog-KG

**Cognitive-State Knowledge Graph Exercise Recommendation (`Core_Bal035` -> `PT-KG` & `HyperCog-KG`)**

Minimal, self-contained, **valid-only** mainline codebase and experimental artifacts for Knowledge-Graph-based Cognitive-State Exercise Recommendation on PSLC **Algebra2005**.

> **Scope & Leakage Boundary Notice**
> This repository packages **only the authorized `367` training / `92` validation mainline pipeline**, unit-test firewalls, and verified precomputed summary reports (~59 MB total, no Git LFS required).
> All sealed `115`-student blind-test artifacts (`test/`, `HeldOut`, `test_triples.txt`, `valid_triples.txt`), non-mainline legacy pilots, and regenerable large `.npz` model checkpoints are **strictly excluded**.

---

## 1. Research Overview & Problem Formulation

In Intelligent Tutoring Systems, recommending exercises requires jointly matching:
1. **Mastery Readiness (`ACC`)**: whether the student is likely to succeed on the target exercise; and
2. **Remedial / Weak-KC Practice Need (`RPA`)**: whether the exercise practices genuinely unmastered, fragile, or forgetting-prone knowledge components (KCs) without exceeding the student's Zone of Proximal Development (ZPD).

### Dataset & Partition Contract (`Algebra2005`)
- **Students**: `574` total students partitioned once in `runs/pkc_step_set_20261029/student_split.json`:
  - `train`: `367` students (`80%` interaction prefix = `309,998` steps used for KG construction, prerequisite DAG mining, structural census, and TransE training).
  - `valid`: `92` students (all exploratory ablations, 3-seed confirmation runs, and post-hoc audits are evaluated strictly here).
  - `test`: `115` students (sealed blind split; **zero test interactions, test triples, or test scores are shipped or touched in this repo**).
- **Items & Knowledge Components**: `1,084` Algebra2005 items (`729` candidate pool for valid ranking) mapped to `112` KCs via static `data/processed/kg4ex_algebra/Q.csv` and local KC content weights `runs/content_local_probe_20261104/content.npz`.
- **Cognitive State Discretization**: Continuous cognitive signals per student-KC (`mlkc`: mastery level, `pkc`: next-step KC practice probability, `frkc`: effective KC forgetting risk) are quantized into discrete bins `0..100` (`0` = bin `0`, `100` = bin `100`).

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["367-Train 80% Prefix + Q.csv + content.npz"] --> B["Stage 1: Core_Bal035<br/>Q-Grounded L1 + per_kc_frkc + Prereq DAG + (1.0, 0.35, 0.35)"]
    B --> C["Stage 2A: PT-KG (Graph Innovation)<br/>Pillar I: Stratified State + Ordinal Lap + DedKCFR Abelian<br/>Pillar II: Denoised covers + Spectral Topo + ZPD Anchors<br/>Pillar III: ZPD + Prereq-Ready rec Optimization"]
    B --> D["Stage 2B: Core Architecture A/B<br/>Plan A: CogBox-KG (Asym ZPD Box)<br/>Plan B: CogFunc-KG (Chebyshev Functional Field)<br/>Plan C: HyperCog-KG (Q-Grounded SoftMin Bottleneck)"]
    C --> E["KGE Scoring Matrix (92 x 729)"]
    D --> E
    E --> F["Frozen Validation.rank()<br/>Seed-Rank Fusion + G_content + sameq_priority"]
    F --> G["Dual Metrics (ACC@10/20, RPA@10/20)<br/>+ Clean-Support AOPC + 20-Trial Adebayo"]
```

### Stage 1: `Core_Bal035` Triple Refactor ([`tools/kg_core_upgrade/`](tools/kg_core_upgrade/))
Diagnostic decomposition of the legacy baseline (`aligned`: `global112` + `legacy_cancel`) revealed four structural failure modes:
1. **Off-question KC crosstalk (`OUT_Q_corr = +0.8445`)**: averaging across all `112` KCs allowed ~103 unrelated KCs outside $Q_i$ to dominate item scores (`IN_Q_corr = +0.0111`).
2. **Algebraic forgetting self-cancellation**: `(ex + r_fr + r_rec) - ex` canceled out item entity `e_ex`, erasing item-student specificity.
3. **Missing structural/prerequisite topology**: lacked explicit `(ex, covers, kc)` supervision and directed prerequisite edges.
4. **3-branch dispersion collapse**: `pkc` (`std = 1.401`) and `frkc` (`std = 1.420`) had `2.6x` larger L1 dispersion than `mlkc` (`std = 0.548`), suppressing `ml` variance share to `4.5%` under `1:1:1` weighting.

**Core_Bal035 fixes all four cleanly:**
- **Q-Grounded L1 scoring & contrastive training**: scores are computed strictly inside $Q_i$ weighted by `w_content` (`OUT_Q_corr = 0.0`, `max_out_q_leak <= 1.5e-15`).
- **Non-canceling `per_kc_frkc`**: maps forgetting into KC-grounded TransE translations `||e_k + r_frkc(u,k) + r_rec - e_ex||_1`.
- **Train-only prerequisite DAG + 2-hop branch (`prereq_hop = 0.20`)**: mines `48` KCs and `102` strict directed acyclic `(kc_a, prereq, kc_b)` edges purely from the `367` training prefixes (0 cycles, verified by Kahn's topological sort), plus `10,642` weighted `(ex, covers, kc)` triples.
- **Natural-dispersion branch balance**: `(w_ml, w_pk, w_fr) = (1.0, 0.35, 0.35)`, `384` steps, `lr = 1e-4`, `struct_batch = 64`, `align_weight = 0.10` with `8` typed negatives.

### Stage 2A: `PT-KG` Knowledge Graph & Structural Innovation ([`tools/kg_graph_innovation/`](tools/kg_graph_innovation/))
Built on a read-only 367-train structural census (`census_367.py`):
- **Findings in `Core_Bal035`**: `82.87%` of `480,036` state triples were `exfr` (`10:1` drowning `mlkc/pkc`); `pkc` `gini = 0.9114` leaving high bins near random init (`pkc_adj_cos = 0.776`); shared `r_exfr` had a semantic offset vs `r_mlkc` (`cos = 0.3532 -> 0.6611` after `r_exfr - r_cov_emp`); `64/112` KCs had degree `0` in the prereq DAG; and `Q.csv` contained `692` zero-weight edges in `content.npz` (`512` inside the 729 valid pool across `257` items).
- **Three PT-KG Pillars (`kg_builder.py`, `model.py`)**:
  - **Pillar I**: `stratified_sqrt` state sampling (preserving `state_batch=48`) + 1D/2D ordinal Graph Laplacian (`laplacian_weight=0.015`, raising `pkc_adj_cos` from `0.776` to `0.892–0.901`) + optional dedicated `kcfr` relation block with Abelian initialization `r_kcfr^(0) = r_exfr - r_covers^(0)` (`PTKG_DedKCFR_Abelian`).
  - **Pillar II**: Denoised `covers` (`10,642 -> 9,950`), directed `subset_of`/`has_diff`/`at_ability` in `aux_struct_batch=32`, and undirected `coreq`/`cog_peer` via spectral Laplacian smoothing `entity_lap_batch=64` (reducing isolated KCs from `64` to `2`, LCC `45 -> 99`), plus ZPD Gaussian difficulty proximity branch.
  - **Pillar III**: ZPD + prerequisite-readiness weighted `rec` sampling (`zpd_reweight`) and worst-edge replacement (`zpd_h1`).
  - *Compute parity note*: `PTKG_Unified` runs `64 + 32 + 64 = 160` structural items/step (`2.5x` `Core_Bal035`'s `64`); `PTKG_Unified_Eq64` equalizes `struct + aux = 64` while keeping `entity_lap_batch=64` (`128` items/step = `2.0x`), not strict `64`-edge parity.

### Stage 2B: Core Architecture Single-Mechanism A/B ([`tools/kg_core_architecture_ab/`](tools/kg_core_architecture_ab/))
Tests three single-mechanism geometric/functional/aggregation changes directly on top of `Core_Bal035`:
- **Plan A (`CogBox-KG`, [`cogbox.py`](tools/kg_core_architecture_ab/cogbox.py))**: Asymmetric ZPD interval box scoring `[c_q - delta_l, c_q + delta_r]` with inside-box slope decay.
  - *Documented implementation caveat*: During training, `box_transe_loss(..., mode="head")` inverted query-box vs item argument order on odd steps, zeroing box-radius gradients on half the training steps while inference `score_items_cogbox_torch` used the correct order. Preserved unmodified as audited in Section 4.
- **Plan B (`CogFunc-KG`, [`cogfunc.py`](tools/kg_core_architecture_ab/cogfunc.py))**: Replaces the `303 x 1000 = 303,000`-parameter discrete state lookup tables with continuous Chebyshev polynomial operators evaluated directly on `v in [0, 1]` (`M=32` -> `96,000` parameters, `-68.3%`), with `log20` warping on right-skewed `pkc` and Sobolev 2nd-difference regularization (`ChebPure_M32`), plus residual-gated `ResGated_Active`.
- **Plan C (`HyperCog-KG`, [`hypercog.py`](tools/kg_core_architecture_ab/hypercog.py))**: **Zero additional parameters (`303,000`)**, identical `384` steps and `lr = 1e-4`. Replaces linear $Q_i$ pooling over the 3-branch composite KC score $s^{\text{comp}}_{uk} = w_{\text{ml}} s^{\text{ml}}_{uk} + w_{\text{pk}} s^{\text{pk}}_{uk} + w_{\text{fr}} s^{\text{fr}}_{uk}$ with a strictly Q-grounded masked LogSumExp SoftMin bottleneck operator, while keeping `w_hop * s_hop(u, i)` linearly additive outside SoftMin:
  $$\text{Score}(u, i) = (1 - \lambda)\sum_{k \in Q_i} \tilde{w}_{ik} s^{\text{comp}}_{uk} + \lambda \left(-\tau \log \sum_{k: w_{ik} > 0} \tilde{w}_{ik} \exp(-s^{\text{comp}}_{uk} / \tau)\right) + w_{\text{hop}} s_{\text{hop}}(u, i)$$
  For single-KC items (`|Q_i| = 1`), this reduces identically to linear scoring.

### Stage 3: Ranking Fusion, Metrics & Non-Circular Audits
- **`Raw KGE`**: Pure descending KGE score ranking over the `729`-item candidate pool (`tie-break` by ascending `item_id`).
- **`KGE-only (3-seed rank fusion)`**: 3-seed rank fusion without `G_content` and without `sameq_priority`.
- **`Full Pipeline` (`Validation.rank`)**: Frozen downstream fusion combining KGE rank with static content prior `G_content` and `sameq_priority` (`tools/embedding_upgrade/evaluate.py`).
- **Audits ([`audit_posthoc.py`](tools/kg_core_architecture_ab/audit_posthoc.py))**:
  - Isolates `G_only` and `100% Zero-KGE (G_content + same-Q)` baselines;
  - Clean-support **all-branch** dual AOPC (`top_del` and bottleneck `bot_lift` evaluated over `active_kcs` where `w_content > 0`, excluding the `512` `w_content=0` dead edges in `Q.csv`);
  - **20-trial Adebayo** parameter-permutation sanity checks (fixing single-draw variance spikes);
  - `B1_AUC` over the `367` training students' `20%` held suffix buckets.

---

## 3. Verified Valid-Only Experimental Results (`92` Valid Students, 3-Seed Mean / Ensemble)

All numbers below come directly from the verified summaries in `runs/*/confirm_3seed_summary.json` and `runs/kg_core_architecture_ab_20261127/posthoc_audit/posthoc_audit_summary.json`, evaluated with 10,000-draw paired Student Bootstrap (`seed = 20261124`).

### 3.1 Endpoints & Recommendation Accuracy (`ACC@10/20`, `RPA@10/20`)

| System | Category | Raw ACC@10 / 20 | Raw RPA@10 / 20 | `KGE-only` 3s Rank<br>ACC10/20 \| RPA10/20 | Full ACC@10 / 20 | Full RPA@10 / 20 | Full vs `Core_Bal035` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| `G_only` | Zero-KGE Endpoint | — | — | — | 0.8249 / 0.8167 | **0.3492** / 0.3310 | — |
| `G_content + same-Q` | 100% Zero-KGE | — | — | — | 0.8249 / 0.8167 | **0.3488 / 0.3310** | — |
| `frozen` | Old Reference | 0.8192 / 0.8145 | 0.2307 / 0.2295 | 0.8193/0.8145 \| 0.2327/0.2317 | 0.8345 / 0.8260 | 0.2986 / 0.2892 | — |
| `aligned` | Pre-upgrade Base | 0.8258 / 0.8193 | 0.2119 / 0.2145 | 0.8247/0.8184 \| 0.2132/0.2188 | 0.8369 / 0.8322 | 0.3070 / 0.2977 | *(Note: `test` dropped to `0.8281/0.8192`)* |
| **`Core_Bal035`** | **Stage 1 Control** | 0.8415 / 0.8186 | 0.2018 / 0.2108 | 0.8428/0.8180 \| 0.2025/0.2116 | 0.8402 / 0.8274 | 0.3214 / 0.3068 | **Baseline** (`vs aligned` RPA@10 `+0.0144 [+0.0053,+0.0254]`) |
| `PTKG_Pillar1_StratLap` | Stage 2A (I) | 0.8397 / 0.8205 | 0.2049 / 0.2161 | 0.8392/0.8213 \| 0.2065/0.2152 | 0.8417 / 0.8315 | 0.3192 / 0.3048 | Full ACC@20 `+0.0040 [+0.0010,+0.0076]` |
| `PTKG_Unified` | Stage 2A (160/step) | 0.8394 / 0.8213 | 0.2110 / 0.2204 | 0.8414/0.8201 \| 0.2127/0.2191 | 0.8430 / 0.8305 | 0.3191 / 0.3055 | Full ACC@10 `+0.0028 [-0.0000,+0.0059]`, ACC@20 `+0.0031 [+0.0004,+0.0064]`<br>Raw RPA@10/20 `+0.0092 / +0.0096` |
| `PTKG_DedKCFR_Abelian` | Stage 2A (160/step) | 0.8383 / **0.8231** | **0.1818 / 0.1949** | 0.8394/0.8229 \| 0.1845/0.1961 | **0.8444 / 0.8342** | 0.3184 / 0.3052 | Full ACC@10 `+0.0041 [+0.0007,+0.0081]`, ACC@20 `+0.0067 [+0.0029,+0.0111]`<br>**Caveat**: Raw RPA@10 drops `-0.0199 [-0.0298,-0.0111]` |
| `CogBox_AsymQuery_D004` | Stage 2B (Plan A) | 0.8399 / 0.8172 | 0.2072 / 0.2118 | 0.8409/0.8174 \| 0.2097/0.2127 | 0.8403 / 0.8283 | 0.3196 / 0.3053 | Full ACC@10 `+0.0001 [-0.0023,+0.0025]` |
| `CogFunc_ChebPure_M32` | Stage 2B (Plan B1, -68.3% params) | 0.8401 / 0.8126 | 0.2055 / 0.2119 | 0.8412/0.8124 \| 0.2054/0.2114 | 0.8387 / 0.8258 | 0.3172 / 0.3036 | Full ACC@10 `-0.0015 [-0.0046,+0.0017]` |
| `CogFunc_ResGated_Active` | Stage 2B (Plan B2, 5x lr) | 0.8365 / 0.8098 | **0.2185 / 0.2188** | 0.8363/0.8098 \| 0.2198/0.2203 | 0.8385 / 0.8244 | 0.3178 / 0.3035 | Full ACC@20 `-0.0030 [-0.0058,-0.0002]`<br>Raw RPA@10 `+0.0168 [+0.0085,+0.0267]` |
| `HyperCog_SoftMin_L030` | Stage 2B (Plan C1, 0 extra params) | 0.8421 / 0.8204 | 0.2014 / 0.2088 | 0.8431/0.8201 \| 0.2004/0.2089 | 0.8410 / 0.8295 | **0.3215 / 0.3069** | Full ACC@10 `+0.0008 [-0.0011,+0.0027]`, ACC@20 `+0.0021 [-0.0000,+0.0048]`<br>Raw RPA@20 `-0.0020 [-0.0039,-0.0002]` |
| **`HyperCog_SharpL045`** | **Stage 2B (Plan C2, 0 extra params)** | **0.8434 / 0.8227** | 0.1971 / 0.2053 | **0.8440/0.8232** \| 0.1973/0.2055 | **0.8425 / 0.8334** | 0.3214 / 0.3061 | Full ACC@10 `+0.0023 [-0.0011,+0.0063]`<br>**Full ACC@20 `+0.0060 [+0.0023,+0.0106]`**<br>Raw RPA@20 `-0.0055 [-0.0087,-0.0023]` |

**KGE Marginal Contribution vs Zero-KGE (`G_content + same-Q`)**:
`G_content + same-Q` alone achieves `Full RPA@10/20 = 0.3488/0.3310` (higher than all KGE-enabled arms). Adding `Core_Bal035` / `HyperCog_SharpL045` KGE on top of `G_content + same-Q` raises `Full ACC@10` by `+0.0153` / `+0.0176` (`ACC@20 +0.0107` / `+0.0167`) at a trade-off of `-0.0274` in `Full RPA@10`. Thus ~98% of absolute `Full ACC@10` originates from the content prior + fusion backbone, while KGE provides the personalized mastery-accuracy lift.

### 3.2 Faithfulness, Manifold Recovery, Clean-Support AOPC & 20-Trial Adebayo

| System | `IN_Q_corr` (3s) | `OUT_Q_leak` Max | All-Branch `top_gain` [95% CI] | All-Branch `bot_lift_gain` [95% CI] | `bot/top` | `B1_AUC` (367) | 20-Trial Adebayo `seed42` Raw ACC@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Core_Bal035` | +0.8309 | `7.4e-16` | +0.9547 [+0.8774,+1.0366] | +0.5769 [+0.5208,+0.6400] | 0.604 | 0.488 | 0.7239 +/- 0.0179 |
| `CogBox_AsymQuery_D004` | +0.8361 | `5.9e-16` | +1.1267 [+1.0437,+1.2119] | +0.6731 [+0.6038,+0.7525] | 0.597 | 0.485 | 0.7240 +/- 0.0226 |
| `CogFunc_ChebPure_M32` | +0.8383 | `8.9e-16` | +0.9855 [+0.8988,+1.0760] | +0.5674 [+0.5102,+0.6319] | 0.576 | 0.486 | 0.7801 +/- 0.0122 *(global item-mean residual)* |
| `HyperCog_SoftMin_L030` | +0.8328 | `1.2e-15` | +0.8781 [+0.8054,+0.9531] | +0.5289 [+0.4843,+0.5759] | 0.602 | 0.489 | 0.7316 +/- 0.0161 |
| `HyperCog_SharpL045` | +0.7748 | `7.4e-16` | +0.6644 [+0.6081,+0.7222] | +0.5249 [+0.4799,+0.5715] | **0.790** | 0.495 | 0.7385 +/- 0.0148 |
| `PTKG_Unified` (GI) | +0.833 | `8.9e-16` | +0.8165 [+0.7400,+0.8966] | +0.4966 [+0.4506,+0.5468] | 0.608 | 0.483 | 0.6968 +/- 0.0180 |
| `PTKG_DedKCFR_Abelian` (GI) | **+0.908** | `4.4e-16` | +0.7630 [+0.7078,+0.8189] | +0.4102 [+0.3784,+0.4426] | 0.538 | 0.472 | 0.7165 +/- 0.0226 |

---

## 4. Honest Limitations & Scientific Caveats

1. **Valid-only Exploratory Status & Multiple-Comparison Exposure**: Across `kg_core_upgrade` (`27` arms), `kg_graph_innovation` (`54` arms), and `kg_core_architecture_ab` (`26` arms), `107` candidate arms were explored on the same `92` validation students. A `4,000`-trial max-statistic sign-flip test across the `25` AB arms yields adjusted `p = 0.100` on `Full ACC@10` (`Raw RPA@10 p = 0.001`). Unbiased statistical confirmation requires a single pre-registered run on the sealed `115` test split.
2. **`B1_AUC(367) < 0.50`**: All systems score `0.459–0.495` on the 367 training students' held-out `20%` suffix bucket discrimination task (below random `0.50`), showing no positive suffix-bucket separation signal in training graph embeddings alone.
3. **HyperCog Algebraic Bottleneck Shift**: The increase in `bot/top` ratio to `0.790` (vs `0.604` baseline) and drop in `top_gain` is a direct algebraic consequence of SoftMin shifting sensitivity toward the lowest-scoring KC inside $Q_i$, verified under frozen weights (`linear -> softmin` reduces `top_del` by `22.8%` and raises `bot_lift` by `+61.0%`).
4. **CogBox `mode="head"` Training Order Bug**: `cogbox.py:359-367` swaps query/item arguments during odd training steps; results above reflect the originally logged runs without silent retraining.
5. **ACC vs RPA Pareto Trade-off**: No single KGE mechanism improves both `Raw ACC` and `Raw RPA` simultaneously on `92` valid (`HyperCog_SharpL045` gains `ACC@20` while trading `Raw RPA@20 -0.0055`; `PTKG_DedKCFR_Abelian` gains `Full ACC` while trading `Raw RPA@10 -0.0199`).

---

## 5. Repository Structure (What Is Included vs Excluded)

```text
.
├── README.md                              # This end-to-end guide
├── requirements.txt                       # Minimal Python dependencies (PyTorch, NumPy, SciPy)
├── .gitignore                             # Ignores __pycache__ and heavy regenerated checkpoints
├── docs/                                  # Detailed Chinese technical & audit reports
│   ├── 01_Core_Bal035_三重重构验证报告.md
│   ├── 02_PTKG_图谱结构与构图创新报告.md
│   └── 03_CogBox_CogFunc_HyperCog_架构对比与实证报告.md
├── data/processed/kg4ex_algebra/Q.csv     # Static 1,084 x 112 Q-matrix
├── runs/
│   ├── pkc_step_set_20261029/student_split.json
│   ├── cogeer_cms_fpkc_20261102/          # 80% prefix steps & forgetting arrays
│   ├── content_local_probe_20261104/content.npz
│   ├── po_seen_comparison_20261103/reference.npz
│   ├── kg_edu_baselines_20261124/inputs/pool_729.json
│   ├── semantic_fpkc_20261113/            # Warm-start control embeddings, 367-train graph, valid pool
│   ├── embedding_upgrade_20261124/        # Baseline valid.npz scores for paired comparison
│   ├── kg_core_upgrade_20261126/          # Precomputed Stage 1 JSON summaries + README
│   ├── kg_graph_innovation_20261127/      # Census JSON + Stage 2A JSON summaries + README
│   └── kg_core_architecture_ab_20261127/  # Stage 2B JSON summaries + posthoc_audit_summary.json
└── tools/
    ├── cogeer_acc/cogeer_acc.py           # Official ACC evaluation implementation
    ├── independent_cognitive_simulators/data.py  # Sequence CSV/NPZ helper
    ├── rec_supervision_probe/             # B1_AUC suffix bucket probe
    ├── embedding_upgrade/                 # Validation() frozen evaluator + NumPy TransE ref
    ├── kg_core_upgrade/                   # Stage 1 Core_Bal035 + test_upgrade.py
    ├── kg_graph_innovation/               # Stage 2A PT-KG + census_367.py + unit tests
    └── kg_core_architecture_ab/           # Stage 2B CogBox/CogFunc/HyperCog + audit_posthoc.py + tests
```

**Deliberately Excluded**:
- All `test/`, `HeldOut`, `test_triples.txt`, `valid_triples.txt`, and external baseline `test/` evaluations.
- Heavy regenerable `.npz` checkpoint artifacts (`confirm_3seed/*.npz`, `embeddings_full/control/seed*/checkpoint`) to keep the repository at ~59 MB (`max single file = 14.4 MB`).

---

## 6. Quickstart & Reproduction Commands

Tested with **Python 3.10**, **PyTorch 2.9.1+cu126**, **NumPy 1.23.5**, and **SciPy 1.15.3** (CUDA GPU recommended for training runs; all unit tests run on CPU in seconds).

### Step 1: Environment Setup
```bash
pip install -r requirements.txt
```

### Step 2: Run All Anti-Leakage & Mathematical Unit Tests (CPU, ~30s total)
```bash
# Stage 1 Core_Bal035 tests (6 tests: Q-grounding, float64 finite-diff, Kahn DAG, direction check)
python -B -m unittest discover -s tools/kg_core_upgrade/tests -v

# Stage 2A PT-KG tests (48 tests: isolation AST/I/O firewall, Laplacian, ZPD, spectral graph invariants)
python -B -m unittest discover -s tools/kg_graph_innovation/tests -v

# Stage 2B CogBox/CogFunc/HyperCog + Post-Hoc Audit tests (58 tests: 0 OUT-Q leak, Chebyshev, SoftMin, AOPC hand-checks)
python -B -m unittest discover -s tools/kg_core_architecture_ab/tests -v
```

### Step 3: Non-Destructive Pipeline & Census Verification
```bash
# Dry-run Stage 2B 3-seed confirmation pipeline (verifies configs & asset manifest without writing)
python -B tools/kg_core_architecture_ab/run_confirm_3seed_ab.py --dry-run

# Re-run the 367-train structural census (writes runs/kg_graph_innovation_20261127/census_367.json)
python -B tools/kg_graph_innovation/census_367.py
```

### Step 4: Reproduce Training, 3-Seed Confirmation & Post-Hoc Audit (GPU Recommended)
```bash
# Stage 1: Seed-42 ablation & 3-seed confirmation (Core_Bal035, SoftPrereq, Hybrid)
python -B tools/kg_core_upgrade/run_pilot.py
python -B tools/kg_core_upgrade/run_confirm_3seed.py

# Stage 2A: PT-KG R1-R4b Seed-42 ablations & 3-seed confirmation
python -B tools/kg_graph_innovation/run_ablation_r1.py
python -B tools/kg_graph_innovation/run_confirm_3seed.py

# Stage 2B: CogBox / CogFunc / HyperCog R1-R3 ablations & 3-seed confirmation (writes confirm_3seed/*.npz)
python -B tools/kg_core_architecture_ab/run_ab_seed42.py
python -B tools/kg_core_architecture_ab/run_ab_r2_seed42.py
python -B tools/kg_core_architecture_ab/run_ab_r3_seed42.py
python -B tools/kg_core_architecture_ab/run_confirm_3seed_ab.py

# Post-hoc audit (Zero-KGE endpoints, all-branch dual AOPC, 20-trial Adebayo)
# Requires confirm_3seed/*.npz checkpoints produced by run_confirm_3seed_ab.py and kg_graph_innovation/run_confirm_3seed.py
python -B tools/kg_core_architecture_ab/audit_posthoc.py
```
