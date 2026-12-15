# HyperCog-KG

**Final Frozen Mainline for Cognitive-State Knowledge Graph Exercise Recommendation (`aligned` -> `Core_Bal035` -> `PTKG_Strip00` -> `Joint_SharpL045`)**

Self-contained codebase, anti-leakage firewalls, valid-only ablations (`92` valid students), and **one-shot isolated `115`-student blind-test evaluation** (aligned across all `26` models) for Knowledge-Graph-based Cognitive-State Exercise Recommendation on PSLC **Algebra2005**.

> **Final Freeze & Anti-Leakage Boundary Notice**
> - All model development, structural census, and ablation screening were conducted strictly on `367` training prefixes and `92` validation students.
> - On `2026-12-15`, the frozen checkpoints (`seed 42/43/44`, zero retraining, zero hyperparameter tuning) of the final progression (`Core_Bal035`, `PTKG_Strip00`, `PTKG_Strip01`, `Joint_SharpL045`) were evaluated in a **strict two-process isolated one-shot blind test** on all `115` held-out test students (`runs/kg_mainline_test_20261215/`), aligned with the previously sealed `22`-baseline benchmark (`26` models total).
> - **Freeze Discipline**: No hyperparameters or architectures in these sealed tracks may be tuned backward from the `115` test results. Raw heavy training checkpoints (`confirm_3seed/*.npz`) remain excluded via `.gitignore` to keep the repository lightweight (~65 MB total, max single file ~14.4 MB, no Git LFS required), while all verified SHA-256 manifests, JSON/CSV tables, and compact blind-test prediction packages (`4.0 MB`) are shipped directly.

---

## 1. Final Frozen 4-Stage Mainline Architecture

```mermaid
flowchart LR
    S0["Stage 0: aligned (Legacy #1 Baseline)<br/>D_FPKC + control P + G_content<br/>256-step alignment + median rank + same-Q<br/>Defects: OUT_Q=+0.8445, self-canceling fr, no DAG"]
    --> S1["Stage 1: Core_Bal035 (Backbone Refactor)<br/>1) Q-Grounded local pooling (OUT_Q=0)<br/>2) Non-canceling per_kc_frkc<br/>3) covers + 367-train acyclic prereq DAG 2-hop (0.20)<br/>4) Dispersion balance (1.0, 0.35, 0.35)"]
    --> S2["Stage 2: PTKG_Strip00 (Pure Graph Governance)<br/>1) Stratified sqrt state sampling + 1D/2D ordinal Lap<br/>2) Prune 692 zero-weight dead covers edges<br/>3) coreq/subset aux concept pool + spectral smoothing<br/>Strictly 1,563 entities (0 added) & 0 scoring edits"]
    --> S3["Stage 3: Joint_SharpL045 (Final Champion)<br/>Zero-extra-parameter HyperCog SoftMin bottleneck<br/>(lambda=0.45, tau=0.8) on clean PT-KG representations<br/>#1 across ALL 26 models on BOTH all-729 & unseen-only"]
```

### Summary of Each Stage

1. **Stage 0 — Legacy `aligned` ([`tools/embedding_upgrade/`](tools/embedding_upgrade/))**:
   - Previous `#1` across `22` cross-family baselines (`115` test: `all-729 ACC@10/20 = 0.8281/0.8192`, `RPA@10/20 = 0.3146/0.3043`), but diagnostic decomposition exposed severe off-question KC crosstalk (`OUT_Q_corr = +0.8445`), algebraic forgetting self-cancellation, missing structural/prerequisite topology, and 2.6x branch dispersion imbalance.
2. **Stage 1 — `Core_Bal035` ([`tools/kg_core_upgrade/`](tools/kg_core_upgrade/))**:
   - Fixes all four structural defects with Q-grounded local aggregation (`OUT_Q = 0.0`), symmetric KC-grounded forgetting `per_kc_frkc`, `10,642` weighted `(ex, covers, kc)` edges + `48`-KC / `102`-edge strictly acyclic train-only prerequisite DAG (`w_hop = 0.20`), and branch balance `(w_ml, w_pk, w_fr) = (1.0, 0.35, 0.35)`.
3. **Stage 2 — `PTKG_Strip00` ([`tools/kg_graph_innovation/`](tools/kg_graph_innovation/), [`tools/kg_clean_ptkg/`](tools/kg_clean_ptkg/))**:
   - Addresses 367-train KG skew (`exfr` `82.87%` dominance, `pkc` high-bin sparsity, `692` dead `Q.csv` links, `64/112` orphan KCs) via `stratified_sqrt` state sampling, 1D/2D ordinal Laplacian (`0.015`, raising `pkc_adj_cos` `0.776 -> 0.887`), `denoised_covers` (`10,642 -> 9,950`), and decoupled `coreq/subset` auxiliary concept pool (`aux=32`) + spectral smoothing (orphan KCs `64 -> 2`).
   - Surgical ablations (`PurePTKG` + `Strip-ZPD`) proved the scoring-tail `ZPD 0.05` term redundant, and the `115`-student blind test further showed zero-extra-entity `PTKG_Strip00` generalizes better than the `21`-anchor `PTKG_Strip01` across all full-pipeline metrics.
4. **Stage 3 — `Joint_SharpL045` ([`tools/kg_ptkg_hypercog_joint/`](tools/kg_ptkg_hypercog_joint/), [`tools/kg_core_architecture_ab/`](tools/kg_core_architecture_ab/))**:
   - Replaces linear multi-KC averaging with a **zero-extra-parameter**, strictly $Q_i^+$-masked LogSumExp **HyperCog SoftMin** conjunctive operator ($\lambda = 0.45, \tau = 0.8$) over clean PT-KG representations (evaluated strictly as-is from the sealed `2026-12-08` checkpoint):
     $$\text{Score}_{\text{Joint}}(u, i) = (1 - \lambda)\sum_{k \in Q_i^+} \tilde{w}_{ik} s^{\text{comp}}_{uk}(i) + \lambda \left(-\tau \log \sum_{k \in Q_i^+} \tilde{w}_{ik} \exp(-s^{\text{comp}}_{uk}(i) / \tau)\right) + 0.20\,s_{\text{hop}}(u, i) + 0.05\,s_{\text{zpd}}(u, i)$$

---

## 2. Final `115`-Student One-Shot Blind Test Results (Aligned Across All `26` Models)

Full machine-readable tables: [`runs/kg_mainline_test_20261215/full115/comparison/all-729.csv`](runs/kg_mainline_test_20261215/full115/comparison/all-729.csv), [`unseen-only.csv`](runs/kg_mainline_test_20261215/full115/comparison/unseen-only.csv), and [`summary.json`](runs/kg_mainline_test_20261215/full115/comparison/summary.json) (10,000-draw paired Bootstrap `seed = 20261124` + 10,000 paired sign-flip permutations + **Holm-Bonferroni FWER** correction across the 3 primary candidate tracks).

### 2.1 Mainline Progression & Representative Baselines (`115` Held-Out Students)

| Family / Stage | Model | `Raw KGE`<br>ACC@10/20 \| RPA@10/20 | `all-729` Full<br>ACC@10/20 \| RPA@10/20 | `unseen-only` Full *(0 rep)*<br>ACC@10/20 \| RPA@10/20 | `IN_Q` / `OUT_Q_leak` / `bot/top` |
|---|---|---:|---:|---:|---|
| Zero-KGE Endpoint | `G_content + same-Q` | — | 0.8088/0.8014 \| **0.3661/0.3443** | — | — |
| Best CF / Seq Baseline | `BPR-MF_error` / `BERT4Rec` | — | 0.7309/0.7177 ; 0.7126/0.7143 | 0.6791/0.6820 ; 0.7104/0.7011 | — |
| Best External Edu Baseline | `NR4DER (inductive)` | — | 0.7991/0.7963 \| 0.2055/0.2094 | 0.7987/0.7971 \| 0.2039/0.2083 | — |
| Original Paper Repro | `KG4EER Origin (prefix)` | — | 0.7428/0.7558 \| 0.1303/0.1076 | 0.7442/0.7501 \| 0.1289/0.1005 | — |
| Stage 0 (Old #1) | `aligned` | 0.8181/0.8076 \| **0.2081**/0.2147 | 0.8281/0.8192 \| 0.3146/0.3043 | 0.8238/0.8131 \| 0.3070/0.2975 | Legacy `OUT_Q=+0.8445` |
| Stage 1 (Backbone) | `Core_Bal035` | 0.8296/0.8083 \| 0.1989/0.2125 | 0.8243/0.8134 \| 0.3225/**0.3100** | 0.8193/0.8084 \| 0.3126/0.3021 | `+0.8231` / `1.78e-15` / `0.348` |
| Stage 2 (Pure Graph) | **`PTKG_Strip00_PureConcept`** | 0.8285/0.8103 \| 0.2042/0.2190 | 0.8268/0.8174 \| 0.3224/0.3100 | 0.8223/0.8126 \| 0.3118/**0.3022** | **`+0.8346`** / `1.78e-15` / `0.391` |
| *(Ablation)* Anchors | `PTKG_Strip01_WithAnchors` | 0.8288/0.8097 \| 0.2049/**0.2197** | 0.8258/0.8168 \| 0.3214/0.3096 | 0.8212/0.8120 \| 0.3108/0.3017 | `+0.8304` / `1.33e-15` / `0.381` |
| **Stage 3 (Final #1)** | **`Joint_SharpL045`** | **0.8319/0.8131** \| 0.2011/0.2174 | **0.8294/0.8206 \| 0.3261**/0.3099 | **0.8253/0.8169 \| 0.3139**/0.3020 | `+0.8278` / `1.78e-15` / **`0.807`** |

### 2.2 Key Statistical Highlights (`115` Blind Test, Holm-Bonferroni FWER Adjusted)

- **`Joint_SharpL045` sweeps `#1` across all 26 models on ALL 8 full-pipeline metrics** (`all-729` 4/4 + `unseen-only` 4/4), and **3/3 leave-one-seed-out subsets** simultaneously beat `aligned`'s full 3-seed ensemble on all four `all-729` metrics.
- **`Joint_SharpL045` vs `aligned`**: `all-729 RPA@10 +0.0115 [+0.0049,+0.0190] (p_holm=0.0024)`, `RPA@20 +0.0056 [+0.0015,+0.0102] (p_holm=0.0387)`, `Raw ACC@10 +0.0137 [+0.0078,+0.0200] (p_holm=0.0006)`. *(Honest caveat: `all-729 ACC@10/20` gains `+0.0012/+0.0014` are positive but their 95% CIs cross `0`.)*
- **`Joint_SharpL045` vs `Core_Bal035`**: `all-729 ACC@10 +0.0050 (p_holm=0.0336)`, `ACC@20 +0.0072 (p_holm=0.0006)`; `unseen ACC@10 +0.0060 (p_holm=0.0252)`, `ACC@20 +0.0086 (p_holm=0.0003)`; `Raw ACC@20 +0.0048 (p_holm=0.0006)`, `Raw RPA@20 +0.0049 (p_holm=0.0149)`.
- **`Joint_SharpL045` vs `PTKG_Strip00` (direct pairwise)**: significantly higher on `all-729 ACC@10 (+0.0026, p=0.0254)`, `ACC@20 (+0.0032, p=0.0016)`, `RPA@10 (+0.0037, p=0.0073)` and `unseen ACC@10/20/RPA@10 (p=0.0133/0.0002/0.0276)`.
- **`PTKG_Strip00` vs `Core_Bal035` (pure graph, 0 added entities, 0 scoring edits)**: significantly raises `all-729 ACC@20 (+0.0040, p_holm=0.0044)`, `unseen ACC@20 (+0.0042, p_holm=0.0008)`, and `Raw RPA@10/20 (+0.0053/+0.0065, p_holm=0.0094/0.0010)`.

---

## 3. Valid-Only Development Summary (`92` Valid Students, 3-Seed Ensemble)

| Stage | Model | Raw ACC@10/20 | Raw RPA@10/20 | Full ACC@10/20 | Full RPA@10/20 | `pkc_adj_cos` |
|---|---|---:|---:|---:|---:|---:|
| Zero-KGE | `G_content + same-Q` | — | — | 0.8249 / 0.8167 | **0.3488 / 0.3310** | — |
| Stage 0 | `aligned` | 0.8258 / 0.8193 | 0.2119 / 0.2145 | 0.8369 / 0.8322 | 0.3070 / 0.2977 | — |
| Stage 1 | `Core_Bal035` | 0.8415 / 0.8186 | 0.2018 / 0.2108 | 0.8402 / 0.8274 | **0.3214 / 0.3068** | 0.776 |
| Stage 2 | `PTKG_Strip00_PureConcept` | 0.8396 / 0.8218 | 0.2084 / 0.2184 | 0.8427 / 0.8305 | 0.3187 / 0.3058 | 0.887 |
| *(Ablation)* | `PTKG_Strip01_WithAnchors` | 0.8395 / 0.8211 | **0.2110 / 0.2205** | 0.8435 / 0.8303 | 0.3195 / 0.3049 | 0.886 |
| **Stage 3** | **`Joint_SharpL045`** | **0.8424 / 0.8240** | 0.2053 / 0.2146 | **0.8440 / 0.8334** | 0.3202 / 0.3053 | **0.887** |

---

## 4. Repository Structure & Technical Reports

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── 00_封刀主线改动总览_aligned到JointSharpL045.md          # End-to-end frozen mainline change whitepaper
│   ├── 01_Core_Bal035_三重重构验证报告.md
│   ├── 02_PTKG_图谱结构与构图创新报告.md
│   ├── 03_CogBox_CogFunc_HyperCog_架构对比与实证报告.md
│   ├── 04_PTKG_HyperCog联合融合验证记录.md
│   ├── 05_PurePTKG极简剥离与去ZPD验证记录.md
│   └── 06_主线三路线_115测试集隔离盲测终局汇总与定稿总纲.md
├── data/processed/kg4ex_algebra/Q.csv
├── runs/
│   ├── kg_core_upgrade_20261126/              # Stage 1 valid JSON summaries
│   ├── kg_graph_innovation_20261127/          # Census + Stage 2A valid JSON summaries
│   ├── kg_core_architecture_ab_20261127/      # Stage 2B AB + post-hoc audit JSONs
│   ├── kg_ptkg_hypercog_joint_20261208/       # Stage 3 Joint valid JSON + SHA-256
│   ├── kg_clean_ptkg_20261210/                # PurePTKG peeling ablation JSON + SHA-256
│   ├── kg_ptkg_strip_zpd_20261215/            # Strip-ZPD 2-arm valid JSON + SHA-256
│   └── kg_mainline_test_20261215/             # Sealed 115 blind test (26-row CSVs, JSONs, ledger, 24-file SHA-256)
└── tools/
    ├── kg_core_upgrade/                       # Stage 1 Core_Bal035 + tests
    ├── kg_graph_innovation/                   # Stage 2 PT-KG + run_strip_zpd_confirm.py + tests
    ├── kg_clean_ptkg/                         # Minimal PurePTKG ablation + tests
    ├── kg_core_architecture_ab/               # CogBox / CogFunc / HyperCog + post-hoc audit + tests
    ├── kg_ptkg_hypercog_joint/                # Stage 3 Joint_SharpL045 + tests
    └── kg_mainline_test_eval/                 # Extensible two-process isolated test evaluator + 8 firewall tests
```

---

## 5. Quickstart & Verification Commands

```bash
# 1. Verify all 24 sealed 115-blind-test artifact SHA-256 digests
python -B -c "import hashlib, json; from pathlib import Path; h=json.load(open('runs/kg_mainline_test_20261215/artifact_hashes.json')); bad=[k for k,v in h.items() if hashlib.sha256(Path(k).read_bytes()).hexdigest()!=v]; assert not bad, bad; print(f'OK: {len(h)}/{len(h)} SHA-256 verified')"

# 2. Run isolation, firewall, authorization, lock, prefix-audit, and math unit tests
python -B -m unittest discover -s tools/kg_core_upgrade/tests -v
python -B -m unittest discover -s tools/kg_graph_innovation/tests -v
python -B -m unittest discover -s tools/kg_clean_ptkg/tests -v
python -B -m unittest discover -s tools/kg_core_architecture_ab/tests -v
python -B -m unittest discover -s tools/kg_ptkg_hypercog_joint/tests -v
python -B -m unittest discover -s tools/kg_mainline_test_eval/tests -v
```

---

## 6. Honest Limitations

1. **Offline single-dataset evaluation**: All metrics measure offline mastery-readiness (`ACC`) and remedial opportunity (`RPA`) on PSLC `Algebra2005` rather than randomized pre/post-test learning gains.
2. **`ACC` CI vs legacy `aligned`**: On `115` blind test, `Joint_SharpL045` leads `aligned` across all 8 full-pipeline metrics and all 3 leave-one-out seed subsets, with FWER-significant gains on `all-729 RPA@10/20`, `Raw ACC@10`, and vs `Core_Bal035`/`PTKG_Strip00`/`PTKG_Strip01`, while `all-729 ACC@10/20` deltas vs `aligned` (`+0.0012/+0.0014`) have 95% CIs crossing zero.
3. **`B1_AUC(367) < 0.50`**: Training-suffix Bucket-1 vs Bucket-2 discrimination remains `0.48–0.49` across all KG variants.
4. **Frozen `Joint_SharpL045` config**: Retains `zpd_branch_weight = 0.05` from its `2026-12-08` freeze to obey zero-retraining / zero-test-feedback discipline.
