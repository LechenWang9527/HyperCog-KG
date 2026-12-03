# kg_core_upgrade_20261126（valid-only）

KG4EER 核心架构三重重构（构图重构、Q-Grounded 对齐与非抵消遗忘、多分支自然分散度均衡）在 367 训练生 + 92 验证生上的全部消融与 3 种子集成终审产物。全程零触碰 115 测试集。

- `pilot_seed42_summary.json` / `pilot_seed42/`：首轮 9 组 `seed42` 消融（含塌缩 `W_new` 故障定位与 `Arm4` 突破）。
- `pilot_v2_seed42_summary.json` / `pilot_v2_seed42/`：次轮 10 组 `seed42` 消融（去塌缩 `W_v2` 变体、先修边与先修两跳、三分支均衡 `V2_4`）。
- `pilot_v3_seed42_summary.json` / `pilot_v3_seed42/`：三轮 8 组 `seed42` 消融（含同算力 `Control_384_8neg`、同老预算 `Core_256_1neg`、先修软重加权 `SoftPrereq` 与 `Hybrid 8/2, 7/3, 5/5`）。
- `confirm_3seed_summary.json` / `confirm_3seed/`：5 大终选系统（`Control_384_8neg`、`Core_Bal035`、`SoftPrereq_Bal040`、`Hybrid8_2_Bal040`、`Hybrid5_5_Bal040`）3 种子（`42/43/44`）集成权重、Valid 得分、10,000 次配对 Bootstrap 置信区间、AOPC 忠实度与 Adebayo 健全性检验结果。
- `artifact_hashes.json`：全目录文件 SHA-256 哈希清单。
- 对应代码：`tools/kg_core_upgrade/`；正式分析报告：`documents/07_改进方向研究/KG核心重构_构图排序融合三重升级验证报告_20261126.md`。
