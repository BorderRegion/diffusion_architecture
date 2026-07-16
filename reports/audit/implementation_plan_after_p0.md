# P0 后分阶段实施计划

本计划基于 2026-06-20 的 P0 真实审计结果制定。P0 结论：优先解决数据/表示/采样门禁，不能先扩大模型或直接继续训练。

## P1 审计工具固化

目标：把 `reports/audit/p0_dataset_audit.py` 固化为可重复 CLI。

产物：

- `cli/audit.py`
- `tests/test_audit_metrics.py`
- `configs/example_audit.yaml` 或等价 argparse 默认配置
- `reports/audit/` 可复现输出

细化：

- 复用 patch export 的 `patch_manifest.jsonl`、`shard_manifest.jsonl`、`coords_i/block_ids_i`。
- 参数化 `--dataset`、`--out`、`--samples`、`--seed`、`--patch-size`、结构阈值。
- 固化指标：air_ratio、non_air、LCC、component_count、isolated_blocks、unsupported proxy、roof coverage proxy、terrain/vegetation ratio、hash leak。
- 输出 `stats.json`、`sample_metrics.jsonl`、多视图 PNG。

验收：

- 远程 CPU 主机真实数据端到端跑通。
- 同 seed 两次 `stats.json` 的稳定字段一致。
- 单测覆盖连通性、孤立块、支撑 proxy、roof proxy、quantile。

## P2 统一数据系统

目标：定义统一样本格式并落地 manifest。

产物：

- `data/schema.py`
- `data/pipeline/*`
- `data/mapping/block_to_semantic.yaml`
- `docs/DATA_FORMAT.md`
- `manifests/<version>/manifest.json`

细化：

- 把当前 patch export 映射到统一格式，保留原始 block id/palette。
- 先填 `metadata/blocks/previews`，`semantic/support/actions` 留可验证接口。
- 清洗规则优先针对 P0 风险：非建筑标题、地形/植被比例、弱 roof proxy、孤立/悬空、过小样本。
- split 必须按 source/sample/augmentation source 分组。

验收：

- 同输入两次 manifest 哈希一致。
- 植入脏样本全被剔除。
- train/test 近重复集合为空。

## P3 数据扩充适配器

目标：多来源 adapter 独立化，许可账本先行。

产物：

- `data/adapters/minecraft.py`
- `data/adapters/procedural.py`
- `data/adapters/mesh.py`
- `data/adapters/osm.py`（可选）
- `reports/license_ledger.csv`

细化：

- Minecraft adapter 先覆盖现有 patch/canonical export。
- 程序化 adapter 可复用 `mc_preprocess/generate_procedural_minecraft_buildings.py`。
- mesh/CityJSON 只作为结构先验，不进入 Minecraft 材质分布训练。
- unknown/missing license 默认不得进入正式训练集。

验收：

- adapter 产物通过 schema 与 P4 验证器阈值。
- license ledger 完整。

## P4 结构验证器

目标：替代 P0 启发式，成为后续裁判。

产物：

- `structure/metrics/*.py`
- `structure/score.py`
- `tests/fixtures/`
- `docs/STRUCTURE_METRICS.md`

细化：

- 从 P1 指标升级为确定义：LCC、地面连接、孤立/悬空组件、楼板连续性、墙体连续性、屋顶覆盖率、封闭空间比例、可达性、门窗落墙、异常碎片。
- 阈值/权重配置化。

验收：

- 完好建筑高分，断墙/缺顶/悬空低分。
- 同输入同分。

## P5 分层生成基线

目标：建立低分语义规划器 + 高分结构细化器，避免直接完整高分辨率生成。

产物：

- `models/planner/*`
- `models/refiner/*`
- `baselines/*`
- 固定 seed 样本和评估表

细化：

- 先从 occupancy/semantic scaffold 做 16³ 或 32³ planner。
- 复用现有 factorized/role/layout prior 代码，只有接口不适配时新建。
- 对照基线至少包含现有 factorized pipeline 或程序化建筑。

验收：

- 规划器稳定产生地基、连续墙、楼板、屋顶。
- 留出集结构分显著高于基线。

## P6 宏动作建造模型

目标：宏动作 schema、执行器、伪轨迹、动作 Transformer。

产物：

- `actions/schema.py`
- `actions/executor.py`
- `actions/trajectory_builder.py`
- `models/action_transformer/*`

细化：

- 用 P4 验证中间态，确保不把碎片动作轨迹当正样本。
- 伪轨迹从 P2 semantic/support 推导。

验收：

- undo/replay/hash 单测通过。
- 伪轨迹逐方块复原原建筑。

## P7 损坏恢复与修复模型

目标：可控损坏、修复策略、检测-修复闭环。

产物：

- `damage/generator.py`
- `models/repair/*`
- `pipeline/repair_loop.py`

验收：

- 修复后 P4 结构总分提升。
- 闭环有上限、无震荡。

## P8 世界模型

启动条件：P5 与 P6 均达标。

目标：离线序列模型预测未来结构 latent、完整度、风险与动作价值。

验收：

- 相对“仅动作 Transformer”基线，在完整度、规划能力或修复成功率上有改善。
