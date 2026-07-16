# 可复现范围与缺失资产

## 当前仓库可以复现什么

不依赖历史数据/checkpoint：

- Minecraft schematic/NBT/TFRecord 等格式解析与稀疏样本处理；
- 统一 manifest schema、adapter 和确定性 split；
- 结构指标与完好/损坏 fixture；
- 规则 planner -> refiner -> `.schem` 导出与 round-trip；
- P5 程序化 smoke；
- 盲评包、投票校验、聚合、gate report 和 release guard 的代码路径；
- P6 宏动作 schema、token 化、压缩和 replay 测试。

安装完整测试依赖：

```bash
python -m pip install -e ".[dev,train]"
python -m pytest -q
```

轻量端到端导出：

```bash
python -m cli.generate --out runs/demo --seed 20260622
```

输出包含 voxel、四视图、指标和 Sponge `.schem`；随后会重新解析 schematic 并验证 round-trip。

## 当前仓库不能诚实承诺什么

以下资产曾存在于远程训练主机或迁移包，但没有作为公开发布物保留：

- 32³ / 64³ factorized 数据 shards；
- 112k CityJSON 预训练 patch 和 30k native Minecraft patch；
- VQ-VAE、MaskGIT、continuous prior、UNet repair、role-token 模型 checkpoint；
- 完整多 seed candidate pools；
- `p5hr_verified_v1` 的全量训练数据与学习型生成 checkpoint；
- P6 30MB 级压缩 token 数据集；
- 真实人工盲评结果（实际未完成）。

因此，历史 `run_*.sh` 可以说明当时如何运行，但不能在没有数据和 checkpoint 的新环境中直接复现论文式结果。报告中的绝对路径是证据，不是下载地址。

## 为什么不发布本机现有大文件

工作区盘点时约有：

- `remote_artifacts/`：约 3.0GB；
- `migration_handoff_20260603/`：约 3.1GB；
- 迁移 tar：约 2.7GB；
- deployment/checkpoint 归档：约 0.1GB。

它们包含重复权重、缓存、临时候选、来源不明样本和远程目录快照。直接上传既不利于复现，也可能违反数据许可，并会让 Git 历史永久膨胀。因此 `.gitignore` 明确排除它们。

## 数据 schema

历史预处理稀疏样本：

```text
shape       int32[3]
coords      int32[N,3]
block_ids   int32[N]
palette     str[M]
```

后期统一格式和 semantic class 见 [DATA_FORMAT.md](DATA_FORMAT.md)。P6 action/token 接口见 [P6_ACTION_DATA.md](P6_ACTION_DATA.md)。

## 依赖边界

- Python 3.10/3.11 是推荐组合；历史远程运行覆盖过 Python 3.8 和 3.12。
- CPU 数据/评估主依赖：NumPy、Pandas、Pillow、protobuf、PyYAML。
- 学习模型与完整测试还需要 PyTorch。
- Fabric mod 是独立 Gradle 工程，版本由 `fabric_litai_mod/gradle.properties` 和 `build.gradle` 固定。

## 结果证据优先级

阅读历史结果时建议按以下强度排序：

1. 可重新运行的测试和 round-trip；
2. JSON 指标与固定 seed 报告；
3. checkpoint + 数据 + 命令齐全的实验记录；
4. 只保留 Markdown 数字或截图的远程实验；
5. 主观“看起来更好”的记录。

role-token 和早期 64³ 的多项结果属于第 3-4 级：数字与图像可信地记录了当时观察，但缺少完整公开训练资产，不能声称完全可复现。
