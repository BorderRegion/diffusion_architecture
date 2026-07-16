# Diffusion Architecture

Minecraft 建筑生成研究归档：从稠密体素、VQ/VAE、MaskGIT 式掩码生成，到分层 role-token、结构修复和宏动作序列的实验代码与复盘。

> **项目状态：研究未达成最终目标。** 仓库中的模型确实学到了一部分几何重建、结构修复和粗粒度生成能力，但没有稳定生成达到人工审美标准的 Minecraft 建筑。最新正式门禁仍为 `FAIL`：自动结构/多维指标通过，30 组盲评尚无有效人工投票，因此后续 P6 训练没有获准启动。

![Role-token V1.1 / V1.3 阶段总结](docs/images/role_token_v13_summary.png)

图中是程序化数据上的 role-token 分层生成结果。它展示了这条路线的真实优点和限制：结构比旧体素路线更丰富，但复杂部件仍经常不能可靠连接到主体。

[查看完整视觉时间线：64³ voxel、UNet 与 role-token 各阶段对比](docs/VISUAL_GALLERY.md)

## 结论先行

这批实验最重要的结论不是“某个扩散模型成功了”，而是以下几条：

1. 数据质量和表示方式是第一瓶颈。主 64³ 数据集中空气占比中位数达到 `0.9936485`；100 个样本审计中 62 个被启发式规则判为异常候选。
2. 重建损失、验证 NLL 和单一结构分数都不能代表生成质量。MLP 条件先验的验证 NLL 优于线性条件先验，但实际样本更差；高分规则模型也主要学会了生成稳定盒体。
3. 候选池、重排和修复能显著提高稳定性，却不能替代生成模型。它们减少碎片和孔洞时，常同时抹掉轮廓复杂度。
4. 分层 role-token / MaskGIT 路线是最有价值的模型方向。它能生成明显更丰富的非盒状结构，但“有复杂度”和“复杂部件连接到主体”仍未同时解决。
5. 几何、材质和建造动作应该分层处理。旧路线的材质交集准确率只有约 `0.0553`；后续最可信的成果仍以二值 occupancy 或诊断色为主。
6. 许可与人工评价必须进入门禁。后期流程把来源许可、去重、稳定性、盲评和训练发布保护做成了可执行代码，而不是靠主观宣布成功。

完整复盘见：

- [实验时间线与路线判定](docs/EXPERIMENT_HISTORY.md)
- [成功、失败与可复用经验](docs/LESSONS_LEARNED.md)
- [可复现范围与缺失资产](docs/REPRODUCIBILITY.md)
- [实验视觉图库](docs/VISUAL_GALLERY.md)

## 主要实验路线

| 阶段 | 路线 | 得到的结果 | 最终判定 |
|---|---|---|---|
| 32³ 基线 | factorized occupancy + geometry refiner + material refiner | 几何 test IoU 约 `0.3786` | 可作重建基线，生成质量不足 |
| 64³ 生成 | layout / footprint / MaskGIT / Transformer prior + 多候选重排 | 能生成庭院、塔楼和壳体雏形 | 仍偏实体盒块，材质未解决 |
| 修复路线 | 3D UNet / role-aware refiner / hole repair | 孔洞和碎片减少 | 提升太小且更趋保守，退出主线 |
| 分层 token | 8³ role-token prior -> 16³ refiner -> 64³ 确定性展开 | 非盒状复杂度显著提升 | 最有潜力，但连接性不稳定 |
| P5 分层基线 | planner + refiner + schematic export + 结构门禁 | 小规模真实数据 smoke 通过 | 评估集过小，正式门禁未过 |
| P5-H / HR | 许可、去重、稳定性、多维指标、盲评 | 自动子门禁最终通过 | 人工偏好证据缺失，整体失败 |
| P6 预研 | 结构 -> 宏动作 -> token -> 精确 replay | 确定性数据链就绪 | 只完成预研，训练被发布保护阻止 |

## 仓库结构

```text
mc_preprocess/   历史数据导入、体素化、训练、采样、修复、选择和渲染代码
data/            后期统一样本 schema、adapter 和 manifest 管线
structure/       确定性建筑结构指标与综合评分
models/          P5 planner/refiner 与小型学习模型
pipeline/        planner -> refiner -> schematic 的端到端导出
actions/         P6 宏动作 schema、执行器、压缩和 token 化
cli/             审计、训练 smoke、门禁、盲评和发布保护命令
tests/           统一数据、结构指标、盲评和 P6 数据链测试
reports/         精简后的验收记录和指标证据
docs/            数据格式、实验复盘和可复现说明
fabric_litai_mod Minecraft Fabric 端接入原型
litai_service/   CPU 生成服务原型（不含发布权重）
```

根目录保留了一批按日期命名的旧实验脚本。它们是历史运行配方，不代表推荐的统一接口；路径参数大多来自当时的远程训练环境。

## 快速验证

推荐 Python 3.10 或 3.11。完整测试会导入 PyTorch：

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,train]"
python -m pytest -q
```

无需训练权重即可运行确定性的 planner -> refiner -> `.schem` 导出：

```bash
python -m cli.generate --out runs/demo --seed 20260622
```

运行规则基线与损坏对照：

```bash
python -m cli.p5_smoke --out runs/p5_smoke.json
```

历史训练命令、数据要求和缺失的 checkpoint 说明见 [可复现说明](docs/REPRODUCIBILITY.md)。

## 数据与发布边界

本仓库**不包含**原始社区 schematic 数据、未验证许可的 manifest、训练 checkpoint、大型远程产物或迁移归档。原因有三点：

- 大部分原始样本没有可验证的再分发许可；早期许可账本中 774 条记录只有 2 条标为 verified。
- 本地迁移包和远程产物合计约 9GB，且包含大量重复 checkpoint、中间候选和缓存。
- 当前代码中的绝对路径只是历史记录，不能替代数据说明和版本化发布。

后期 `p5hr_verified_v1` 使用自有程序化建筑和许可明确的几何，通过了规模、精确去重和近重复扫描；但对应全量数据与 checkpoint 未完整同步到当前工作区，所以没有在这里伪造一个“可一键复训”的发布包。

## 许可证与使用声明

这是失败中产生了可复用工具和经验的研究归档，不是生产可用的 Minecraft 建筑生成器，也不是经过人工验收的模型发布。

本仓库代码及由项目自行生成的文档、图表采用 [MIT License](LICENSE)。第三方数据、Minecraft 本身、外部项目名称和未随仓库发布的训练素材仍分别属于其权利人；MIT 许可证不替这些内容授予额外权利。
