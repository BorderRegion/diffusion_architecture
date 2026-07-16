# 实验时间线与路线判定

本文从现有代码、运行脚本、指标 JSON、阶段报告和迁移记录中还原项目实际走过的路线。它不是按“成功故事”重写历史：没有达到目标的尝试会保留原结论。

## 0. 项目究竟尝试了什么

仓库名强调 diffusion，但项目并不是单一、稳定定义的 3D diffusion 实现。实验先后包含：

- 稠密 3D autoencoder / VQ-VAE 与 latent Transformer；
- factorized occupancy / material、coarse prior 和 cell refiner；
- footprint、layout、edge、bit-count、结构统计条件先验；
- MaskGIT 式 masked-token 迭代生成和 coarse-to-fine refiner；
- 3D UNet 修复、合成破坏恢复和确定性后处理；
- role/scaffold token 的分层建筑生成；
- 后期 planner/refiner、结构门禁、盲评和宏动作 Transformer 预研。

所以更准确的目标是：探索如何用生成模型在 3D Minecraft 方块空间中生成建筑，而不是证明某一种扩散架构已经有效。

## 1. 数据导入与 32³ factorized 基线

最早可保留的成功是数据工程，而不是生成质量。`mc_preprocess/` 支持 TFRecord、legacy schematic、Sponge schem、NBT、CraftAssist、GrabCraft、Text2MC H5、CityJSON 和 mesh voxel 等入口，并统一保存稀疏坐标、方块 ID 和 palette。

2026-05-27 冻结的 32³ factorized 路线为：

```text
f4 coarse occupancy prior
-> f4-to-f1 cell-pattern geometry refiner
-> material model conditioned on refined occupancy
```

关键指标：

| 指标 | 旧基线 | 冻结结果 |
|---|---:|---:|
| validation geometry IoU | 0.3625 | 0.3760 |
| test geometry IoU | 0.3672 | 0.3780（阈值 0.50）/ 0.3786（阈值 0.55） |
| test material accuracy on intersection | 0.0447 | 0.0553 |

判定：几何有可测的小幅提升，可以冻结为重建基线；材质仍非常弱。继续微调 T4 小模型的边际收益不如扩大并清洗数据。

证据：`BASELINE_FREEZE_2026-05-27.md`。

## 2. 64³ prior、MaskGIT 与解码实验

目标扩大到 64³ 后，项目在约 8,546 个高质量候选 patch 上尝试了离散结构条件、连续结构条件、MLP 条件、layout template、footprint、edge/bit-count、masked-token prior、去噪 refiner 和多种阈值/混合解码。

三个值得保留的判断：

1. **更低 NLL 不等于更好样本。** MLP continuous prior 的最好验证 NLL 为 `0.741773`，略优于线性 continuous prior 的 `0.743005`，但最终选择样本没有更好，因此没有晋升为主线。
2. **候选池与样本级选择是当时最大增益。** 保存随机/排序候选池，再跨 seed 合并和无重复选择，明显优于单次采样。它提升了结果，但本质是增加搜索预算，没有修复模型分布。
3. **二值结构仍偏向单一实体。** 当时的“最佳”结果会出现庭院、塔楼和壳体，但大量样本仍是块状实心体；`largest_component_ratio` 接近 1 并不意味着建筑合理。

这条路线最终输出只有 `0/1` occupancy。诊断色来自高度和光照，不是真实 Minecraft 材质。

证据：`EXPERIMENT_HANDOFF_2026-05-29.md` 与对应 `run_v100_*20260529.sh`。

## 3. 数据扩张、CityJSON 预训练与原生 Minecraft 微调

数据路线从小型原生集合扩展到：

- 112,487 个 CityJSON 64³ 结构预训练 patch；
- 40,000 个可选 CityJSON 增广 patch；
- 30,000 个高置信原生 Minecraft 微调 patch。

CityJSON 提供了大量连贯建筑体量，却也强化了现实世界矩形体块偏置。原生 Minecraft 数据数量和洁净度不足以稳定拉回塔楼、飞檐、桥、树屋和幻想建筑风格。

后续 connectivity cleanup 能把 component count 和 LCR 做得非常漂亮，但视觉仍表现为“连通的体素团块”。这直接促成了新的评估目标：分别衡量“不破”和“不无聊”。

证据：`NEXT_GOAL_CORE_OBJECTIVES_2026-05-31.md`、`CITYJSON_BUILDING_DATA_ROUTE_2026-05-29.md`。

## 4. VQ/VAE、latent masked 与结构修复

项目继续尝试更高分辨率 tokenizer、8³->16³ 分层 latent refiner、masked detail denoiser、style metrics conditioning、semantic conditioning，以及用程序化建筑训练的 3D UNet/role-aware repair。

有价值的结果：

- VQ/VAE 和 masked denoising 路线证明了 coarse-to-fine 表示可运行；
- 合成破坏训练的 refiner 能修复屋顶、墙面和孤立碎片；
- 新的孔洞、轮廓、塔楼、非盒状和 role entropy 指标暴露了旧综合分数的问题。

失败点：

- repair 很容易学成保守的闭合/填充器；
- 旧 UNet v3 相比基线的 non-box 仅从 `0.32026` 到 `0.32153`，tower 从 `0.60776` 到 `0.61494`；
- 指标变安全时，输出也更像规则盒体；
- 因此 UNet/refiner 被降级为 safety finalizer，不再作为主生成路线。

证据：`LATENT_PROCEDURAL_STYLE_ROUTE_2026-05-31.md`、`NEXT_GOAL_CORE_OBJECTIVES_2026-05-31.md`、`MIGRATION_HANDOFF_2026-06-03.md`。

## 5. Role-token 分层 Transformer

主线转为：

```text
80k 自有程序化 role-scaffold 数据
-> 8³ architectural role-token masked prior
-> 8³-to-16³ coarse-conditioned masked refiner
-> 约束采样 / anchor-clean / selector
-> 64³ 确定性 scaffold 与材质展开
```

role token 显式区分墙、屋顶、屋檐、悬挑、支撑和装饰，比纯 occupancy 更接近建筑语法。

| 版本 | LCR | components | non-box | tower | 结论 |
|---|---:|---:|---:|---:|---|
| V1 raw selected | 约 0.962 | 约 12.65 | 约 0.529 | - | 复杂但碎，证明方向没有塌缩 |
| V1.1 anchor-clean | 0.97722 | 4.50 | 0.45356 | 0.60642 | 最佳平衡基线 |
| V1.2 hard coarse-pool | 0.98217 | 5.19 | 0.42883 | 0.45033 | 安全但过度正则化 |
| V1.3 soft raw | 0.96129 | 9.21 | 0.53098 | 0.57826 | 保留复杂度但仍碎 |
| V1.3 soft anchor-clean | 0.97376 | 4.69 | 0.47305 | 0.54202 | 有进步，但非全面胜过 V1.1 |
| V1.3 strict selector | 0.97488 | 3.77 | 0.46054 | 0.51710 | 首次满足安全/复杂度数值门槛 |

最关键的剩余问题是 **attached complexity**：模型可以生成复杂形状，也可以生成干净形状，但无法稳定让复杂部件属于同一个可读建筑主体。继续调 selector 或支撑膨胀已经接近收益上限，下一步本应进入 connectivity-aware MaskGIT 采样或训练目标。

证据：`MIGRATION_HANDOFF_2026-06-03.md`。

## 6. 重新审计：为什么以前的好分数不可信

2026-06-20 的 P0 审计重新检查了主 30k 数据集：

| 指标 | 结果 |
|---|---:|
| patch 总数 | 30,000 |
| air ratio p50 | 0.9936485 |
| non-air p50 | 1,665 / 262,144 |
| missing/unknown license | 28,908 |
| 100 样本异常候选 | 62 |
| isolated blocks | 33 |
| weak roof proxy | 25 |
| high unsupported | 18 |
| terrain-heavy | 18 |

审计结论是：失败更可能由数据分布、表示和采样/解码共同造成，而不是模型容量不够。格式校验通过只证明文件能读，不能证明它是合格建筑训练样本。

随后 P1-P4 固化了可重复审计、统一 schema、数据 adapter、许可账本和确定性结构评分。这部分是仓库后期最可复用的工程成果。

证据：`reports/audit/audit_report.md`、`reports/p2_acceptance.md`、`reports/p3_acceptance.md`、`reports/p4_acceptance.md`。

## 7. P5 分层基线和真实数据 smoke

P5 把目标收敛为可测试的 planner -> refiner -> schematic：

- 规则分层 baseline 得分 `0.9283`，缺屋顶盒体 `0.8480`，随机碎片 `0.0837`；
- 程序化损坏/修复 tiny refiner 将均分从 `0.5583` 提高到 `0.9291`；
- 88 个真实样本上的 tiny refiner，6 个 test 样本均分从 `0.5739` 提高到 `0.8094`；
- tiny VAE planner 在同一 6 样本评估上得分 `0.8412`，随机 coarse baseline 为 `0.3754`。

这些 smoke 证明代码链路和学习能力存在，但评估集只有 6 个样本，无法证明生成系统泛化成功。

## 8. P5-H、P5-HR 与最终停止点

P5-H 把门禁扩大到 300/50/50、端到端导出、分块接缝、稳定性、强基线和许可。

初次结果：

- 数据规模、导出、接缝、50-seed 稳定性通过；
- 规则系统均分 `0.928862`，完整盒体基线 `0.919515`；领先只有 `0.009347`，低于要求的 `0.064689`；
- 400 个正式 split 样本全部为 unverified license；
- P5-H 整体 `FAIL`。

P5-HR 改用自有程序化 verified 数据，最终得到 375/62/63，精确重复和近重复均为 0；学习型 planner/refiner 的自动多维门禁通过，fidelity lead 为 `0.045759`。

但最终门禁仍要求成对盲评。当前有效覆盖为 `0/30`，所以：

```text
P5-HR overall: FAIL
P6 training release: FAIL
```

这不是工具缺失：盲包、多人投票聚合、严格导入、pair-majority 防偏置、dry-run 和发布保护都已实现。缺的是实际人工证据。

## 9. P6 宏动作预研

P6 在不启动训练的前提下，把建筑转换为可精确 replay 的宏动作：墙、楼板、屋顶、柱、开口、楼梯、细节、替换和移除。压缩后平均 token 长度从 `2415.30` 降至 `1701.13`，最大 `3899`，在 `max_length=4096` 下可全覆盖并精确还原。

该数据链是成功的工程预研，但 action Transformer 训练器只是带门禁的占位入口。P5-HR 未通过，因此没有开始 P6 模型训练。

## 最终判定

- **成功并值得保留：** 数据解析与统一格式、审计、确定性结构指标、候选池/选择工具、role-token 表示、端到端 schematic 导出、盲评与训练发布保护、宏动作精确 replay。
- **部分成功：** 32³ 重建、64³ 二值结构、合成/小样本修复、分层 role-token 生成。
- **没有成功：** 稳定的高质量 Minecraft 建筑生成、可靠材质生成、相对强基线的明确人工偏好优势、可发布的 P6 学习模型。
