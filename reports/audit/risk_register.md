# P0 风险登记表

| ID | 风险描述 | 类别 | 证据 | 影响 | 缓解措施 | 状态 |
|----|----------|------|------|------|----------|------|
| R1 | 64³ patch 空气占比极高 | 数据/表示 | 主数据集全量 `air_ratio` p50=0.9936485；100 样本 p50=0.9915924 | 模型偏向生成空气或稀疏碎片，loss 下降不代表建筑完整 | P5 前采用分层/因子化表示；P1/P4 把 occupancy 与结构指标分开报告；训练中使用非空气/结构加权但不以 loss 作为门禁 | 待处理 |
| R2 | 建筑训练集中混入非建筑题材 | 数据 | 抽样异常含标题 `republic low altitude assault transport`，但 labels 仍为 building | 学到车辆/飞行器/雕塑等形态，破坏建筑先验 | P1 增加标题/来源/材质关键词审计；P2 清洗时按来源与文本规则过滤；保留异常清单人工复核 | 待处理 |
| R3 | 地形、植被、底座材料混入 | 数据 | 抽样异常 `terrain_heavy` 18 个、`vegetation_heavy` 4 个；全量 license/source 混杂 | 模型把地形/树木当作建筑结构，生成脏样本 | P2 主体提取和地形移除；P4 指标加入 terrain/vegetation/主体连接约束 | 待处理 |
| R4 | 弱屋顶、悬空、孤立块未被当前导出门禁充分捕获 | 数据/采样 | 100 样本异常：`weak_roof_proxy` 25、`high_unsupported` 18、`isolated_blocks` 33；但导出验证 `passed` | 后续模型会复制缺顶/悬空/碎片模式，P5/P6 难达标 | P1 固化连通/悬空/屋顶启发式；P4 实现确定性结构验证器作为统一裁判 | 待处理 |
| R5 | 许可信息缺失或 unknown | 许可 | 主数据集 license groups：missing 24,863 / unknown 4,045 / MIT 1,092 | 后续正式训练集和发布存在许可风险 | P3 前建立 `reports/license_ledger.csv`；许可不明确数据不得进入正式训练集，只可用于内部探索并标记 | 待处理 |
| R6 | 统一 schema 缺失 | 表示/工程 | 现有 patch 有 coords/block_ids/palette/manifest，但没有统一 `semantic/support/actions/previews` 字段 | P5 分层规划、P6 宏动作、P7 修复数据难复用 | P2 定义 `data/schema.py` 与 `docs/DATA_FORMAT.md`，原始方块 ID 不丢失，semantic/support/actions 分阶段填充 | 待处理 |
| R7 | 依赖环境不统一 | 工程 | 项目根未发现统一 Python 依赖文件；远程 CPU 缺 `torch/h5py/nbtlib` | smoke/training/解析任务在不同机器可重复性差 | P1/P2 增加最小依赖文档；训练类任务转 GPU 主机或安装隔离环境；CPU 审计保持 numpy/PIL 可运行 | 待处理 |
| R8 | 远程 CPU 主机磁盘紧张 | 工程 | `/` 251G 中已用 243G，仅约 8GB 可用 | 大规模导出/可视化/临时文件可能失败 | 优先复用已有数据；输出小型报告；必要时清理旧临时目录前先记录；GPU/训练产物放指定 GPU 主机 | 监控中 |
| R9 | 现有模型评估可能过度依赖 loss/重建指标 | 采样/工程 | 训练入口主要使用 CE/BCE/Dice/重建类损失；任务 DoD 要求结构指标超过基线 | loss 改善但结构不改善，导致错误推进阶段 | P4 前不以 loss 作为通过标准；P1/P4 先提供确定性结构指标，P5 后所有模型用结构分门禁 | 待处理 |
| R10 | split hash 无泄漏但来源级/系列级泄漏仍未完全证明 | 数据 | 全量 sample_id/split_key/occupancy_hash/block_hash 跨 split 为 0；但来源系列、同网站变体、增强来源关系需要更强 manifest | 验证/测试可能高估泛化 | P2 按来源分组切分，记录 augmentation_source 和 source_export，使用近重复检测复核 | 待处理 |
| R-P5-1 | 真实 test 仅 6 例，统计无效 | 数据 | `p5_real_refiner_v1` test=6 | P5 结论不稳，不能作为强门禁 | T1 扩容至默认 test>=50、train>=300、val>=50 | 处理中 |
| R-P5-2 | P5 仍非完整端到端，未验证分块接缝 | 工程 | planner/refiner 是独立 smoke；无 seam 指标 | 可能出现断墙断顶或导出不一致 | T2/T3 实现 `cli/generate`、round-trip、tiling seam 测试 | 处理中 |
| R-P5-3 | 无仓库历史生成模型 baseline | 评估 | 当前只对比随机/程序化损坏 baseline | “超过基线”门禁无法严格判定 | T4 复活仓库模型或记录原因并回退 3D U-Net/程序化基线 | 处理中 |
| R-P5-4 | license 未解，依赖 allow-unverified | 许可 | 真实 smoke 使用 `--allow-unverified-license`；账本大量 unverified | 不能作为正式训练/正式放行依据 | T5 三分类 license，正式默认 verified-only | 处理中 |
| R-P5-5 | 高 air_ratio 致清洁样本稀缺 | 数据/表示 | P0 全量 air_ratio p50=0.9936；100 样本 62 异常候选 | T1 扩容可能留存率低 | 用 P4 score 校准筛选，修主体提取/裁剪，安全增强后重验 | 处理中 |
| R-ENV-1 | CPU 主机磁盘紧张 | 工程 | CPU 主机约 8GB 可用 | 大 manifest/可视化/临时数据可能失败 | 重体素与 checkpoint 放 GPU，CPU 只放 manifest/report，按需清理 | 监控 |
