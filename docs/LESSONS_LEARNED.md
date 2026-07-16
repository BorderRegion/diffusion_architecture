# 成功、失败与可复用经验

## 真正成功的部分

### 1. 把“能读取”升级为“能审计”

仓库支持多种 Minecraft/建筑数据格式，并逐步增加 source group split、内容 hash、几何过滤、语义字段、许可账本、预览和异常原因。后期同 seed 重复准备 manifest 能得到相同 content hash，跨 split 的 source group 泄漏为 0。

这比单纯扩大数据量更重要。最早的 export validation 虽然 `error_count=0`，后来人工/启发式审计仍发现大量非建筑、地形、植被、孤立块、弱屋顶和悬空结构。

### 2. 建立了不依赖训练 loss 的结构门禁

`structure/` 固化了连通性、地面连接、孤立块、悬空块、浮空组件、楼板/墙连续性、屋顶覆盖、封闭空间和异常碎片等指标。fixture 能稳定区分完好、缺顶、断墙和随机碎片。

这些指标不等同于审美，但能阻止最明显的结构退化，也使后续 planner/refiner、接缝和宏动作流程有统一验收接口。

### 3. Role-token 比纯 occupancy 更接近建筑语法

纯 occupancy 对“墙、屋顶、支撑、装饰”一视同仁。role-token 路线把这些功能显式建模，在 8³->16³ 层级中产生了旧路线少见的塔楼、桥接、悬挑和复合轮廓。即使最终没有达标，这条表示路线仍比继续堆叠 UNet repair 更有研究价值。

### 4. 发布保护做对了

后期流程没有让“自动指标通过”直接等于发布：

- verified-only 数据门禁；
- exact / near duplicate 扫描；
- 多 seed 稳定性；
- fidelity、diversity、originality 多维评价；
- 盲评 key 与 reviewer 包隔离；
- 多 reviewer 聚合与 pair-majority 防过权；
- P6 release guard、preflight 和 blocked launcher。

最终项目仍显示 `FAIL`，说明门禁没有被结果压力绕过。

## 失败模式

### 1. 极端稀疏让模型优化了错误目标

64³ 网格有 262,144 个位置，而主数据的非空气块中位数只有 1,665。直接 BCE/CE、token NLL 或重建 loss 很容易通过预测空气和局部表面获得好看数值，却没有学会完整建筑。

改进方向：稀疏表示、对象中心裁剪、结构角色、层级 scaffold，以及对完整建筑而不是随机 patch 的采样策略。

### 2. Validation NLL 不能选生成模型

MLP continuous prior 的 NLL 略低于线性版本，样本却没有更好。类似问题在 anchor-loss 与 refiner 实验中反复出现：token 任务更容易，不代表最终 64³ 建筑更合理。

改进方向：固定可视化集、结构/创意双门禁、配对人工偏好，以及对同一 seed/条件的端到端评价。

### 3. 综合结构分数可被盒体“钻空子”

规则 planner/refiner 得分 `0.928862`，完整盒体基线也有 `0.919515`。高连通、高屋顶覆盖、低碎片天然偏爱封闭矩形，并不意味着有门窗、层次、立面和 Minecraft 风格。

改进方向：把安全和创意拆成独立维度，增加 silhouette complexity、height variation、overhang、role diversity 和人类偏好，避免再压成一个易被利用的总分。

### 4. 重排有效，但会掩盖模型问题

多候选、多 seed 和 selector 是 64³ 路线最大的实际提升。但这种提升来自更多采样和筛选，不是模型分布变好。候选池越大，越需要报告计算预算与未选择样本，否则结果不可比较。

改进方向：把 candidate count、seed count、选择目标和 rejection rate 作为正式指标；同时比较固定预算下的生成质量。

### 5. 后处理在“安全”和“无聊”之间交换

component cleanup、anchor-clean、hard support 和 hole repair 都能减少断裂/孔洞；它们也会删掉飞檐、桥接、侧翼和细节。V1.2 hard coarse-pool 几乎消除了孔洞，却把 non-box 和 tower 指标一起压低。

改进方向：让生成过程从主体向外生长，训练 bridge/contact 目标，或在 masked sampling 中推迟无支撑岛，而不是生成后统一删除。

### 6. “复杂”没有等于“连接的复杂”

role-token V1 raw 的 non-box 达到约 `0.529`，但平均 component count 约 `12.65`。V1.3 raw 也有 `0.531` / `9.21`。这说明复杂度本身已经学到，真正缺的是部件归属和结构接触。

改进方向：connectivity-aware MaskGIT、基于 coarse support 的生长顺序、接触面 loss、桥接 token 或显式图结构，而不是继续扩大 selector 网格。

### 7. 材质过早成为展示噪声

32³ 材质交集准确率只有约 `0.0553`。部分后期图像用高度色、诊断 palette 或确定性材质展开，看起来“有颜色”但不等于模型学会了 Minecraft 材质搭配。

改进方向：先固定几何门禁；材质作为独立条件生成/表面补全任务，报告真实 block-state accuracy、风格一致性和视觉盲评。

### 8. 数据许可不是最后补文档

P5-H 的 400 个正式样本全部来自 unverified license，导致整个门禁失败。后续切到自有程序化 verified 数据才解决 G6。这说明来源和授权必须在采集时写入 schema，不能训练完再追溯。

## 如果重新开始

更合理的最小路线是：

```text
自有或明确许可的完整建筑
-> 以建筑为中心的稀疏/层级表示
-> role/scaffold coarse generator
-> connectivity-aware detail generator
-> 独立 material surface model
-> 固定预算的自动多维评估
-> 成对盲评
-> 通过后再做宏动作模型
```

应尽早删除的工作：反复调整单一阈值、只看 validation NLL、用更大的候选池冒充模型提升、继续在同一保守 repair 路线上微调，以及在许可不明的数据上做正式门禁训练。
