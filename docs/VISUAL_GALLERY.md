# 实验视觉时间线

这里收录的是项目自身生成的模型输出、诊断渲染和阶段总结图，不包含原始社区 schematic 样本。图片中的高度色、role palette 和确定性材质主要用于诊断，不能理解为模型已经学会真实 Minecraft 材质搭配。

大图采用原始分辨率保留，便于放大检查孔洞、碎片、轮廓和多视图一致性。

## 1. 早期 64³ continuous prior + mixed-pool

![64³ mixed-pool 生成结果](images/voxel64_mixed_pool_contact_sheet.png)

这是二值 occupancy 路线的高分辨率等距视图。多 seed 候选池和重排确实找到了庭院、塔楼和开口，但大量输出仍接近单一实体盒块，并存在孔洞和边缘碎片。颜色只表示高度与光照。

## 2. UNet / repair 路线阶段总览

![UNet pipeline 阶段总览](images/unet_pipeline_summary.png)

V1、16k mixed 与 final-safe 的对比。selector 和 unsafe repair 让输出更稳定，non-box 与 tower 指标只有小幅提升，说明这条路线逐渐变成保守的安全修复器。

![UNet V2 与 V3 对比](images/unet_v3_summary.png)

V3 把 unsafe 和 facade-hole 指标压到 0，但 non-box 仅从约 `0.3203` 提高到 `0.3215`。这是停止继续堆叠 UNet/refiner 微调、转向 role-token 的直接视觉证据。

## 3. Role-token V1.1 anchor-clean

![Role-token V1.1 contact sheet](images/role_token_v11_contact_sheet.png)

V1.1 是最平衡的 role-token 基线。相较原始 V1，它把平均组件数从约 `12.65` 降到 `4.50`，同时保住约 `0.454` 的 non-box 和 `0.606` 的 tower score。图中仍可见少量孤立 token 和不稳定附属体。

## 4. Role-token V1.2 hard support

![Role-token V1.2 阶段总结](images/role_token_v12_summary.png)

V1.2 是重要负结果：hard coarse-pool 能让孔洞接近 0、LCR 达到约 `0.982`，但也把 non-box 压到约 `0.429`、tower 压到约 `0.450`。安全性上升的代价是建筑再次变得保守。

## 5. Role-token V1.3 soft support

![Role-token V1.3 contact sheet](images/role_token_v13_contact_sheet.png)

V1.3 soft-support 尝试保留更多复杂部件。anchor-clean 版本达到约 `0.473` non-box、`4.69` components 和 `0.974` LCR：比 V1.2 丰富，但连接性、tower score 和整体可读性仍没有全面超过 V1.1。

![Role-token V1.3 阶段总结](images/role_token_v13_summary.png)

最终 selector sweep 找到 component count `3.77`、non-box `0.4605` 的严格门槛点，但视觉上仍不是无争议的新最佳。项目最后把下一方向定为 connectivity-aware MaskGIT，而不是继续调支撑/selector 参数。

## 视觉结论

这些图共同展示了项目的核心矛盾：

- 旧 occupancy/UNet 路线容易得到连通、封闭但盒状的体块；
- role-token 路线能产生更有趣的轮廓和附属体；
- 后处理越强，碎片越少，但复杂度也越容易被删除；
- 剩余问题不是“生成复杂结构”，而是“让复杂结构可靠连接并成为可读建筑”。
