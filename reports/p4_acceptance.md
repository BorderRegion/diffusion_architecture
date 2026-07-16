# P4 结构验证器验收记录

- 日期：2026-06-20
- 执行位置：远程 CPU 主机 `<CPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_codex_p0_20260620`

## 产物

- `structure/metrics/basic.py`
- `structure/score.py`
- `tests/test_structure_score.py`
- `reports/p4_structure_smoke.json`（远程真实样本 smoke）

## 指标

当前确定性指标：

- 最大连通组件占比 `largest_component_ratio`
- 地面连接率 `ground_connection_rate`
- 孤立块 `isolated_blocks`
- 悬空/无下方支撑比例 `unsupported_block_ratio`
- 浮空组件数 `floating_component_count`
- 每层楼板连续性 proxy `floor_continuity`
- 墙面连续性 proxy `wall_continuity`
- 屋顶覆盖率 `roof_coverage`
- 封闭空间比例 `enclosed_space_ratio`
- 异常碎片比例 `abnormal_fragment_ratio`

总评分为加权和，权重在 `structure/score.py` 的 `DEFAULT_WEIGHTS` 中归一化。

## 测试

命令：

```bash
python3 -m pytest tests/test_audit_metrics.py tests/test_prepare_manifest.py tests/test_adapters.py tests/test_structure_score.py -q
```

结果：

```text
14 passed in 0.25s
```

测试覆盖：

- 完好小房子高分。
- 缺顶、断墙、悬空破损版本低于完好房子。
- 同输入重复运行指标与 score 完全一致。
- 浮空孤立块被计入惩罚指标。

## 真实样本 Smoke

输入：`manifests/p3_minecraft_adapter_smoke/manifest.json` 前 10 个样本。

结果：

```text
p4_smoke_samples 10
scores [0.6858, 0.7964, 0.8588, 0.8672, 0.7838, 0.6742, 0.6959, 0.7444, 0.8536, 0.8861]
```

## P4 门禁结论

P4 最小门禁通过：

- 每个当前指标有单测或被 fixture 测试覆盖。
- 完好建筑高分，破损建筑低分。
- 同输入同分。
- 真实 P3 样本可端到端评分。

下一阶段 P5 涉及模型训练/生成。按当时的运行约束，训练和 GPU 压力转到 `<GPU_HOST>`。
