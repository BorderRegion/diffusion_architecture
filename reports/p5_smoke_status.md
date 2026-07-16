# P5 分层生成基线状态记录

- 日期：2026-06-20
- 执行位置：GPU 主机 `<GPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_p5_20260620`

## 已完成

新增：

- `baselines/procedural.py`
- `models/planner/rule_planner.py`
- `models/refiner/rule_refiner.py`
- `cli/p5_smoke.py`
- `tests/test_p5_smoke.py`

GPU 主机环境：

- GPU：Tesla V100-SXM2-32GB
- Python：3.8.10
- 初始缺少 `numpy` 与 `torch`
- 已安装轻量依赖：`numpy==1.24.4`
- 仍缺少：`torch`

## GPU 主机 Smoke

命令：

```bash
python3 -m cli.p5_smoke --out reports/p5_smoke_gpuhost.json
```

结果：

```text
layered_rule: 0.9282979645294389
missing_roof_box: 0.8479997390396659
random_fragment: 0.08373508960286336
passed_smoke: true
```

解释：

- `layered_rule` 是低分语义 box planner + 高分体素 refiner 的确定性分层 smoke。
- `missing_roof_box` 和 `random_fragment` 是对照基线。
- 该结果证明 P4 评分与 P5 对照评估框架已打通。

## 未完成门禁

P5 正式门禁尚未通过。原因：

- GPU 主机没有 PyTorch，学习型 planner/refiner 训练尚未执行。
- 当前 `layered_rule` 是规则 baseline，不是训练模型。
- 尚未在留出集上证明学习型结构分显著高于 baseline。

下一步：

1. 在 GPU 主机安装匹配 CUDA/V100 的 PyTorch 环境。
2. 用极小配置训练学习型 planner/refiner smoke。
3. 用 P4 score 对比规则/随机/缺顶 baseline 与学习模型。
