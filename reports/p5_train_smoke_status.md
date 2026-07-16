# P5 学习型 Smoke 状态记录

- 日期：2026-06-20
- 执行位置：GPU 主机 `<GPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_p5_20260620`

## GPU 环境

- GPU：Tesla V100-SXM2-32GB
- Python：3.8.10
- 已安装：`numpy==1.24.4`
- 已安装：`torch==2.0.1+cu118`
- CUDA 验证：`torch.cuda.is_available() == True`

## 产物

- `models/refiner/tiny_refiner.py`
- `cli/p5_train_smoke.py`
- `tests/test_p5_train_smoke.py`
- `reports/p5_train_smoke_gpuhost.json`

## Smoke 命令

```bash
python3 -m cli.p5_train_smoke \
  --out reports/p5_train_smoke_gpuhost.json \
  --steps 80 \
  --seed 20260620 \
  --batch-size 8
```

结果：

```text
device: cuda
mean damaged score: 0.5582711951315775
mean pred score: 0.9291414211240326
mean target score: 0.927411900646901
mean improvement: 0.3708702259924551
passed_smoke: true
```

## 状态判断

P5 学习型 smoke 已通过：极小 3D refiner 在程序化损坏/修复任务上显著提升 P4 结构分。

P5 正式门禁仍未完全通过：

- 当前训练数据是程序化规则样本，不是 P2/P3 真实留出集。
- 还没有训练真正的低分语义 planner。
- 还没有在真实留出集上证明结构总分显著高于现有生成基线。

因此不能进入 P6。下一步必须把 P5 训练接到 P2/P3 manifest，并输出真实留出集对照评估表。
