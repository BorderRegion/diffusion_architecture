# P5 真实样本 Planner 训练状态

- 日期：2026-06-20
- 执行位置：GPU 主机 `<GPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_p5_20260620`

## 产物

- `models/planner/tiny_vae.py`
- `cli/p5_train_real_planner.py`
- `reports/p5_real_planner_eval.json`

## 训练命令

```bash
python3 -m cli.p5_train_real_planner \
  --manifest manifests/p5_real_refiner_v1/manifest.json \
  --out reports/p5_real_planner_eval.json \
  --steps 160 \
  --batch-size 8 \
  --seed 20260621
```

## 结果

```text
device: cuda
train_samples: 70
eval_samples: 6
mean pred score: 0.8411877294901916
mean random score: 0.37544061666130557
mean target score: 0.7763292544647701
passed_smoke: true
```

## 判断

真实低分 planner smoke 通过：16³ tiny VAE planner 的上采样结构分明显高于随机 coarse baseline。

与 `reports/p5_real_refiner_status.md` 合并看，P5 的小规模真实数据 smoke 已具备：

- 低分 planner：真实样本 16³ scaffold 学习 smoke。
- 高分 refiner：真实样本损坏/修复细化 smoke。
- P4 结构分对照：planner 高于随机，refiner 高于损坏输入。

限制：

- 评估集只有 6 个 test 样本。
- 仍未接仓库历史生成模型作为 baseline。
- 当前 planner 与 refiner 还不是一个端到端生成流水线。

因此本记录建议将 P5 标记为“小规模真实 smoke 通过”，但在进入 P6 前最好扩大评估集并接入现有生成模型 baseline。
