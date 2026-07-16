# P5 真实样本 Refiner 训练状态

- 日期：2026-06-20
- 执行位置：GPU 主机 `<GPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_p5_20260620`

## 数据

CPU 主机生成真实 manifest：

```text
manifests/p5_real_refiner_v1/manifest.json
samples: 88
rejected: 232
splits: train 70 / val 12 / test 6
content_hash: e0a53520ab27e7a8f0d53b7304851be0cb0389778746a025d864a52ad3e3ad4e
```

该 manifest 由 P3 Minecraft adapter 生成，使用 P2 schema。同步到 GPU 主机后训练。

## 训练命令

```bash
python3 -m cli.p5_train_real_refiner \
  --manifest manifests/p5_real_refiner_v1/manifest.json \
  --out reports/p5_real_refiner_eval.json \
  --steps 120 \
  --batch-size 4 \
  --seed 20260621
```

## 结果

```text
device: cuda
train_samples: 70
eval_samples: 6
mean damaged score: 0.5739022199877444
mean pred score: 0.809445295023732
mean target score: 0.7763292544647701
mean improvement: 0.2355430750359876
passed_smoke: true
```

## 判断

真实样本 tiny refiner smoke 通过：模型输出在 P4 结构分上明显高于损坏输入，并超过该小评估集目标均分。

P5 完整门禁仍需补齐：

- 低分语义 planner 仍是规则 planner，还不是学习模型。
- 评估集只有 6 个 test 样本，仍是 smoke 规模。
- 尚未对比仓库已有生成模型输出。

因此可以认为 P5 的“高分结构细化器 smoke”达标，但不能进入 P6。下一步应训练真实低分 planner，并扩大真实留出集评估。
