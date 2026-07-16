# P2 统一数据系统验收记录

- 日期：2026-06-20
- 执行位置：远程 CPU 主机 `<CPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_codex_p0_20260620`

## 产物

- `data/schema.py`
- `data/pipeline/prepare_manifest.py`
- `cli/prepare.py`
- `docs/DATA_FORMAT.md`
- `tests/test_prepare_manifest.py`
- `manifests/p2_real_smoke_a/manifest.json`（远程真实数据 smoke）

## 单测

命令：

```bash
python3 -m pytest tests/test_audit_metrics.py tests/test_prepare_manifest.py -q
```

结果：

```text
8 passed in 0.12s
```

`tests/test_prepare_manifest.py` 覆盖：

- 统一 manifest schema 校验。
- 原始 `block_ids` 保留。
- `semantic_ids` 生成。
- 植入脏样本 `transport ship` 被过滤。
- 同输入同配置重复生成 `content_hash` 一致。
- 不同输出 version 对同一输入内容 hash 仍一致。
- 按 source group split 确定性。

## 真实数据 Smoke

数据集：

```text
/home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1
```

命令：

```bash
python3 -m cli.prepare --dataset /home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1 --out manifests --version p2_real_smoke_a --limit 80 --seed 20260620 --allow-unverified-license
python3 -m cli.prepare --dataset /home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1 --out manifests --version p2_real_smoke_b --limit 80 --seed 20260620 --allow-unverified-license
```

结果：

```text
content_hash: 937ae024537ca7d2f9c4f1b0622bc9f527551e38657166ca8446a1582f9a15f7
hash_equal: True
samples: 19
rejected: 61
splits: train 14 / val 3 / test 2
source_group_leaks: 0
sample.npz files: 19
preview PNG files: 76
```

说明：真实数据 smoke 使用了 `--allow-unverified-license`，目的是验证 pipeline 结构。正式训练集仍按 P0 风险表要求，不允许 unknown/missing license 进入正式训练集。

## P2 门禁结论

P2 最小门禁通过：

- 同输入两次 manifest `content_hash` 一致。
- 植入脏样本被过滤。
- 按 source group 划分无泄漏。
- 所有产出样本通过 schema 校验。
- 单测通过。

后续 P3 需要把当前 patch export 入口拆成 adapter，并建立许可账本。
