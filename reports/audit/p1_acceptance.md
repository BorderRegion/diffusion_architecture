# P1 审计 CLI 验收记录

- 日期：2026-06-20
- 执行位置：远程 CPU 主机 `<CPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_codex_p0_20260620`

## 产物

- `cli/audit.py`
- `cli/__init__.py`
- `tests/test_audit_metrics.py`
- `configs/example_audit.yaml`

## 测试命令

```bash
python3 -m pytest tests/test_audit_metrics.py -q
```

结果：

```text
5 passed in 0.13s
```

远程 pytest 输出了 `pytest_asyncio` 配置弃用警告，与本次审计测试无关。

## 真实数据端到端

数据集：

```text
/home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1
```

同 seed 复现命令：

```bash
python3 -m cli.audit --dataset /home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1 --out reports/audit_p1_run1 --samples 40 --seed 20260620 --no-images
python3 -m cli.audit --dataset /home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1 --out reports/audit_p1_run2 --samples 40 --seed 20260620 --no-images
```

结果：

```text
run1 stable_hash c66a18de6692e2c1aaf101692b702424bf80fb72d791c6f0c7d19ade51551370
run2 stable_hash c66a18de6692e2c1aaf101692b702424bf80fb72d791c6f0c7d19ade51551370
hash_equal True
sample_count 40
normal 14
abnormal 26
```

带图端到端命令：

```bash
python3 -m cli.audit --dataset /home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1 --out reports/audit_p1_images --samples 12 --seed 20260620 --image-scale 2
```

结果：

```text
sample_count 12
normal 5
abnormal 7
stable_hash 23e55ddedea83ed533af8b84a265727e257e29a3a52e4b269857de6f28067e44
PNG count 12
```

## P1 门禁结论

P1 通过：

- `audit` CLI 在真实数据上端到端跑通。
- 单测通过。
- 同 seed 两次运行稳定字段 hash 一致。
- 可视化输出已验证生成。
