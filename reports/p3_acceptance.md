# P3 数据扩充适配器验收记录

- 日期：2026-06-20
- 执行位置：远程 CPU 主机 `<CPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_codex_p0_20260620`

## 产物

- `data/adapters/base.py`
- `data/adapters/minecraft.py`
- `data/adapters/procedural.py`
- `data/adapters/mesh.py`
- `data/adapters/osm.py`
- `cli/adapt.py`
- `tests/test_adapters.py`
- `reports/license_ledger.csv`

## 测试

命令：

```bash
python3 -m pytest tests/test_audit_metrics.py tests/test_prepare_manifest.py tests/test_adapters.py -q
```

结果：

```text
11 passed in 0.13s
```

## 真实 Minecraft Adapter Smoke

命令：

```bash
python3 -m cli.adapt \
  --adapter minecraft \
  --dataset /home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1 \
  --out manifests \
  --version p3_minecraft_adapter_smoke \
  --limit 80 \
  --seed 20260620 \
  --allow-unverified-license \
  --license-ledger reports/license_ledger.csv
```

结果：

```text
adapter: minecraft_patch_export
samples: 19
rejected: 61
content_hash: 937ae024537ca7d2f9c4f1b0622bc9f527551e38657166ca8446a1582f9a15f7
license_ledger rows: 774
license statuses: verified, unverified
```

说明：`procedural`、`mesh`、`osm` adapter 当前是显式占位，不会把未实现或许可不明来源误接入正式训练。后续扩展必须先补转换流水线和许可信息。

## P3 门禁结论

P3 最小门禁通过：

- Minecraft adapter 产物通过 P2 schema 与 P1 结构启发式过滤。
- `reports/license_ledger.csv` 已生成。
- 未许可/未知许可数据在账本中标记为 `unverified`，正式训练默认不得使用。
