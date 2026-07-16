# P0 仓库与数据审计报告

- 日期：2026-06-20
- 执行位置：远程 CPU 主机 `<CPU_HOST>`
- 远程工作目录：`/home/ubuntu/litai_codex_p0_20260620`
主审计数据集：`/home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1`

## 结论摘要

P0 门禁产物已生成：

- 统计：`reports/audit/stats.json`
- 多视图可视化：`reports/audit/visualizations/`，共 100 张 PNG，其中 `normal/` 38 张，`abnormal/` 62 张
- 原始仓库探针：`reports/audit/repo_probe_raw.md`
- 风险表：`reports/audit/risk_register.md`

失败根因初判：当前系统问题更可能来自 **数据分布、表示方式和采样/解码策略叠加**，而不是单纯模型容量不足。证据是主训练导出已经通过 shard/manifest 校验，但全量 manifest 的空气占比中位数达到 `0.9936485`，100 样本体检中位数达到 `0.9915924`；抽样异常候选中存在弱屋顶、悬空/无支撑、孤立块、地形/植被混入，以及非建筑题材进入建筑训练集的情况。现有模型入口也以 occupancy/material token、autoencoder/VQ-VAE、factorized refiner、masked/token Transformer prior 为主，训练损失多为 CE/BCE/Dice/重建类损失；这些过程指标不能直接约束墙、楼板、屋顶、入口可达性等结构目标。

## 仓库勘察

当前工作区不是一个独立 Git 根，`git rev-parse --show-toplevel` 指向 `C:/Users/Borde`，因此本次只把 `C:\Users\Borde\Desktop\litai` 视为项目根，避免把用户目录误作为仓库同步。远程审计时同步了代码与文档子集，排除了大包、缓存、历史 artifact。

主要目录：

| 路径 | 用途 |
|---|---|
| `mc_preprocess/` | 数据导入、清洗、patch 导出、验证、预览、结构评估、训练/采样脚本 |
| `litai_service/` | 服务端生成入口与模型配置，包含 `litai_service.py`、`cpu_torch_generator.py` |
| `fabric_litai_mod/` | Minecraft Fabric mod，Gradle 项目 |
| `remote_artifacts/` | 历史远程产物，本次未同步到远程审计目录 |
| `docs/`、`reports/` | 本轮任务书、进度与审计产物 |

入口定位：

| 类型 | 入口 |
|---|---|
| 数据导入 | `mc_preprocess/import_schematic_files.py`、`import_craftassist_houses.py`、`import_grabcraft_parquet.py`、`import_text2mc_h5.py`、`import_cityjson_buildings.py`、`import_mesh_voxels.py` |
| 数据导出/验证 | `mc_preprocess/export_patches.py`、`export_factorized_patches.py`、`validate_patches.py`、`validate_factorized_patches.py` |
| 数据审计/预览 | `mc_preprocess/audit_building_sources.py`、`quality.py`、`preview.py`、`preview_patches.py`、`evaluate_structure_quality.py`、`structure_metrics.py` |
| 训练 | `train_autoencoder.py`、`train_vqvae.py`、`train_latent_transformer.py`、`train_factorized_occupancy.py`、`train_factorized_masked_token_prior.py`、`train_factorized_*_refiner.py`、`train_role_*` |
| 采样/后处理 | `sample_factorized_*pipeline.py`、`sample_latent_transformer.py`、`repair_generated_structures.py`、`apply_*repair*`、`select_*` |
| smoke | `mc_preprocess/smoke_factorized_training.py` |

依赖与可运行性：

- 本地/远程项目根未发现统一 `requirements.txt`、`pyproject.toml` 或 `environment.yml`。
- Fabric mod 有 `fabric_litai_mod/build.gradle`、`settings.gradle`、`gradle.properties`。
- 远程 CPU 主机可用：Python 3.12.3、`numpy`、`PIL`、`matplotlib`、`yaml`。
- 远程 CPU 主机当前缺失：`torch`、`h5py`、`nbtlib`。因此 P0 可完成 npz/manifest 审计与可视化，但训练 smoke 需在后续补依赖或转 GPU 主机验证。
- 远程根分区剩余约 8GB，已避免复制大数据，仅复用 `/home/ubuntu/mc_build_data`。

## 数据格式与数据现状

主审计数据集是 64³ 原生 Minecraft patch export：

```text
/home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1
```

关键文件：

- `patch_manifest.jsonl`：每个 patch 的来源、split、hash、几何指标、材质比例、标题/URL/许可等。
- `shard_manifest.jsonl`：split shard 到 `.npz` 的范围。
- `global_palette.json`：全局方块 palette。
- `shards/<split>/*.npz`：每个 shard 内包含 `coords_i` 与 `block_ids_i`，表示 64³ 稀疏非空气方块。
- `reports/export_validation.json`：历史验证 `status=passed`、`error_count=0`。

全量 manifest 摘要：

| 指标 | 数值 |
|---|---:|
| patch 总数 | 30,000 |
| split | train 29,575 / val 248 / test 177 |
| 全局 `air_ratio` p50 | 0.9936485 |
| 全局 `air_ratio` p90 | 0.9966278 |
| 全局 `non_air` p50 | 1,665 |
| 全局 `non_air` p90 | 8,859 |
| 全局 `non_air` max | 40,554 |
| source leak | sample_id/split_key/occupancy_hash/block_hash 跨 split 计数均为 0 |
| license | MIT 1,092 / unknown 4,045 / missing 24,863 |

主要来源：

| source_format | 数量 |
|---|---:|
| `grabcraft_parquet` | 12,949 |
| `craftassist_house` | 8,743 |
| `structure_nbt` | 2,546 |
| `legacy_schematic` | 1,661 |
| `sponge_schem` | 1,629 |
| `litematic` | 1,099 |
| `text2mc_h5` | 736 |
| `litematica_schem` | 637 |

## 100 样本体检

审计命令在远程 CPU 主机执行：

```bash
python3 reports/audit/p0_dataset_audit.py \
  --dataset /home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1 \
  --out reports/audit \
  --samples 100 \
  --seed 20260620
```

样本 split 抽样包含 train/val/test。输出 100 张多视图图像，包含 top/front/side/x_slice/z_slice 与关键指标文本。

抽样统计：

| 指标 | p00 | p25 | p50 | p75 | p90 | p99/p100 |
|---|---:|---:|---:|---:|---:|---:|
| `air_ratio` | 0.9267 | 0.9797 | 0.9916 | 0.9954 | 0.9967 | 0.9970 |
| `non_air` | 792 | 1,193 | 2,204 | 5,325 | 10,465 | 19,203 |
| `largest_component_ratio` | 0.5830 | 0.9970 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `unsupported_block_ratio` | 0.0189 | 0.2014 | 0.2710 | 0.3327 | 0.3732 | 0.4609 |
| `roof_coverage_proxy` | 0.0010 | 0.1020 | 0.2686 | 0.6200 | 0.8563 | 1.0000 |

按启发式标注：

- 正常候选：38
- 异常候选：62

异常原因计数：

| 原因 | 数量 |
|---|---:|
| `isolated_blocks` | 33 |
| `weak_roof_proxy` | 25 |
| `high_unsupported` | 18 |
| `terrain_heavy` | 18 |
| `fragmented` | 12 |
| `vegetation_heavy` | 4 |

注意：P0 的 `unsupported_block_ratio` 和 `roof_coverage_proxy` 是快速启发式，不等价于最终 P4 结构验证器。它们已经足以定位风险，但阈值和指标定义必须在 P1/P4 固化。

## 定性观察

抽样图像与 manifest 联合显示：

- 大量样本是 64³ 大网格中的小建筑，空气类别极端占优。
- 部分样本主体完整但被平移到 patch 边缘或局部区域，直接建模完整 64³ 方块网格会浪费容量。
- 部分“building”标题/来源仍混入非建筑题材，例如 `republic low altitude assault transport`，说明文本/来源过滤仍有漏网。
- CraftAssist 小房子和部分 Kaggle/GrabCraft 样本存在地形、植被或底座材料比例过高。
- 现有 split 的 hash 泄漏检测良好，但按来源/许可/同系列建筑的语义泄漏还没有形成统一 manifest 约束。
- 现有数据保留了原始方块 ID/palette，但没有统一的 `semantic`、`support`、`actions` 字段，后续分层/宏动作训练会受阻。

## 模型现状盘点

当前模型与训练入口覆盖较多实验路径：

- 3D voxel autoencoder / VQ-VAE：`train_autoencoder.py`、`train_vqvae.py`。
- latent Transformer：`train_latent_transformer.py`、`sample_latent_transformer.py`。
- factorized occupancy/material：`train_factorized_occupancy.py`、`train_factorized_material.py`、`export_factorized_patches.py`。
- masked/token Transformer prior：`train_factorized_masked_token_prior.py`、`train_factorized_token_transformer_prior.py`。
- footprint/layout/role token/repair/refiner 系列：`train_factorized_footprint_prior.py`、`train_factorized_layout_*`、`train_role_*`、`train_structure_repair_model.py` 等。

输入/输出表示以以下形式为主：

- 64³ patch 的稀疏 `coords_i + block_ids_i`。
- factorized occupancy/surface/material shards。
- latent token grid 或 coarse/fine token。
- role/scaffold token 的后续实验表示。

损失函数以 `cross_entropy`、`binary_cross_entropy_with_logits`、Dice、token CE、重建/一致性/辅助 surface/fill loss 为主。现有代码中已有结构后处理和评估脚本，但缺少一个作为门禁裁判的统一、确定性结构验证器。

## 失败根因初判

排序如下：

1. **数据问题：高概率。** 空气占比极端高、许可缺失、地形/植被/非建筑混入、样本尺寸差异和边缘放置明显。即使 export validation 通过，也只能说明格式/manifest 合法，不等于结构质量满足生成目标。
2. **表示问题：高概率。** 直接或半直接生成 64³ occupancy/material 容易把容量花在空气和局部稀疏 patch 上；现有数据没有统一 semantic/support/action 表示，模型很难显式学习“地基-墙-楼板-屋顶-开口”的层次约束。
3. **采样/解码问题：中高概率。** 现有采样/后处理脚本很多，说明过去已经在用 rerank、repair、decode policy 补救结构问题。缺少确定性门禁会导致“loss 下降但结构仍碎”的问题反复出现。
4. **模型容量问题：中等或次要。** 当前仓库已有多种 Transformer、VQ、refiner、repair 模型。没有证据表明单纯增大模型会解决空气不平衡、非建筑污染和结构约束缺失。

## P0 门禁结论

P0 通过：

- 审计报告已完成。
- 100 张样本多视图已生成并抽查可读。
- `stats.json` 已记录全量 manifest 与抽样统计。
- 风险登记表已建立。
- 失败根因已有可检验初判：数据/表示/采样为主，容量不是第一优先。

下一步进入 P1：把 P0 一次性脚本固化为可重复 `audit` CLI，复用 `mc_preprocess` 的读取/验证/预览逻辑，补最小单测，并在真实数据上验证同种子可复现。
