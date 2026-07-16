# Latent Procedural Style Route - 2026-05-31

## What Was Built

This is the first working VQ/latent Transformer route for Minecraft-style creative structures.

Pipeline:

```text
20k procedural Minecraft-style dense 64^3 samples
-> VQ-VAE tokenizer/decoder fine-tune
-> export 8x8x8 latent token grids
-> style-conditioned latent Transformer prior
-> decode samples by style
-> structure-quality evaluation
```

Code changes:

- `mc_preprocess/dense_samples.py`
- `mc_preprocess/train_vqvae.py` supports `--samples-dir`
- `mc_preprocess/export_latents.py` supports `--samples-dir`
- `mc_preprocess/train_latent_transformer.py` supports `--condition-mode style`
- `mc_preprocess/sample_latent_transformer.py` supports `--style` and `--rank-mode creative`

Remote artifacts:

- procedural data: `/root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_20k_v1_20260531`
- VQ fine-tune: `/root/autodl-tmp/mc_build_data/v100/vqvae64_procedural_creative_ft_v1`
- latents: `/root/autodl-tmp/mc_build_data/v100/latents_procedural_creative_vq_ft_v1`
- prior: `/root/autodl-tmp/mc_build_data/v100/latent_prior_procedural_creative_style_v1`
- samples: `/root/autodl-tmp/mc_build_data/v100/generated_latent_procedural_creative_style_v1_20260531`
- creative-rank samples: `/root/autodl-tmp/mc_build_data/v100/generated_latent_procedural_creative_style_v1_creativerank_20260531`

Local reports:

- `remote_artifacts/v100/LATENT_PROCEDURAL_STYLE_V1_COMPARISON_20260531.md`
- `remote_artifacts/v100/LATENT_PROCEDURAL_STYLE_RANK_COMPARISON_20260531.md`

## Training Result

VQ-VAE procedural fine-tune:

- 20k procedural dense samples, split 18k/1k/1k
- resumed from `vqvae64_clean_ema256_v1/checkpoint_step_0005000.pt`
- 2000 steps
- validation non-air accuracy: about 0.832

Style-conditioned latent prior:

- 8x8x8 token grids
- 14.6M parameters
- 3000 steps
- validation token accuracy: about 0.644
- validation NLL: about 1.10

## Current Quality

Strengths:

- Wrong holes are largely gone in latent route samples.
- Outputs are connected and readable.
- Materials are no longer near-monochrome; typical material variety is about 5-8 materials/sample.
- Bridge, treehouse, and floating styles are visibly controllable.
- This route is much more Minecraft-like than CityJSON-only pretraining.

Weaknesses:

- House and tower styles are still too rounded/solid.
- The VQ decoder and training data average some details into smooth blobs.
- Creative reranking helps some styles but does not solve the averaged shape grammar.
- The dataset is only 20k; the target remains 80k-100k procedural/style structure samples.

## Next V2 Direction

V2 is now implemented in `mc_preprocess/generate_procedural_minecraft_buildings.py`.

Implemented data changes:

- Compound house footprints: L/T/cross/offset forms instead of mostly rectangular boxes.
- Minecraft-style details: porches, balconies, dormers, chimneys, roof trim, buttresses, attached towers.
- Stronger standalone tower grammar: side halls, small secondary towers, exterior stairs, balconies/caps.
- Richer castle/bridge/treehouse/floating-island forms.
- Floating buildings are now placed on the island instead of adding a low random house elsewhere.
- Generation now supports `--mp-chunksize` and `--progress-interval` so large sharded runs stream progress reliably.

Local smoke results:

- 300-sample all-style smoke:
  - accidental hole score: about 0.0043
  - largest component ratio: about 0.99998
  - component count: about 1.007
  - non-box score: about 0.276 before tower-specific strengthening
- 80-sample tower smoke after tower strengthening:
  - accidental hole score: about 0.0029
  - largest component ratio: 1.0
  - non-box score: about 0.263, up from about 0.134 in the first v2 smoke

Remote v2 run:

- data target: `/root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_20260531`
- count: 80,000
- workers: 64
- sharded output only, no full merged array
- a remote continuation script is queued at `/root/autodl-tmp/mc_build_data/v100/run_procedural_v2_train_pipeline.sh`
- after generation finishes, the script quality-gates the summary and then runs VQ fine-tune, latent export, style-conditioned latent prior v2, and per-style creative-rank sampling.

Next remaining V2 steps:

1. Complete a higher-resolution tokenizer experiment, because the 8x8x8 VQ grid still smooths Minecraft-scale details.
2. Add richer condition tags: roof type, footprint type, tower count, fantasy/floating/tree/bridge flags.
3. Keep creative rerank as selector support, not as the core fix.

## V2 Completion Result

Remote artifacts:

- data: `/root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_20260531`
- VQ: `/root/autodl-tmp/mc_build_data/v100/vqvae64_procedural_creative_80k_v2_ft_v1`
- hash-split latents: `/root/autodl-tmp/mc_build_data/v100/latents_procedural_creative_80k_v2_vq_ft_hashsplit_v2`
- hash-split prior: `/root/autodl-tmp/mc_build_data/v100/latent_prior_procedural_creative_80k_v2_style_hashsplit_v2`
- generated samples: `/root/autodl-tmp/mc_build_data/v100/generated_latent_procedural_creative_80k_v2_style_hashsplit_v2_20260531`

Local artifacts:

- `remote_artifacts/v100/procedural_minecraft_creative_80k_v2_20260531`
- `remote_artifacts/v100/vqvae64_procedural_creative_80k_v2_ft_v1`
- `remote_artifacts/v100/latent_prior_procedural_creative_80k_v2_style_hashsplit_v2`
- `remote_artifacts/v100/generated_latent_procedural_creative_80k_v2_style_hashsplit_v2_20260531`
- `remote_artifacts/v100/LATENT_PROCEDURAL_CREATIVE_80K_V2_HASHSPLIT_REPORT_20260531.md`

Final data metrics:

- count: 80,000
- accidental hole score: about 0.0043
- broken surface score: about 0.0029
- largest component ratio: about 0.99998
- non-box score: about 0.3025

Training metrics:

- VQ final validation non-air accuracy: about 0.7117
- style prior final hash-split validation token accuracy: about 0.6006
- style prior final hash-split validation NLL: about 1.2042

Generated sample read:

- wrong holes and broken disconnected pieces are largely gone in the latent route samples.
- bridge is the strongest style.
- castle/floating/treehouse are readable but still smoothed.
- house and tower remain too rounded/averaged, showing the current 8x8x8 VQ bottleneck.

## Higher-Resolution Tokenizer Result

A 16x16x16 VQ tokenizer path is now implemented and smoke-verified.

Implementation:

- `train_vqvae.py --latent-downsample 4` creates a 16^3 token grid.
- default `--latent-downsample 8` keeps old 8^3 checkpoints compatible.
- latent export now records the actual encoded shape.
- preview/eval/sample scripts load `latent_downsample` from checkpoints.
- dense procedural data can be evaluated and previewed directly with `--samples-dir`.
- VQ decoding supports `--air-logit-bias` for air/non-air calibration.

Remote artifacts:

- `/root/autodl-tmp/mc_build_data/v100/vqvae64_procedural_creative_80k_v2_ld4_probe_20260531_172702`
- `/root/autodl-tmp/mc_build_data/v100/vqvae64_procedural_creative_80k_v2_ld4_calibrated_v1_20260531`
- `/root/autodl-tmp/mc_build_data/v100/vqvae64_procedural_creative_80k_v2_ld4_calibrated_v1_eval_20260531`

Key metrics:

- first 16^3 probe at 800 steps reached validation non-air accuracy about 0.799, already above the old 8^3 v2 tokenizer's about 0.712 training-run validation value.
- on a fixed val512 comparison, first 16^3 probe had higher non-air recall but over-produced voxels, so raw occupancy IoU was only about 0.409.
- decode bias improved the first probe to about 0.542 IoU.
- calibrated 16^3 fine-tune reached validation non-air accuracy about 0.832.
- calibrated 16^3 with `air_logit_bias=3.0` reached val512 occupancy IoU about 0.638 with pred non-air ratio about 0.0269 vs target about 0.0238.

Read:

- 16^3 preserves more local structure and uses the codebook more fully.
- The remaining issue is occupancy calibration and local continuity, not just raw capacity.
- A direct 4096-token autoregressive prior is not the recommended next step.
- Recommended next step: hierarchical/masked route, either 8^3 coarse style prior plus 16^3 detail refiner, or a masked denoising latent model over 16^3 tokens.

## Hierarchical Detail Refiner Probe

Implemented:

- `train_latent_detail_refiner.py`: learns `8^3 coarse codes -> 16^3 fine codes`, paired by patch id.
- `apply_latent_detail_refiner.py`: applies the detail refiner to existing style-prior samples and decodes them through the calibrated 16^3 VQ.

Remote artifacts:

- fine latents: `/root/autodl-tmp/mc_build_data/v100/latents_procedural_creative_80k_v2_vq_ld4_calibrated_v1_20260531`
- refiner: `/root/autodl-tmp/mc_build_data/v100/latent_detail_refiner_8to16_style_probe_20260531`
- hierarchical samples: `/root/autodl-tmp/mc_build_data/v100/generated_latent_hier_8to16_probe_20260531`

Result:

- 1200-step probe reached validation token accuracy about 0.665.
- The chain runs end to end on generated 8^3 style-prior codes.
- Outputs are connected and show more fine-grid surface detail than raw 8^3 decoding.
- However, the deterministic refiner collapses toward repeated house/tower skins and can wash out coarse variation.

Conclusion:

- This proves the hierarchical direction is feasible and fast.
- It is not yet the final quality solution.
- Next version should be stochastic or masked-denoising rather than pure argmax upsampling, with an explicit coarse-consistency objective.

## Masked Detail Denoiser Result

A stochastic/masked 8^3-conditioned 16^3 detail route is now implemented and tested.

Implementation:

- `train_latent_masked_detail_refiner.py` trains a masked 3D denoiser over fine 16^3 VQ tokens.
- `apply_latent_masked_detail_refiner.py` iteratively fills masked 16^3 tokens from generated 8^3 coarse prior samples.
- The route keeps the efficient 8^3 style prior and avoids a direct 4096-token autoregressive Transformer.

Remote artifacts:

- model: `/root/autodl-tmp/mc_build_data/v100/latent_masked_detail_denoiser_8to16_style_probe_20260531`
- 2k probe outputs: `/root/autodl-tmp/mc_build_data/v100/generated_latent_masked_hier_8to16_probe_20260531`
- decode sweep: `/root/autodl-tmp/mc_build_data/v100/generated_latent_masked_hier_8to16_sweep_20260531`
- 10k outputs: `/root/autodl-tmp/mc_build_data/v100/generated_latent_masked_hier_8to16_10k_bias25_20260531`

Training:

- 15.5M parameters.
- 2000 steps: full-mask val token accuracy about 0.689, NLL about 0.881.
- 10000 steps: full-mask val token accuracy about 0.793, NLL about 0.547.
- GPU cost is low enough that longer or slightly wider versions are practical.

Final 10k generated metrics with `air_logit_bias=2.5`:

- house: accidental hole score about 0.0052, largest component ratio about 0.99996, non-box score about 0.162.
- tower: accidental hole score about 0.0033, largest component ratio about 0.99984, non-box score about 0.253.
- bridge: accidental hole score about 0.0023, largest component ratio about 0.99996, non-box score about 0.436.

Decode calibration result:

- `air_logit_bias=2.5` is safer for generated samples than 3.5.
- bias 3.5 often cuts too many voxels and creates visible facade holes.
- bias 2.5 increases fill slightly but greatly reduces accidental hole scores in house/bridge sweeps.

Read:

- masked detail denoising is better than deterministic argmax refinement for preserving variation and reducing repeated skins.
- it fixes much of the wrong-hole issue when paired with calibrated decode.
- it still does not make house/tower interesting enough. Those failures come from shape grammar, conditioning, and training target distribution.
- the next model change should expose richer conditions and semantic roles, not merely scale parameter count.

Recommended next version:

1. Add condition labels to procedural data and latents: footprint type, roof type, tower count, bridge span, opening/window intent, fantasy/floating flags.
2. Train masked denoiser with those conditions and with condition dropout, so sampling can steer shape without collapsing.
3. Add explicit facade/roof hole penalties or pseudo-repair targets for accidental holes, while preserving intended windows/openings.
4. Improve procedural targets before enlarging the model: harder-edged walls, deliberate negative space, balconies, arches, dormers, multi-wing houses, and non-rectangular roofs.

## Style-Metrics Coarse Conditioning Update

The first richer-conditioning pass is complete.

What changed:

- Existing coarse/fine latent manifests were enriched from the procedural metrics manifest.
- `style_metrics` conditioning now drives both the 16^3 masked detail denoiser and the 8^3 coarse latent prior.
- Sampling supports all 13 condition fields, so generation can ask for `non_box=complex`, `height_cv=strong`, `overhang=some/strong`, and `facade_hole=clean`.

Important artifacts:

- 8^3 `style_metrics` prior: `/root/autodl-tmp/mc_build_data/v100/latent_prior8_style_metrics_probe_20260531`
- 16^3 `style_metrics` detail denoiser: `/root/autodl-tmp/mc_build_data/v100/latent_masked_detail_denoiser_8to16_style_metrics_probe_20260531`
- selected display candidates: `/root/autodl-tmp/mc_build_data/v100/generated_pipeline_style_metrics_selected_20260531`

Result:

- Detail-only conditioning reduced holes but did not substantially change large shapes.
- Coarse-prior conditioning did change large silhouettes, confirming the bottleneck was upstream in the 8^3 shape prior.
- Current selected metrics versus old 10k route:
  - house non-box: about 0.162 -> 0.252; accidental hole: about 0.0052 -> 0.0020.
  - tower non-box: about 0.253 -> 0.295; accidental hole: about 0.0033 -> 0.0020.
  - bridge remains readable; selected bridge trades some non-box score for lower holes, about 0.427 non-box and 0.0020 accidental hole.

Read:

- This is a meaningful improvement, but not a finish line.
- The outputs are less broken and less boxy, but house/tower are still too smooth and generic.
- The next useful model work is not just bigger parameters. It is better coarse structure modeling plus semantic labels that describe Minecraft-specific architecture.

## 20k Prior and Gap-Aware Selection Update

The 8^3 `style_metrics` coarse prior was continued from 8k to 20k steps.

Training:

- checkpoint: `/root/autodl-tmp/mc_build_data/v100/latent_prior8_style_metrics_20k_20260531/checkpoint_last.pt`
- validation token NLL improved from about 1.072 at 8k to about 0.863 at 20k.
- validation token accuracy improved to about 0.695.

Pipeline:

- generated 64 selected coarse candidates per style from a 224-candidate creative-rank pool.
- decoded with the existing `style_metrics` masked detail denoiser.
- selected 12 final samples per style using continuity and non-box targets.
- rendered color diagnostic galleries and ran structure-quality comparison.

Fixes added during this pass:

- `sample_latent_transformer.py` creative pre-ranking now uses full `extra_structure_quality_metrics`; earlier 8k candidate pre-ranking accidentally treated `non_box_score` and related shape metrics as zero.
- `evaluate_structure_quality.py` now includes `local_surface_gap_score`, which catches 3D small surface gaps that 2D facade/roof projection hole metrics miss.
- `creative_structure_score` and coarse creative rank now penalize local surface gaps.

Key result:

- New selected 20k metrics:
  - house: largest component 1.0, projection accidental hole 0.0000, non-box about 0.327.
  - tower: largest component 1.0, projection accidental hole about 0.0015, non-box about 0.376.
  - bridge: largest component 1.0, projection accidental hole about 0.0016, non-box about 0.475.
- Gap-aware evaluation showed the raw selected outputs still had many small local surface gaps:
  - house about 0.345, tower about 0.371, bridge about 0.380.
- Conservative repair reduced those to:
  - house about 0.017, tower about 0.018, bridge about 0.013.

Current recommendation:

- For current generated outputs, use 20k selected + conservative repair as the default display/export route.
- Treat raw selected samples as model diagnostics, not final outputs.
- Do not call the project done: the current route improves continuity and shape complexity, but house/tower still lack Minecraft architectural semantics.
- Next model step should introduce semantic structure targets or a masked/diffusion-like coarse generator; simply scaling this AR prior is likely to improve stability more than style.

Additional gap-aware reselection result:

- A second selection pass optimized `local_surface_gap_score` directly on the existing 64-sample pools.
- It did not uniformly improve all styles:
  - house: gap fell, but non-box and facade quality worsened. Keep original 20k selected + repair.
  - tower: gap fell slightly, but non-box fell. Keep original 20k selected + repair.
  - bridge: gap-aware selection improved non-box to about 0.493, and repair kept local surface gap near 0.015. Use gap-aware selected + repair for bridge.

Best current output mix:

- house: original 20k selected + `repair_medium`.
- tower: original 20k selected + `repair_medium`.
- bridge: gap-aware selected + `repair_medium`.

## Semantic Condition Route

The next route is now implemented in code, but not yet trained end-to-end.

Why this matters:

- The 20k `style_metrics` route improved continuity and non-box metrics, but house/tower still lack semantic Minecraft parts.
- Procedural generation already creates useful parts such as gabled roofs, porches, balconies, dormers, chimneys, battlements, towers, bridge arches, treehouse supports, and floating islands.
- Before this update, those parts were only implicit in voxel geometry. The model could not condition on them directly.

Implemented:

- Procedural samples now emit semantic manifest fields:
  - `roof_type`, `footprint_type`, `bridge_span`
  - `has_porch`, `has_balcony`, `has_dormer`, `has_chimney`
  - `has_battlement`, `has_attached_tower`, `has_bridge_arch`
  - `has_floating_island`, `has_tree_support`, `has_external_stairs`
  - `room_count`, `wing_count`, `tower_count`, `dormer_count`
- Latent manifest enrichment passes those fields through for model training.
- New condition mode: `style_semantic`.
  - 13 existing `style_metrics` condition fields.
  - 13 new semantic fields.
  - Total 26 condition ids.
- Sampling and detail-refiner application scripts can now provide semantic conditions at inference time.

Verified:

- Local and remote compile checks passed.
- Local procedural smoke generated semantic manifests.
- Local latent-manifest enrichment copied semantic fields correctly.
- Remote smoke artifact:
  - `/root/autodl-tmp/mc_build_data/v100/procedural_semantic_smoke_20260531`
- Remote `style_semantic` mapping returned 26 condition specs and 26 ids.

Next concrete experiment:

```bash
# after regenerating/enriching procedural latent manifests with semantic fields
/root/miniconda3/bin/python -m mc_preprocess.train_latent_transformer \
  /root/autodl-tmp/mc_build_data/v100/latents_procedural_creative_80k_v2_vq_ft_hashsplit_v2_enriched_semantic_20260531 \
  --output-dir /root/autodl-tmp/mc_build_data/v100/latent_prior8_style_semantic_probe_20260531 \
  --condition-mode style_semantic \
  --steps 8000 \
  --batch-size 64 \
  --workers 12 \
  --cache-shards 16 \
  --d-model 256 \
  --layers 6 \
  --heads 8 \
  --amp
```

Sampling should then request explicit architectural semantics, for example:

```bash
--style house --roof-type gabled --footprint-type cross \
--porch present --balcony present --dormer present --chimney present \
--attached-tower present --non-box complex --height-cv varied \
--overhang some --facade-hole clean
```

This is the right model-only direction to try before simply scaling parameter count. It still depends on the procedural semantic distribution being good enough; it does not remove the need for better Minecraft/fantasy data later.

## Semantic Route Completion - 2026-06-01

The semantic route above has now been completed as a model-only pass.

What changed since the initial plan:

- The 80k procedural v2 semantic manifest was rebuilt without re-encoding dense shards.
- Both 8^3 and 16^3 latent manifests were enriched with metrics plus semantic fields.
- The bad semantic-only prior run was discarded; the valid run uses corrected metric+semantic latents.
- `style_semantic` now means 26 conditions:
  - 13 style/metric conditions.
  - 13 semantic structure conditions.
- Sampling now has `style_creative` ranking and a hole-aware house penalty, so selector complexity cannot freely trade against broken facade holes.

Artifacts:

- semantic manifest: `/root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_semantic_manifest_20260531`
- 8^3 metric+semantic latents: `/root/autodl-tmp/mc_build_data/v100/latents_procedural_creative_80k_v2_vq_ft_hashsplit_v2_enriched_metrics_semantic_20260531`
- 16^3 metric+semantic latents: `/root/autodl-tmp/mc_build_data/v100/latents_procedural_creative_80k_v2_vq_ld4_calibrated_v1_enriched_metrics_semantic_20260531`
- 20k semantic prior: `/root/autodl-tmp/mc_build_data/v100/latent_prior8_style_semantic_metrics_20k_20260531`
- semantic detail denoiser: `/root/autodl-tmp/mc_build_data/v100/latent_masked_detail_denoiser_8to16_style_semantic_probe_20260531`
- current house candidate: `/root/autodl-tmp/mc_build_data/v100/generated_pipeline_style_semantic_20k_stylecreative_house_holeaware_pool192_20260601`
- current house repair comparison: `/root/autodl-tmp/mc_build_data/v100/generated_pipeline_style_semantic_20k_stylecreative_house_holeaware_repair_compare_20260601`

Training:

- 8k semantic prior probe:
  - validation token accuracy about 0.623.
  - validation NLL about 1.120.
- 20k semantic prior:
  - validation token accuracy about 0.691.
  - validation NLL about 0.877.
  - This is close to the old 13-condition `style_metrics` prior at 20k, which had about 0.863 NLL.
- 26-condition semantic masked detail denoiser:
  - validation token accuracy about 0.725.
  - validation NLL about 0.758.

Generation findings:

- The semantic detail denoiser trains successfully, but it does not change large structure enough on its own.
- The 8^3 semantic coarse prior and the selector decide most of the visible shape.
- The first `style_creative` selector improved house non-box score but reintroduced facade holes.
- The hole-aware house selector is the current better tradeoff:
  - largest component about 0.9996.
  - accidental hole score about 0.0120.
  - facade hole ratio about 0.0092.
  - non-box score about 0.264.
- Applying `repair_strong` to that house set:
  - largest component becomes 1.0.
  - local surface gap falls from about 0.2375 to about 0.0005.
  - broken surface falls from about 0.1081 to about 0.0038.
  - non-box stays about 0.264.

Current recommendation:

- Use semantic prior + semantic detail + hole-aware selector + repair for the current best model-only output.
- Use `repair_strong` for house display/export because it removes nearly all local cracks without hurting measured non-box.
- Keep semantic conditioning, but do not scale this exact autoregressive prior as the main next bet.

Quality read:

- Holes and surface breakage are now model-side/postprocess tractable.
- Bridge is the strongest style.
- House is cleaner and more varied than before but still too much like a thick shell or massing model.
- Tower is structurally clean but still too column-like.
- The remaining problem is semantic part planning: roof planes, walls, openings, supports, towers, balconies, porches, arches, and trims are not consistently represented as intentional parts.

## Next Model-Only Direction

If we stop adding data and only improve models, the next useful change is not a bigger version of the same prior. It should change the generation objective.

Recommended route:

1. Train a style-specific house coarse generator.
   - Start with house only, because this is the weakest and most important class.
   - Use the current semantic 80k latents, filtered/conditioned to house.
2. Replace raster-order AR coarse generation with a masked or discrete diffusion objective.
   - MaskGIT-style bidirectional token generation over 8^3 or 16^3 VQ tokens is the cheapest next experiment.
   - Sparse discrete voxel diffusion/scaffold generation is the more radical route and better aligned with recent papers.
3. Add an intermediate role/scaffold target before materials.
   - Generate roles first: wall, roof, floor, support, opening/window, door, trim, tower cap, arch.
   - Then map roles to Minecraft blocks with a role-aware material model or repaint/refiner.
4. Keep selector and repair in the loop.
   - Selector should penalize facade holes and local surface gaps while rewarding non-rectangular footprint, height variation, roof complexity, overhangs, and multi-volume structure.
   - Repair remains the default finalization until a learned repair/refiner beats it on generated samples.

Relevant research signals:

- Scaffold Diffusion (`https://arxiv.org/abs/2509.00062`): sparse multi-category voxel structures, Minecraft house experiments, and discrete diffusion outperforming an autoregressive baseline under sparsity.
- DVD (`https://arxiv.org/abs/2605.07971`): native discrete voxel diffusion for sparse 3D scaffolds, with filtering/editing support.
- Dream-Cubed (`https://arxiv.org/abs/2604.22847`): Minecraft voxel generation at large scale, including block-space generation and inpainting/outpainting workflows.
- XCube (`https://arxiv.org/abs/2312.03806`): sparse voxel hierarchy and coarse-to-fine latent diffusion for high-resolution 3D shapes.
- MaskGIT (`https://arxiv.org/abs/2202.04200`): masked bidirectional token generation, the conceptual basis for a non-raster-order latent token generator.

Expected ceiling without new data:

- We can likely make outputs cleaner, less broken, and somewhat more structurally varied.
- We can probably get house/tower to "usable demo" quality with a house-specific masked/diffusion coarse model plus repair.
- We should not expect high-quality Minecraft architecture from model scaling alone. Without stronger semantic targets or richer Minecraft/fantasy examples, the model will still average toward thick shells and simplified archetypes.

## Masked Coarse Prior Probe - 2026-06-01

A first house-specific masked coarse prior was implemented and tested.

New scripts:

- `mc_preprocess/train_latent_masked_coarse_prior.py`
- `mc_preprocess/sample_latent_masked_coarse_prior.py`

Experiment:

- Train only on house 8^3 semantic latent tokens.
- Use bidirectional masked token prediction instead of raster-order autoregressive generation.
- Decode through the existing 8^3 VQ for coarse checks, then through the existing 8^3 -> 16^3 semantic masked detail denoiser.

Artifacts:

- training: `/root/autodl-tmp/mc_build_data/v100/latent_masked_coarse_prior_house_style_semantic_6k_20260601`
- generated samples: `/root/autodl-tmp/mc_build_data/v100/generated_pipeline_masked_coarse_house_6k_detail_20260601`
- local pulled report: `remote_artifacts/v100/generated_pipeline_masked_coarse_house_6k_detail_20260601`

Training result:

- 11,996 train houses, 653 validation houses.
- 5.0M parameters.
- full-mask validation:
  - 1200 steps: token accuracy about 0.175, NLL about 3.008.
  - 6000 steps: token accuracy about 0.187, NLL about 2.890.

Generation result at 6000 steps:

- coarse 8^3 fill is still too low, about 0.0021.
- after detail refinement:
  - fill ratio about 0.0094.
  - largest component ratio about 1.0000.
  - accidental hole score 0.0000.
  - local surface gap about 0.4143.
  - non-box score about 0.2200.
  - creative score about 0.1745.

Read:

- The route is engineered and runnable.
- It is not yet better than the 20k semantic AR prior plus hole-aware selector.
- It tends to generate small, rounded, sparse house-like blobs rather than stronger Minecraft houses.
- The main failure is under-filled/simple global structure, not facade holes.

Next change if this route continues:

- Do not keep scaling this exact full-mask objective blindly.
- Try masked coarse as a refinement model seeded from the AR prior.
- Reduce full-mask probability and train partial-mask/inpainting more heavily.
- Add fill/occupancy loss or token weighting to stop sparse collapse.
- For a stronger break from the current route, move toward a sparse discrete diffusion/scaffold model with explicit occupancy and role labels.

## Presentation Gallery

Added `mc_preprocess/render_presentation_gallery.py` for clearer visual review.

Why:

- The previous point-cloud contact sheets are useful for debugging but too hard to judge visually.
- The new view shows a large isometric surface and solid top/front/side silhouettes.
- Height-color mode makes shape readable even when material colors are poor.

Use this for future manual inspection:

```bash
/root/miniconda3/bin/python -m mc_preprocess.render_presentation_gallery \
  /path/to/samples.npz \
  --summary /path/to/summary.json \
  --output-dir /path/to/presentation_height \
  --export-dir /root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_20260531 \
  --count 12 \
  --panel 680 \
  --thumb-width 980 \
  --color-mode height
```

Update on 2026-06-01:

- The renderer now supports `--iso-mode solid`, and `solid` is the default.
- Solid mode renders visible cube faces in the main isometric panel, which is much more readable than the earlier sparse point/diamond surface.
- Use `presentation_solid_height` for structure review and `presentation_solid_hybrid` only when material colors need to be checked.

## AR-Seeded Masked Coarse Refinement

New script:

- `mc_preprocess/refine_latent_masked_coarse_prior.py`

Why:

- Full-mask masked coarse generation was not competitive.
- The next cheaper test was to use masked coarse as an AR-seeded partial refiner: keep most 8^3 coarse tokens fixed and rewrite only a fraction.

Artifacts:

- remote run: `/root/autodl-tmp/mc_build_data/v100/generated_ar_seeded_masked_coarse_refine_house_20260601`
- local pulled reports: `remote_artifacts/v100/generated_ar_seeded_masked_coarse_refine_house_20260601`
- final selected display set: `generated_ar_seeded_masked_coarse_refine_house_20260601/final_cross_candidate_selected_fast/selected`

Results:

| set | accidental hole | facade hole | local gap | broken surface | non-box | creative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline repair strong | 0.0081 | 0.0077 | 0.0005 | 0.0038 | 0.2642 | 0.2630 |
| AR-seeded mask15 repair strong | 0.0053 | 0.0050 | 0.0003 | 0.0024 | 0.2726 | 0.2719 |
| AR-seeded mask30 repair strong | 0.0067 | 0.0056 | 0.0004 | 0.0030 | 0.2721 | 0.2712 |
| fast selected display set | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3535 | 0.3535 |

Read:

- AR-seeded masked refinement is better than full-mask masked generation.
- It gives a small average gain after detail and repair.
- The fast selected set shows that the pooled candidate distribution contains cleaner and less boxy samples, but this is selection, not a stable generator average.
- The 16^3 detail/refiner still washes out much of the coarse-stage shape gain. The next serious improvement should preserve/expand structural roles rather than just repaint or repair blocks.

Recommended next experiment:

- Add a role/scaffold target between coarse shape and materials:
  - occupancy
  - wall/roof/floor/support/opening/window/door/trim roles
  - then material repaint/detail.
- Alternatively train a 16^3 masked/diffusion latent refiner directly against structure metrics so detail refinement does not collapse non-box complexity.

## Detail-Pool Update - 2026-06-01

New script:

- `mc_preprocess/sample_latent_masked_detail_pool.py`

Why:

- The AR-seeded masked coarse refinement improved 8^3 shape slightly, but one 16^3 detail sample per coarse code was too noisy.
- The detail-pool route samples several 16^3 variants from the masked detail denoiser for the same coarse seed, scores each decoded structure with hole/continuity/non-box metrics, then keeps the best variants before repair.

Artifact:

- remote: `/root/autodl-tmp/mc_build_data/v100/generated_detail_pool_mask15_house_20260601`
- local: `remote_artifacts/v100/generated_detail_pool_mask15_house_20260601`

Current best average:

| set | accidental hole | facade hole | local gap | broken surface | non-box | creative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline repair strong | 0.0081 | 0.0077 | 0.0005 | 0.0038 | 0.2642 | 0.2630 |
| AR-seeded mask15 repair strong | 0.0053 | 0.0050 | 0.0003 | 0.0024 | 0.2726 | 0.2719 |
| detail-pool mask15 repair strong | 0.0041 | 0.0029 | 0.0003 | 0.0019 | 0.2856 | 0.2851 |

Read:

- This is a real average improvement, not just a selected 12-sample display trick.
- The best current route is now:
  - 8^3 semantic AR prior
  - AR-seeded masked coarse refinement around mask15
  - 16^3 masked detail pool/rerank
  - `repair_strong`
  - optional presentation-only Minecraft material styling
- The result is cleaner and slightly less boxy, but still not architecturally rich enough. It is not yet a final satisfactory Minecraft house generator.

## Presentation and Material Styling Update - 2026-06-01

Renderer update:

- `mc_preprocess/render_presentation_gallery.py`

Added:

- `--material-vocab PATH`
- `--factorized-dir PATH`
- `--material-id-offset auto|0|1`
- `--palette-style vocab|presentation`
- solid isometric cube-face rendering remains the default.

Why:

- Learned/procedural VQ export directories can lack a usable `train_vocab`, so material colors should not be guessed.
- The renderer can now explicitly use native Minecraft `material_vocab_512.json`.
- `--palette-style presentation` uses higher contrast colors for review images while preserving the actual dense IDs.

Presentation-only styling:

- script: `mc_preprocess/apply_minecraft_style_details.py`
- remote: `/root/autodl-tmp/mc_build_data/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong_minecraft_style_details_v3`
- local: `remote_artifacts/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong_minecraft_style_details_v3`
- best sheet: `presentation_solid_material_presentationpalette/presentation_contact_sheet.png`

Caveat:

- This is not a learned-material result. It is a conservative display/export postprocess.
- Occupancy is exactly preserved:
  - changed occupancy voxels: 0
  - samples with occupancy change: 0
  - source non-air voxels: 408,108
  - styled non-air voxels: 408,108
- It is useful because it makes walls/roof/foundation/glass/door cues visible in screenshots, but it does not solve the structural boredom problem.

Current route status:

- Data and current model route have produced usable structural prototypes.
- Quality is improved enough to continue, but the current AR/VQ/detail/repair stack is approaching diminishing returns.
- The next serious step should be a role/scaffold latent stage or a 16^3 structure-aware masked/diffusion refiner. Merely scaling parameter count in the current objective is unlikely to fix the matchbox tendency or create intentional Minecraft-style architectural parts.

## Role/Scaffold Implementation - 2026-06-01

New scripts:

- `mc_preprocess/annotate_structure_roles.py`
- `mc_preprocess/export_structure_role_dataset.py`
- `mc_preprocess/select_role_rich_samples.py`

Why:

- We needed a concrete intermediate representation between "occupancy blob" and "Minecraft material IDs".
- The new role vocabulary labels air/void/opening/damage and occupied architectural roles: core, foundation, wall, roof, roof edge, overhang, support, trim.
- This gives us both a training target and a new selector/evaluation axis.

Validated artifacts:

- current best generated roles:
  - remote: `/root/autodl-tmp/mc_build_data/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong_role_scaffold_v1`
  - local: `remote_artifacts/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong_role_scaffold_v1`
- procedural dense role export smoke:
  - remote: `/root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_role_scaffold_smoke_20260601`
  - local: `remote_artifacts/v100/procedural_minecraft_creative_80k_v2_role_scaffold_smoke_20260601`
- role-rich selected display set:
  - remote: `/root/autodl-tmp/mc_build_data/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong_role_rich_selected_v1`
  - local: `remote_artifacts/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong_role_rich_selected_v1`

Key comparison:

| metric | generated 48 avg | procedural 2,048 smoke |
| --- | ---: | ---: |
| occupied wall ratio | 0.1703 | 0.2935 |
| occupied roof ratio | 0.1783 | 0.1544 |
| occupied roof-edge ratio | 0.0298 | 0.0295 |
| occupied overhang ratio | 0.0559 | 0.1625 |
| occupied support ratio | 0.0015 | 0.0019 |
| occupied trim ratio | 0.0125 | 0.0090 |
| occupied-role entropy | 2.0941 | 2.1649 |
| architectural-role ratio | 0.0997 | 0.2029 |

Read:

- The procedural dataset has about 2x the architectural-role ratio of the current generated samples.
- That is now a measurable version of the "matchbox" problem: current generations are clean, but role-poor.

Role-rich selector result on current 48 repaired samples:

| metric | 48 avg | selected 16 |
| --- | ---: | ---: |
| accidental hole | 0.0041 | 0.0002 |
| facade hole | 0.0029 | 0.0004 |
| broken surface | 0.0019 | 0.0004 |
| non-box | 0.2856 | 0.3323 |
| creative | 0.2851 | 0.3322 |
| occupied-role entropy | 2.0941 | 2.1265 |
| architectural-role ratio | 0.0997 | 0.0962 |

Interpretation:

- Role-aware selection improves non-box and cleanliness, but it cannot create missing architectural roles.
- The next improvement must be generative/refinement-side: train with role targets so the model actually creates overhangs, supports, trim, openings, and wall/roof balance instead of merely having them selected after generation.

Next training route:

- Full role export for procedural 80k, then optionally generated/fine-tune sets.
- Role-aware structure refiner:
  - input: decoded/generated occupancy/material or latent detail output
  - target: role labels plus clean occupancy
  - objective: occupancy reconstruction + role CE + damage/opening distinction + surface continuity
  - output: repaired/richer role scaffold
  - materialization: deterministic or learned role-to-Minecraft material pass
