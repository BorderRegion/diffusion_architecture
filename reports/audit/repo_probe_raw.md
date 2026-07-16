# P0 Repository Probe Raw Output

## Remote Environment
2026-06-20T13:22:26+08:00
ubuntu24-desktop
/home/ubuntu/litai_codex_p0_20260620
Python 3.12.3

## Directory Tree (depth<=3)
d .
d ./docs
d ./fabric_litai_mod
d ./fabric_litai_mod/src
d ./fabric_litai_mod/src/main
d ./litai_service
d ./litai_service/deploy
d ./litai_service/model
d ./mc_preprocess
d ./reports
d ./reports/audit
f ./BASELINE_FREEZE_2026-05-27.md
f ./CITYJSON_BUILDING_DATA_ROUTE_2026-05-29.md
f ./CURRENT_OPTIMIZATION_STATUS_2026-05-31.md
f ./CURRENT_PROGRESS_2026-05-27.md
f ./DATASET_ACQUISITION_STATUS_2026-05-29.md
f ./DATASET_EXPANSION_STRATEGY_2026-05-29.md
f ./DATASET_REQUIREMENTS_2026-05-29.md
f ./DATASET_TRAINING_MANIFEST_2026-05-30.json
f ./docs/CODEX_TASK_ASSIGNMENT.md
f ./EXPERIMENT_HANDOFF_2026-05-29.md
f ./fabric_litai_mod/build.gradle
f ./fabric_litai_mod/gradle.properties
f ./fabric_litai_mod/settings.gradle
f ./fetch_3dbag_cityjson_20260529.py
f ./GITHUB_MINECRAFT_STRUCTURE_CANDIDATES_2026-05-29.json
f ./LATENT_PROCEDURAL_STYLE_ROUTE_2026-05-31.md
f ./litai_service/cpu_torch_generator.py
f ./litai_service/deploy/start-service-daemon.sh
f ./litai_service/deploy/start-service.sh
f ./litai_service/deploy/stop-service.sh
f ./litai_service/export_pools.py
f ./litai_service/export_templates.py
f ./litai_service/litai_service.py
f ./litai_service/model/config.json
f ./litai_service/README.md
f ./mc_preprocess/analyze_structure_metrics.py
f ./mc_preprocess/analyze_structure_postprocess.py
f ./mc_preprocess/annotate_factorized_structure_metrics.py
f ./mc_preprocess/annotate_structure_roles.py
f ./mc_preprocess/apply_decode_policy.py
f ./mc_preprocess/apply_latent_detail_refiner.py
f ./mc_preprocess/apply_latent_masked_detail_refiner.py
f ./mc_preprocess/apply_minecraft_style_details.py
f ./mc_preprocess/apply_role_aware_structure_repair_model.py
f ./mc_preprocess/apply_role_guided_structure_enhancement.py
f ./mc_preprocess/apply_scaffold_refiner_model.py
f ./mc_preprocess/apply_structure_repair_model.py
f ./mc_preprocess/audit_building_sources.py
f ./mc_preprocess/audit_factorized_alignment.py
f ./mc_preprocess/augment_patch_export.py
f ./mc_preprocess/augment_patch_export_shifts.py
f ./mc_preprocess/augment_structure_variants.py
f ./mc_preprocess/build_quality_triage_manifest.py
f ./mc_preprocess/build_scaffold_refiner_pairs.py
f ./mc_preprocess/build_vocab.py
f ./mc_preprocess/calibrate_decode_mixtures.py
f ./mc_preprocess/calibrate_decode_variants.py
f ./mc_preprocess/cluster_factorized_footprints.py
f ./mc_preprocess/compare_generated_policy_runs.py
f ./mc_preprocess/dataloader_sanity.py
f ./mc_preprocess/dense_samples.py
f ./mc_preprocess/enrich_latent_manifest.py
f ./mc_preprocess/evaluate_autoencoder.py
f ./mc_preprocess/evaluate_factorized_pipeline.py
f ./mc_preprocess/evaluate_generated_denoise_refiner.py
f ./mc_preprocess/evaluate_generated_joint_refiner.py
f ./mc_preprocess/evaluate_generated_surface_blend.py
f ./mc_preprocess/evaluate_structure_quality.py
f ./mc_preprocess/evaluate_surface_guided_refiner.py
f ./mc_preprocess/evaluate_vqvae.py
f ./mc_preprocess/export_factorized_patches.py
f ./mc_preprocess/export_latents.py
f ./mc_preprocess/export_patches.py
f ./mc_preprocess/export_role_token_dataset.py
f ./mc_preprocess/export_structure_role_dataset.py
f ./mc_preprocess/filter_canonical_by_audit.py
f ./mc_preprocess/filter_latent_dataset.py
f ./mc_preprocess/filter_patch_export_geometry_parallel.py
f ./mc_preprocess/filter_patch_export_geometry.py
f ./mc_preprocess/generate_procedural_minecraft_buildings.py
f ./mc_preprocess/import_cityjson_buildings.py
f ./mc_preprocess/import_craftassist_houses.py
f ./mc_preprocess/import_grabcraft_parquet.py
f ./mc_preprocess/import_mesh_voxels.py
f ./mc_preprocess/import_schematic_files.py
f ./mc_preprocess/import_text2mc_h5.py
f ./mc_preprocess/__init__.py
f ./mc_preprocess/make_sample_gallery.py
f ./mc_preprocess/merge_canonical_datasets.py
f ./mc_preprocess/merge_patch_exports.py
f ./mc_preprocess/mix_generated_samples.py
f ./mc_preprocess/nbt.py
f ./mc_preprocess/postprocess_role_token_anchors.py
f ./mc_preprocess/preprocess.py
f ./mc_preprocess/preview_factorized_condition_samples.py
f ./mc_preprocess/preview_patches.py
f ./mc_preprocess/preview.py
f ./mc_preprocess/preview_recon.py
f ./mc_preprocess/preview_source_manifest.py
f ./mc_preprocess/preview_vqvae.py
f ./mc_preprocess/quality.py
f ./mc_preprocess/rebuild_procedural_semantic_manifest.py
f ./mc_preprocess/refine_latent_masked_coarse_prior.py
f ./mc_preprocess/render_generated_samples.py
f ./mc_preprocess/render_presentation_gallery.py
f ./mc_preprocess/render_structure_color_gallery.py
f ./mc_preprocess/repaint_generated_materials.py
f ./mc_preprocess/repair_generated_structures.py
f ./mc_preprocess/repair_unsafe_selected_samples.py
f ./mc_preprocess/report.py
f ./mc_preprocess/sample_factorized_footprint_layout_pipeline.py
f ./mc_preprocess/sample_factorized_generated_layout_pipeline.py
f ./mc_preprocess/sample_factorized_layout_masked_token_pipeline.py
f ./mc_preprocess/sample_factorized_masked_token_pipeline.py
f ./mc_preprocess/sample_factorized_pipeline.py
f ./mc_preprocess/sample_factorized_token_transformer_pipeline.py
f ./mc_preprocess/sample_latent_masked_coarse_prior.py
f ./mc_preprocess/sample_latent_masked_detail_pool.py
f ./mc_preprocess/sample_latent_transformer.py
f ./mc_preprocess/sample_role_token_hier_pipeline.py
f ./mc_preprocess/sample_role_token_masked_transformer.py
f ./mc_preprocess/schematic.py
f ./mc_preprocess/select_creative_global_samples.py
f ./mc_preprocess/select_decode_samples.py
f ./mc_preprocess/select_finalizer_variants.py
f ./mc_preprocess/select_role_rich_samples.py
f ./mc_preprocess/smoke_factorized_training.py
f ./mc_preprocess/structure_metrics.py
f ./mc_preprocess/summarize_factorized_token_conditions.py
f ./mc_preprocess/summarize_patch_exports.py
f ./mc_preprocess/sweep_creative_selector.py
f ./mc_preprocess/tfexample.py
f ./mc_preprocess/tfrecord.py
f ./mc_preprocess/train_autoencoder.py
f ./mc_preprocess/train_factorized_cell_refiner.py
f ./mc_preprocess/train_factorized_cell_token_refiner.py
f ./mc_preprocess/train_factorized_coarse_prior.py
f ./mc_preprocess/train_factorized_denoise_transformer_refiner.py
f ./mc_preprocess/train_factorized_footprint_prior.py
f ./mc_preprocess/train_factorized_joint_cell_refiner.py
f ./mc_preprocess/train_factorized_layout_map_prior.py
f ./mc_preprocess/train_factorized_layout_masked_token_prior.py
f ./mc_preprocess/train_factorized_masked_token_prior.py
f ./mc_preprocess/train_factorized_material.py
f ./mc_preprocess/train_factorized_occupancy.py
f ./mc_preprocess/train_factorized_token_transformer_prior.py
f ./mc_preprocess/train_latent_detail_refiner.py
f ./mc_preprocess/train_latent_masked_coarse_prior.py
f ./mc_preprocess/train_latent_masked_detail_refiner.py
f ./mc_preprocess/train_latent_transformer.py
f ./mc_preprocess/train_role_aware_structure_repair_model.py
f ./mc_preprocess/train_role_token_hier_refiner.py
f ./mc_preprocess/train_role_token_masked_transformer.py
f ./mc_preprocess/train_structure_repair_model.py
f ./mc_preprocess/train_vqvae.py
f ./mc_preprocess/validate_factorized_patches.py
f ./mc_preprocess/validate_patches.py
f ./mc_preprocess/validate.py
f ./MESH_VOXELIZATION_PILOT_2026-05-29.md
f ./MIGRATION_HANDOFF_2026-06-03.md
f ./MIGRATION_REQUIRED_PATHS_2026-06-03.json
f ./MODEL_RESEARCH_NOTES_2026-05-31.md
f ./NEXT_GOAL_CORE_OBJECTIVES_2026-05-31.md
f ./README.md
f ./reports/audit/repo_probe_raw.md
f ./reports/PROGRESS.md
f ./run_3dbag_cityjson_batch_20260529.sh
f ./run_3dbag_cityjson_batch_wave_20260530.sh
f ./run_3dbag_cityjson_merge_20260529.sh
f ./run_3dbag_cityjson_pilot_20260529.sh
f ./run_3dbag_cityjson_scale_20260529.sh
f ./run_3dbag_cityjson_wait_merge_20260530.sh
f ./run_autodl_sample_frozen100k_material_20260530.sh
f ./run_autodl_train_frozen_100k_20260530.sh
f ./run_cpu_dataset_hunt_20260529.sh
f ./run_kaggle_candidate_schema_probe_20260529.sh
f ./run_kaggle_small_structure_probe_20260529.sh
f ./run_kaggle_text2mc_highconf_watch_20260529.sh
f ./run_kaggle_text2mc_schem_highconf_watch_20260529.sh
f ./run_mesh_objaverse_pilot_20260529.sh
f ./run_modrinth_structure_mods_20260529.sh
f ./run_remote_background_20260527.sh
f ./run_remote_factorize_frozen_datasets_20260530.sh
f ./run_role_anchorloss_compare_20260602.sh
f ./run_role_coarsepool_v12_20260602.sh
f ./run_role_coarsepool_v13_soft_20260603.sh
f ./run_role_scaffold_best_current_20260601.sh
f ./run_role_v13_selector_sweep_20260603.sh
f ./run_role_v13_sweep_best_select_20260603.sh
f ./run_t4_maskgit_cropfix_20260528.sh
f ./run_v100_factorized_occupancy_32_f8_f4.sh
f ./run_v100_layout_quality_rerank_20260529.sh
f ./run_v100_layout_quality_rerank_quick_select_20260529.sh
f ./run_v100_layout_quality_rerank_raw_opt_select_20260529.sh
f ./run_v100_layout_quality_rerank_raw_select_20260529.sh
f ./run_v100_layout_quality_rerank_score_ceiling_seed_sweep_20260529.sh
f ./run_v100_layout_quality_rerank_score_ceiling_select_20260529.sh
f ./run_v100_maskgit_cropfix_cfg_20260528.sh
f ./run_v100_nohard_sample_filtered_20260528.sh
f ./run_v100_nohard_sample_penalty_20260528.sh
f ./run_v100_nohard_seed_sweep_20260528.sh
f ./run_v100_nohard_variant_sweep_20260528.sh
f ./run_v100_noiselevel_denoise_20260528.sh
f ./run_v100_qrerank_aware_denoise_finetune_20260529.sh
f ./run_v100_qrerank_denoise_lowthr_20260529.sh
f ./run_v100_raw_qrerank_expanded_quick_select_20260529.sh
f ./run_v100_raw_qrerank_expand_select_20260529.sh
f ./run_v100_raw_qrerank_old_new_fixed_select_20260529.sh
f ./run_v100_structure_continuous_mixed_pool_20260529.sh
f ./run_v100_structure_continuous_multiseed_mixed_pool_20260529.sh
f ./run_v100_structure_continuous_prior_20260529.sh
f ./run_v100_style_metrics_20k_pipeline_20260531.sh

## Dependency Files
./fabric_litai_mod/build.gradle
./fabric_litai_mod/settings.gradle

## Training / Eval / Sample Entrypoints
./mc_preprocess/compare_generated_policy_runs.py
./mc_preprocess/dense_samples.py
./mc_preprocess/evaluate_autoencoder.py
./mc_preprocess/evaluate_factorized_pipeline.py
./mc_preprocess/evaluate_generated_denoise_refiner.py
./mc_preprocess/evaluate_generated_joint_refiner.py
./mc_preprocess/evaluate_generated_surface_blend.py
./mc_preprocess/evaluate_structure_quality.py
./mc_preprocess/evaluate_surface_guided_refiner.py
./mc_preprocess/evaluate_vqvae.py
./mc_preprocess/generate_procedural_minecraft_buildings.py
./mc_preprocess/make_sample_gallery.py
./mc_preprocess/mix_generated_samples.py
./mc_preprocess/preview_factorized_condition_samples.py
./mc_preprocess/render_generated_samples.py
./mc_preprocess/repaint_generated_materials.py
./mc_preprocess/repair_generated_structures.py
./mc_preprocess/repair_unsafe_selected_samples.py
./mc_preprocess/sample_factorized_footprint_layout_pipeline.py
./mc_preprocess/sample_factorized_generated_layout_pipeline.py
./mc_preprocess/sample_factorized_layout_masked_token_pipeline.py
./mc_preprocess/sample_factorized_masked_token_pipeline.py
./mc_preprocess/sample_factorized_pipeline.py
./mc_preprocess/sample_factorized_token_transformer_pipeline.py
./mc_preprocess/sample_latent_masked_coarse_prior.py
./mc_preprocess/sample_latent_masked_detail_pool.py
./mc_preprocess/sample_latent_transformer.py
./mc_preprocess/sample_role_token_hier_pipeline.py
./mc_preprocess/sample_role_token_masked_transformer.py
./mc_preprocess/select_creative_global_samples.py
./mc_preprocess/select_decode_samples.py
./mc_preprocess/select_role_rich_samples.py
./mc_preprocess/smoke_factorized_training.py
./mc_preprocess/train_autoencoder.py
./mc_preprocess/train_factorized_cell_refiner.py
./mc_preprocess/train_factorized_cell_token_refiner.py
./mc_preprocess/train_factorized_coarse_prior.py
./mc_preprocess/train_factorized_denoise_transformer_refiner.py
./mc_preprocess/train_factorized_footprint_prior.py
./mc_preprocess/train_factorized_joint_cell_refiner.py
./mc_preprocess/train_factorized_layout_map_prior.py
./mc_preprocess/train_factorized_layout_masked_token_prior.py
./mc_preprocess/train_factorized_masked_token_prior.py
./mc_preprocess/train_factorized_material.py
./mc_preprocess/train_factorized_occupancy.py
./mc_preprocess/train_factorized_token_transformer_prior.py
./mc_preprocess/train_latent_detail_refiner.py
./mc_preprocess/train_latent_masked_coarse_prior.py
./mc_preprocess/train_latent_masked_detail_refiner.py
./mc_preprocess/train_latent_transformer.py
./mc_preprocess/train_role_aware_structure_repair_model.py
./mc_preprocess/train_role_token_hier_refiner.py
./mc_preprocess/train_role_token_masked_transformer.py
./mc_preprocess/train_structure_repair_model.py
./mc_preprocess/train_vqvae.py
./mc_preprocess/validate_factorized_patches.py
./mc_preprocess/validate_patches.py
./mc_preprocess/validate.py

## Import / Data Entrypoints
./litai_service/export_pools.py
./litai_service/export_templates.py
./mc_preprocess/audit_building_sources.py
./mc_preprocess/audit_factorized_alignment.py
./mc_preprocess/augment_patch_export.py
./mc_preprocess/augment_patch_export_shifts.py
./mc_preprocess/build_quality_triage_manifest.py
./mc_preprocess/evaluate_structure_quality.py
./mc_preprocess/export_factorized_patches.py
./mc_preprocess/export_latents.py
./mc_preprocess/export_patches.py
./mc_preprocess/export_role_token_dataset.py
./mc_preprocess/export_structure_role_dataset.py
./mc_preprocess/filter_canonical_by_audit.py
./mc_preprocess/filter_patch_export_geometry_parallel.py
./mc_preprocess/filter_patch_export_geometry.py
./mc_preprocess/import_cityjson_buildings.py
./mc_preprocess/import_craftassist_houses.py
./mc_preprocess/import_grabcraft_parquet.py
./mc_preprocess/import_mesh_voxels.py
./mc_preprocess/import_schematic_files.py
./mc_preprocess/import_text2mc_h5.py
./mc_preprocess/merge_patch_exports.py
./mc_preprocess/preprocess.py
./mc_preprocess/preview_factorized_condition_samples.py
./mc_preprocess/preview_patches.py
./mc_preprocess/preview.py
./mc_preprocess/preview_recon.py
./mc_preprocess/preview_source_manifest.py
./mc_preprocess/preview_vqvae.py
./mc_preprocess/quality.py
./mc_preprocess/schematic.py
./mc_preprocess/summarize_patch_exports.py

## Top-level Docs
BASELINE_FREEZE_2026-05-27.md
CITYJSON_BUILDING_DATA_ROUTE_2026-05-29.md
CURRENT_OPTIMIZATION_STATUS_2026-05-31.md
CURRENT_PROGRESS_2026-05-27.md
DATASET_ACQUISITION_STATUS_2026-05-29.md
DATASET_EXPANSION_STRATEGY_2026-05-29.md
DATASET_REQUIREMENTS_2026-05-29.md
DATASET_TRAINING_MANIFEST_2026-05-30.json
EXPERIMENT_HANDOFF_2026-05-29.md
GITHUB_MINECRAFT_STRUCTURE_CANDIDATES_2026-05-29.json
LATENT_PROCEDURAL_STYLE_ROUTE_2026-05-31.md
MESH_VOXELIZATION_PILOT_2026-05-29.md
MIGRATION_HANDOFF_2026-06-03.md
MIGRATION_REQUIRED_PATHS_2026-06-03.json
MODEL_RESEARCH_NOTES_2026-05-31.md
NEXT_GOAL_CORE_OBJECTIVES_2026-05-31.md
README.md
