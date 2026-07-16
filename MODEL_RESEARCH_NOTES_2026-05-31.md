# Model Research Notes for Next Route

Date: 2026-05-31

## Why This Exists

The current pipeline can generate connected 64^3 building-like structures, but the outputs still have accidental holes and box-like massing. The next route should not simply enlarge the existing model. It should borrow from recent 3D generative modeling work that represents 3D structures as sparse/latent tokens and uses Transformer or diffusion-style refinement.

## Relevant Directions

### Sparse Voxel Hierarchies

XCube proposes large-scale 3D generation using sparse voxel hierarchies. This is relevant because our current dense 64^3 representation spends too much modeling capacity on empty air and local voxel noise. A sparse hierarchy would let the model allocate more capacity to surface, roof, facade, and secondary volumes.

Project implication:

- Keep 64^3 output as the final artifact, but train/generate over sparse hierarchical tokens.
- Represent coarse massing first, then surface/roof/facade detail.
- This direction fits our existing factorized f8/f4/f2/f1 data.

### Discrete Diffusion for Sparse Voxels

ScaffoldDiffusion uses discrete diffusion for sparse voxel 3D structure generation. This is relevant to our hole problem because diffusion/denoising routes are naturally suited to iterative repair and completion rather than one-shot threshold decoding.

Project implication:

- Train a structure repair/denoise model before replacing the whole generator.
- Corrupt clean native/procedural structures with holes, missing roof strips, facade gaps, and disconnected fragments.
- Train the model to recover a closed building-like occupancy.

### VQ / Latent Token Transformer

A latent/VQ route can tokenize 64^3 structures into a smaller sequence of learned building-part tokens. This is more promising than direct voxel generation for learning repeated architectural parts and style.

Project implication:

- First train a structure tokenizer or VQ autoencoder that preserves walls, roofs, openings, towers, and overhangs.
- Then train a Transformer over these tokens.
- Decode back to dense occupancy and optionally refine with a repair model.

### Minecraft-Specific Data

Recent Minecraft structure generation work and datasets such as 3D-Craft-style Minecraft corpora reinforce the key lesson: Minecraft domain data and block-grammar priors matter. CityJSON can teach massing, but it should not dominate the final generator style.

Project implication:

- Keep CityJSON as structure pretraining only.
- Use native Minecraft, procedural Minecraft-style buildings, and creative/fantasy voxelized builds for final fine-tune and repair.
- Evaluate Minecraft style separately from generic building-likeness.

## Recommended Model Roadmap

### Route 1: Immediate, Low Risk

Improve the current route:

- add structure-quality metrics to candidate summaries
- select with accidental-hole and non-box metrics
- add conservative hole repair
- keep diagnostic height/depth rendering as default

This route is already partially implemented in:

- `mc_preprocess/evaluate_structure_quality.py`
- `remote_artifacts/v100/structure_quality_eval_20260531/`
- `remote_artifacts/v100/frozen100k_material_creative_20260531/`

### Route 2: Repair Model

Train a dedicated structure repair model:

```text
clean building occupancy
-> synthetic damage
-> repair model
-> closed occupancy
```

Damage types:

- random small wall holes
- vertical facade tears
- roof gaps
- missing corners
- disconnected flakes
- over-threshold sparse surface gaps

Success criteria:

- accidental_hole_score decreases
- facade/roof continuity improves
- component_count stays near 1.0
- non_box_score does not collapse into simple boxes

### Route 3: Latent / VQ Transformer

Train a structure tokenizer, then a Transformer prior:

```text
64^3 occupancy
-> structure tokens
-> Transformer token generation
-> decoder/refiner
-> repair model
```

This should be attempted only after the tokenizer reconstructs roofs/facades without washing away thin detail.

### Route 4: Masked Denoising Transformer / Discrete Diffusion

Train a model to iteratively fill or denoise masked structure tokens. This is higher risk but likely better aligned with creative shape generation and repair than the current one-shot masked-token prior.

## Sources Checked

- XCube: Large-Scale 3D Generative Modeling using Sparse Voxel Hierarchies, arXiv `2312.03806`.
- ScaffoldDiffusion: Sparse Voxel 3D Structure Generation with Discrete Diffusion, arXiv `2509.00062`.
- 3D-Craft: A Dataset for Style-Aware 3D House Generation, arXiv `2605.07971`.
