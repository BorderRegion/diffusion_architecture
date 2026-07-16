# Next Goal: Creative Minecraft Building Generation

Date: 2026-05-31

## Current Goal Update - 2026-06-02

The active technical goal has changed.

Stop treating the current 3D UNet / role-aware refiner as the main improvement path. It is now a baseline and safety finalizer only. The v3 strict10k experiment produced a small safe improvement, but the gain is too small to justify more work on the same route.

New primary route:

```text
64^3 Minecraft/procedural role scaffold data
-> 8^3 coarse architectural role tokens
-> MaskGIT-style coarse denoising Transformer
-> 8^3 -> 16^3 coarse-conditioned masked refiner
-> constrained 16^3 role/scaffold sampling
-> deterministic 64^3 scaffold/material expansion
-> hard safety + complexity evaluation
```

Why this is the new goal:

- It matches the recent mainstream direction better than voxel repair: discrete latent/token generation, masked denoising, and coarse-to-fine scaffold generation.
- It directly models architectural roles such as wall, roof, roof edge, overhang, support, and trim.
- It avoids asking a UNet to "repair" boring or broken shapes after the fact.
- It gives a practical bridge toward later sparse voxel diffusion / hierarchical voxel latent models.

Immediate success gate:

```text
Train a small role-token masked Transformer and 8->16 hierarchical refiner on the existing 80k procedural role scaffold data.
Generate multi-style samples from full mask.
Evaluate holes, largest component, fill, non-box, tower score, architectural-role ratio, and visual contact sheets.
Use v3 mixed safe as the old-route safety baseline.
```

The project should continue only if this route shows either better structural diversity or a clearer path to richer Minecraft-like parts. If it collapses into empty/solid/boxy scaffolds, the next step should be hierarchical sparse voxel diffusion or stronger role-token conditioning, not another UNet refiner pass.

Result of the first V1 attempt:

- The route did not collapse.
- 8^3 coarse generation is clean but too blocky.
- 8->16 refiner learns the token task well; best validation NLL reached about 0.3918.
- Unconstrained 16^3 refinement creates high complexity but many detached fragments.
- Constrained support sampling plus selector produced a promising proof-of-direction:
  - non-box about 0.529,
  - accidental hole about 0.000235,
  - facade hole about 0.000095,
  - but component count still about 12.6 and LCR about 0.962.

Updated next technical goal:

```text
Keep the role-token hierarchical Transformer route,
but train or guide the 16^3 detail stage so complexity attaches to the coarse main structure.
The target is not merely higher non-box; it is attached non-box complexity:
larger coherent main component, fewer free fragments, readable roofs/overhangs/supports/treehouse/floating forms.
```

Immediate next success gate:

- keep non-box above about 0.45 on selected multi-style samples,
- raise largest-component ratio toward 0.99 without hard-deleting interesting parts,
- reduce average component count below about 3,
- keep accidental/facade holes below about 0.002,
- preserve role diversity better than the 8^3 direct baseline.

V1.1 anchor-clean checkpoint:

- non-box: about 0.454, so the complexity gate is barely met.
- largest-component ratio: about 0.977, improved but not yet close enough to 0.99.
- component count: about 4.5, improved from 12.6 but still above the target of 3.
- accidental/facade holes: about 0.000158 / 0.000086, good.
- role entropy: about 1.59, slightly better than raw selected.

V1.2 anchor-loss / hard support result:

- Anchor-loss fine-tuning did not beat fast-v1; best validation token NLL was slightly worse and the anchor-loss signal was weak on the current pairs.
- Fine-space support dilation helps raw stability, but the stable selected set still does not beat V1.1.
- Hard largest-support coarse pooling can remove measured holes, but it over-regularizes the geometry and drops non-box/tower quality too much.

This means the next concrete goal is not "more samples", "more selector pressure", or another anchor-loss-only fine-tune. The next goal is soft attached-complexity control:

```text
coarse-pool for medium-complexity scaffolds
-> all-support fine-space refinement
-> token-level anchor-clean as a safety fallback
-> connectivity-aware sampling/loss only if soft coarse-pool is insufficient
```

Immediate V1.3 success gate:

- beat V1.1 anchor-clean on at least one meaningful tradeoff point:
  - component count below 4.5 with non-box at or above 0.45, or
  - non-box above 0.48 with component count clearly below raw V1's 12.6,
  - while keeping facade/accidental holes below about 0.002.
- If V1.3 cannot do this, move to a real connectivity-aware masked Transformer objective rather than further sampler-only tuning.

V1.3 result:

- Raw soft coarse-pool kept complexity:
  - non-box about 0.531,
  - but component count about 9.21 and LCR about 0.961.
- Anchor-clean soft coarse-pool improved the tradeoff:
  - non-box about 0.473,
  - component count about 4.69,
  - LCR about 0.974,
  - accidental/facade holes about 0.000045 / 0.000082.
- This is progress over V1.2 and proves the route can keep richer shape while staying clean.
- It is not a clear overall win over V1.1 because V1.1 still has better component count, LCR, tower score, and role entropy.

Updated near-term direction:

```text
1. Do a selector sweep over V1.3 anchor-clean candidates.
2. If no selected set beats V1.1's balance, stop tuning support parameters.
3. Implement connectivity-aware MaskGIT sampling:
   generate occupied fine tokens from coarse support outward,
   penalize or delay unsupported occupied islands during iterative unmasking,
   and keep token-level anchor-clean only as a fallback.
4. If sampler guidance is insufficient, train the 8->16 refiner with synthetic masked bridge/contact objectives rather than anchor-loss on outside support.
```

## One-Line Goal

Build the next generation pipeline so outputs look like intentional Minecraft Creative buildings instead of connected voxel masses: fewer accidental holes, less box-like massing, richer silhouettes, readable roofs/facades, and clearer material/diagnostic previews.

## Current Baseline

The current route is:

```text
CityJSON structure pretrain
-> native Minecraft structure fine-tune
-> layout masked-token prior
-> f2-to-f1 occupancy/cell refiner
-> material refiner
-> candidate selection
-> optional connectivity cleanup
```

Current data used in the latest V100 route:

- CityJSON structure pretrain: 112,487 64^3 patches
- Optional CityJSON augmentation: 40,000 patches
- Native Minecraft high-confidence fine-tune: 30,000 64^3 patches

Current strongest selected outputs:

- Original formal outputs: `remote_artifacts/v100/frozen100k_material_20260530/`
- Connectivity-cleaned outputs: `remote_artifacts/v100/frozen100k_material_cleaned_20260530/`
- Structure diagnostic galleries: `structure_color_gallery/color_contact_sheet.png` inside the cleaned output dirs

The cleaned outputs mostly solve multi-component fragmentation:

| Set | component_count | largest_component_ratio | Main weakness |
| --- | ---: | ---: | --- |
| cleaned_2_5 | 1.0 | 1.0 | small/simple masses, facade/roof holes |
| cleaned_5_10 | 1.0 | 1.0 | more readable bodies, still too box-like and holey |

## Problem Diagnosis

### 1. Accidental Holes

Many wall/roof holes are not deliberate windows. The likely causes are:

- The f2-to-f1 refiner optimizes voxel occupancy, not closed surfaces.
- Threshold decoding creates sparse surface gaps.
- Existing selector rewards global statistics but does not punish facade/roof discontinuity enough.
- Postprocessing can remove disconnected fragments but does not know which holes are valid windows.

### 2. Box-Like / Boring Buildings

The current selection objective favors stable massing:

- fill ratio
- surface ratio
- interior ratio
- bbox fill
- component count
- largest component ratio

Those metrics make outputs more stable, but they also prefer safe rectangular bodies. CityJSON pretraining adds a real-world massing bias, and native Minecraft fine-tune data is not yet strong enough to pull the style toward creative builds with towers, overhangs, roof detail, asymmetry, bridges, tree-house-like forms, or fantasy shapes.

### 3. Weak Materials

The material refiner currently produces only coarse material hints. It should not be treated as the main quality signal until material modeling is improved. For now, structure diagnostic renders are more reliable than material renders.

## Core Deliverables

### Deliverable A: Better Structural Metrics

Add evaluation metrics that detect architectural quality beyond basic fill/connectivity:

- accidental hole score for walls and roofs
- facade continuity score
- roof continuity score
- silhouette complexity
- height-map complexity
- asymmetry / non-rectangular footprint score
- overhang / cantilever score
- multi-height massing score
- tower/spire/secondary-volume indicators

Success gate:

```text
Every generated batch reports both old stability metrics and new creative/continuity metrics.
Selection can rank outputs by "not broken" and "not boring" separately.
```

### Deliverable B: Hole Repair / Structure Repair

Implement a repair stage after occupancy generation:

- conservative wall/roof hole filling
- small accidental hole repair
- preserve large intentional windows/openings
- preserve entrances and large voids
- compare before/after with diagnostic renders

Success gate:

```text
component_count remains near 1.0
largest_component_ratio remains near 1.0
accidental hole score improves materially
visual galleries show fewer broken facades/roofs without turning all buildings into solid boxes
```

### Deliverable C: Less Box-Like Selector

Replace or augment the current selector objective so it does not only chase stable rectangular massing.

The selector should balance:

- structural validity
- low accidental hole score
- roof/facade continuity
- silhouette complexity
- height variation
- controlled asymmetry
- overhang/secondary-volume presence
- diversity across selected samples

Success gate:

```text
Selected samples are still connected and valid, but the batch includes visibly different silhouettes and massing styles.
```

### Deliverable D: Minecraft Creative Style Data

Add data or augmentation that explicitly teaches non-CityJSON Minecraft building grammar:

- procedural roofs
- towers
- dormers
- balconies
- arches
- bridges
- overhangs
- fantasy/castle/tree-house-like shapes
- multi-wing structures
- non-rectangular footprints

Success gate:

```text
At least one new training/evaluation set is tagged as creative/procedural/synthetic-minecraft-style.
It is evaluated separately before being mixed into native fine-tune data.
```

### Deliverable E: Stronger Model Experiments

Do not only scale the current model blindly. Run model changes in this order:

1. Current pipeline improvement:
   - better decode thresholds/top-k policies
   - continuity-aware selector
   - hole repair
   - refiner loss improvements

2. Dedicated repair/refinement model:
   - input: broken/generated occupancy
   - output: closed, building-like occupancy
   - trained using synthetic damage on clean native/procedural buildings

3. Alternative generator:
   - latent/VQ token Transformer over structure tokens
   - masked denoising Transformer for 3D structure
   - possibly diffusion-like iterative repair/generation

4. Parameter scaling:
   - increase model size only after metrics and data expose useful complexity
   - compare small/medium/large models with the same creative/continuity metrics

Success gate:

```text
Larger models must beat the current route on visual quality and new metrics, not only training loss.
```

## Recommended Execution Plan

### Phase 1: Fix Evaluation and Rendering

- Keep the new height/depth diagnostic gallery as a default output.
- Add wall/roof hole and silhouette/height complexity metrics.
- Produce a before/after report for current formal vs cleaned outputs.

### Phase 2: Repair Current Outputs

- Implement conservative hole repair variants.
- Run variants on current selected samples first.
- Choose a default only if visual galleries improve without over-solidifying buildings.

### Phase 3: Make the Selector Creative

- Add creative metrics to selection.
- Lower over-reliance on bbox-fill regularity.
- Select diverse batches instead of only nearest-to-target batches.

### Phase 4: Add Creative Minecraft Data

- Generate procedural Minecraft-style building structures.
- Keep them labeled separately.
- Use them for pretraining/repair training first, then ablate native fine-tune.

### Phase 5: Train Better Models

- Train a repair/refiner model before a completely new generator.
- Then try latent/VQ Transformer or masked denoising Transformer.
- Scale parameter count only after Phase 1-4 gates exist.

## Practical Next Task

The next concrete task should be:

```text
Implement and run a structure-quality evaluation pass for current generated samples:
1. wall/roof accidental hole metrics
2. silhouette and height-map complexity metrics
3. before/after report comparing formal vs cleaned outputs
4. contact sheets using diagnostic rendering
```

This gives the project a reliable target before spending more GPU time on larger models.
