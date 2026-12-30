# Larger neighborhoods around frozen cluster 104

This experiment asks whether windows that match a single frozen anchor recur in distinct larger visual layouts. The clustering uses only the surrounding pixels and an anchor confidence bonus. The rank-five generator learns the entire neighborhood, including the center, jointly. It has no labels, predefined object geometry or retrieval path.

## Training population

The inputs are the frozen round5 context assignments for train, their training boxes, the training manifest and the corresponding source grayscale photographs. Take matches to ID 104 with cosine at least 0.68, requiring that a square four times the anchor side fits fully in the image. This yields 504 windows from 183 photographs. Resize the larger square to 128 × 128 with the 32 × 32 anchor at its center. This excludes near-border cases and favors high-confidence existing matches. Training used no other splits.

## Discovering the modes

Center and scale the intensity over pixels outside the central square and zero the interior before describing the layout. The descriptor combines unit-normalized brightness grids at resolutions 8 and 16, a signed bandpass grid, fine-scale log edge energy and directional contrast. The last three maps use 16 × 16 cells. Channel weights in that order are 0.8, 0.8, 0.85, 0.65 and 0.85. Concatenate and unit normalize. The mask is applied after resampling, so interpolation at the edges may involve a few neighboring source pixels.

Each candidate votes with its 20 nearest other-photo matches, one vote per photograph. Ranking adds 0.4 times the excess anchor score above 0.68 to the layout cosine. The candidate descriptor gets 20% weight and the vote mean gets 80% to form a normalized seed. Select six seeds by agreement plus anchor confidence, discounting similarity to earlier seeds. Eight refinement passes assign each window to its closest layout center, select up to 20 best members per center from distinct photos and normalize the new mean. This gives six appearance modes by design. Their number is a modeling choice. A recurring lighting or background pattern can also form a mode.

Each mode retained 20 distinct photographs. Their 120 windows are disjoint across modes, from 107 photographs overall. Mean pairwise context cosine within each selected group ranged from 0.203 to 0.367. The largest cosine between two learned centers was 0.565. These are in-sample descriptions of selected members.

## Fitting and generating larger samples

1. Standardize each whole patch by its own brightness mean and a contrast scale equal to the square root of variance plus 36.
2. Register each member to its mode average by dense Farnebäck flow, smoothing displacements and limiting them to seven pixels. Recompute the average of aligned members and repeat once.
3. Jointly fit five principal components over aligned appearance, two displacement maps divided by six, centered mean brightness scaled by 0.70, and centered log contrast scaled by 70. The five components capture 49–58% of the joint training variance depending on mode.
4. Draw five independent standard normal values, clamp each to ±2 and scale by 0.75. Apply learned loadings and mean, invert the generated displacement field by fixed-point iteration, restore brightness and contrast and round to uint8. Generation uses only fitted parameters. Seed 6104 produces 16 draws per mode, with no selection.

The samples preserve some broad layouts and central features. Outer detail often looks doubled or blurred, especially where positions vary across training members. There is no guarantee that any mode corresponds to a particular semantic class or a complete object. Independent evaluation is needed.

## Artifacts and checks

- samples.npz stores images with shape (6, 16, 128, 128) and members with shape (6, 20). Each member indexes a row of round5/work/train_boxes.npy. A value of −1 denotes unused padding. All rows are populated in this fit.
- weights.npz contains the per-mode means, rank-five loadings and surrounding descriptor centers. The generator reads only the first two.
- stats.json contains training diagnostics. tests.py verifies distinct training sources within mode, disjoint assignments, exact seeded replay, distinct draws, sensitivity to seed and invariance to perturbing the central square after resizing.
- Nearest eligible training-window pixel RMSE across the 96 draws had minimum 14.01 and median 37.46 on the 0–255 scale. This rules out exact whole-window copies in this set. It cannot rule out partial resemblance or memorization.

From part_discovery with the original source photos and frozen round5 inputs, run

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round6/neighborhood/run.py
python round6/neighborhood/tests.py
```

For new draws without source photos, run

```python
from round6.neighborhood.run import load, sample
images = sample(load(), n=16, seed=6105)
```
