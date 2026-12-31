# Can calibrated color images reveal a moving part?

This is a separate experiment from [depth-based articulation](README.md). Use both RGB states and their camera poses. At inference withhold depth, alpha, labels, meshes and query images. Use 12 training images per position, then render the inferred moving support to the first four unseen end-state cameras. Neither the shape nor the part has to be recognized by name.

## Decision rule fixed after the laptop and drawer

1. Treat pixels within 2 intensity levels of the per-image median border color in every channel as background. Estimate a 256 × 256 silhouette. Intersect calibrated viewing cones in a 2.6-unit cube centered at the origin. Refine 40 → 80 → 160 cells along each axis. Keep final voxel centers consistent with every in-frame silhouette up to 1.1 pixels and seen by at least six cameras.
2. For each end-state shell voxel, ask if it projects into background more than three pixels from the silhouette in at least one start camera. Alternatively, mark it if mean visible RGB changes by more than 35 in any channel with two or more observations per state. Visibility uses only the estimated shells, allowing two voxel widths of error. Resolve occlusions in a 128 × 128 query image by choosing the closest voxel along each ray and close small gaps.
3. The primary metric is visible moving-region IoU for this combined rule. Compare against direct RGB subtraction between the nearest start and end training camera to the query, labeling the whole estimated object as moving, subtracting the two rendered silhouette masks, and requiring one or two background contradictions without color. Also compare the whole-object end silhouette against the unchanged start hull and the nearest end training view. No estimator gets a query image.
4. Score the end image against its alpha. Inside the alpha mask, label a pixel as moving if the nearest projected dynamic reference surface is closer than the stationary one. Use the supplied end dynamic mesh and start stationary mesh with 200,000 deterministic samples each. Report mesh coverage. Empty unions get zero IoU. Average four views equally, then average the eight remaining objects equally. Report the development objects separately.

## Results

The two training camera sets differ on all ten objects. The closest start/end camera-center pair in each object was 0.050–0.506 scene units apart. Every query camera was at least 0.132 units from any training center after rounding. The reference meshes covered 99.999% of evaluation foreground on average across the eight objects. The four cameras are correlated views of each object. The effective sample is eight objects.

| Predicting moving pixels on unseen views | Mean IoU |
|---|---:|
| Mark all estimated object pixels as moving | .262 |
| Subtract nearest training images in RGB | .264 |
| Subtract projected silhouettes in each query | .321 |
| Background contradiction in two start views | .467 |
| Background contradiction in one start view | .478 |
| **Preselected one-view contradiction or visible color change** | **.461** |

The preselected rule gained .140 IoU over projected silhouette subtraction and improved on seven of eight objects. A paired bootstrap with 10,000 draws over objects gave a 95% interval of .066 to .207. **Color did not reliably help.** Adding visible color differences to the single-contradiction rule improved two of eight objects and changed the mean by −.017 (interval −.035 to +.003).

| Object | Projected difference | One contradiction | Combined | Whole silhouette, end hull |
|---|---:|---:|---:|---:|
| USB | .290 | .570 | .521 | .892 |
| Utility knife | .000 | .119 | .155 | .818 |
| Folding chair | .368 | .581 | .531 | .756 |
| Refrigerator | .043 | .303 | .310 | .939 |
| Oven | .139 | .168 | .165 | .946 |
| Scissors | .712 | .712 | .692 | .858 |
| Stapler | .787 | .849 | .827 | .821 |
| Washer | .233 | .521 | .486 | .908 |

The end hull transferred **whole-object silhouettes** at .867 IoU versus .624 for the unchanged start hull and .692 for copying the nearest training silhouette. The oven shows why this is insufficient. Its outline transferred at .946 IoU while the moving door scored .165. Much of the stationary side was marked as moving. A thin sliding blade can also stay within the original outline.

This screen detects newly occupied space in calibrated studio renders. A stationary surface may appear changed when different camera sets leave different gaps in the two hulls. Color can change with viewing angle, shading or an incorrectly estimated visible surface. These scores do not establish point correspondence, joint recovery, intermediate-state generation or performance on uncalibrated real video. The [depth study](README.md) scores moving **start samples** in 3D, whereas this study scores visible **end pixels** in 2D. The two IoUs have different denominators and inputs.

## Replay

Use the [pinned ArtGS archive](https://huggingface.co/datasets/YuLiu/ArtGS-Dataset/tree/a61f7f5b8ce7e95ca8baf0c25952e36e6bed1c00) via the [range loader](data.py). Run from `latent_programs` with the packages in `joints/requirements.txt`.

```bash
python -m unittest joints.test_photo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m joints.photo --stage
```

The opt-in `--stage` fetches missing required RGB images, camera metadata and scoring references. It skips depth. Omit it to run entirely from cache. Use `--dev` for only the laptop and drawer. The [full JSON](../run/joint_photo.json) records per-camera counts, per-object means and paired differences. The local `cache/joints/photo_comparison.png` labels the first camera IoU for each object. Per-object sheets `cache/joints/photo_<scene>.png` show all four cameras. Columns show query RGB, projected silhouette subtraction, combined prediction and reference mask. Orange denotes moving pixels.
