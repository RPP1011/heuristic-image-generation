# Learning a local surface for each shape ID

[Protocol](DISTANCE_PROTOCOL.md) · [Weights](../run/assembly_distance.npz) · [Training](distance_fit.py) · [Validation](../run/assembly_surface_val.json) · [Held-out results and traces](../run/assembly_surface.json)

## What the weights mean

A [20-byte program](LOCAL.md) supplies five boxes and five prototype choices from the original 64-pattern vocabulary. The [original mesh exporter](MESH.md) put the surface at 20% of each smoothed density peak. Diffuse regions could expand into solid blocks. Raising that threshold could break thin supports.

The new [fitting code](distance_fit.py) reuses the assignments of 10,240 pieces from 2,048 training objects. Reconstruct each object's visible cell centers from six simulated depth views and split them with the same deterministic tree. Within each piece, put the axes back into the order used for fitting. Evaluate a 12³ lattice spanning the box. The target at each lattice point is .78 minus the distance in original voxel units to the nearest observed cell center, clipped to ±1.5. Positive means close to the observed surface. Because sparse depth samples do not identify a solid interior, this is a signed margin around observations. Its sign should not be interpreted as true solid occupancy.

For each ID and lattice site the archive stores the mean margin and three ridge coefficients on centered log₂ widths with penalty 8. Each number is a signed byte in steps of 1/64. The mean alone takes 110,592 bytes across all IDs. The archive also contains quantized width centers, per-ID support counts and an aggregate model that ignores ID. The optional width predictor rounds the mean log widths to eighths for replay. The 20 bytes describe one object and exclude all shared weights, user commands and traces.

**The simple predictor won on validation.** With three subdivisions per voxel and a level of −.15, mean-field F1 reached .850, the width-dependent model .839 and the aggregate .571. The same mean fields scored .810 at level zero and .670 at +.15. Keep the mean per ID. For each prediction, [resample](distance.py) the lattice in world-axis order. Lower the level as needed to retain at least one interior sample. Fill enclosed cavities, clip to a narrow band and quantize to 256 values with the isosurface between levels. The quantization avoids a degenerate marching-cubes case observed with exact zeros in development. The trace gives each ID, training count, peak, trial levels and changes.

## Where to add material

[Local repair](level_sets.py) starts with the −.15 level. If parts are separated, try −.23, −.32, −.44 and −.58. Keep the least relaxation giving the fewest face-connected groups. Using the whole widened field increased single-body validation cases from 9 to 18 out of 24, but dropped F1 to .802.

For a local alternative, contract each original connected region to one vertex. Build a six-neighbor graph only over extra cells available at the chosen level. Starting with the largest component, find shortest paths to reachable islands. Add the path cells and a two-subcell neighborhood clipped to the candidate support. Leave the rest unchanged. Validation F1 reached .852 and 18/24 remained connected. This rule can accidentally bridge genuine gaps. It can also leave a long gap when the predicted support never spans it. It is a geometry heuristic with learned inputs.

[Full observation control](ray_solid.py) retains all observed depth cells, uses local tangent estimates and looks for corroborating depth ranges. Validation F1 was .954 against .946 for a thin Gaussian and .662 for a broader Gaussian. These methods use more information than a 20-byte object. They illustrate the cost of compression and smoothing. None use names or segmentation labels to fit the surfaces.

## Held-out results

**For a connected rest mesh, try the original dictionary with a tighter cutoff and local repair. For placing the visible edit, try the new margin weights with repair.** Keep the original point decoder for the best match to the sampled shape. The improved mesh gives editable faces, but the test found no advantage over points for visible edits.

All 128 new ShapeNetPart objects used the same program across methods. These are eligible test ranks 1409–1536 after identity exclusions. Row IDs in the figures refer to the underlying dataset and can be higher. We used 1,024 samples for six simulated 32² depth observations in a supplied coordinate frame. The remaining 1,024 samples provided targets and simulated clicks. This is a geometry-assisted test with known alignment. It does not establish recovery of 3D shapes or semantic parts from photographs.

| Decoder | 3D F1 ↑ | Mean distance ↓ | One body ↑ | Mean bodies ↓ | Detached area ↓ | Projection ↑ | Shifted silhouette ↑ | Visible edit ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Points | .9017 | .0429 | — | — | — | .7079 | .6903 | .5462 |
| Filled boxes | .6043 | .0913 | 124 | 1.03 | .0009 | .5579 | .5735 | .4430 |
| Original density .20 | .7399 | .0684 | 54 | 2.18 | .0971 | .6246 | .6412 | .5115 |
| Adaptive density band | .8159 | .0611 | 59 | 2.08 | .1305 | .6437 | .6509 | .5249 |
| Density .50 | .8435 | .0554 | 26 | 3.14 | .1787 | .6760 | .6652 | .5323 |
| Mean margin | .8353 | .0577 | 47 | 2.48 | .1586 | .6690 | .6713 | .5432 |
| Mean margin with repair | .8356 | .0576 | 91 | 1.48 | .0526 | .6700 | .6727 | .5440 |
| Density .50 with repair, exploratory | .8462 | .0550 | 95 | 1.40 | .0259 | .6799 | .6692 | .5349 |

Each mesh uses three subdivisions per cell. The [earlier 46/128 count](MESH.md) used four subdivisions on other identities. No extraction fell back to the original field here. A body is a vertex-connected surface in the combined rest mesh. Detached area is the fraction outside its largest component by area. Neither measure certifies printability. F1 uses tolerance .08 and mean distance is symmetric. Both use 2,048 area-weighted samples from the combined surface. Projection compares these samples with the reference under the same point renderer.

For the last two columns, a simulated click near the center of the largest annotated region gives the [group selector](EXPAND.md) a location. It emits one five-bit command from the decoded points, reused across all decoders. Move the selected pieces 4/32 along X toward the center according to the click side. Compare with the corresponding move of the annotated region. Labels are confined to the evaluation task. The [triangle renderer](triangles.py) depth-tests all five nodes in three oblique views. Report mean intersection over union for the full silhouette and for visible selected pixels alone. The reference point renderer expands sample support whereas triangles use one ray per pixel. Point versus mesh differences include that rendering choice.

### What drove the improvement?

- **Tightening the cutoff explained most of the gain in shape accuracy.** Density .50 alone beat the original by .104 F1, but only 26 meshes stayed in one piece. The repaired margin improved F1 on 118/128 objects over the original, by .0958 on average [95% interval .0781, .1143]. It trailed density .50 by .0079 [.0011, .0150].
- **The paths mainly fixed connectivity.** They added cells in 64 cases and converted 44 disconnected margin meshes to single bodies, with no losses in the reverse direction. The gain was .344 [.266, .430] in single-body fraction and .00034 [−.00065, .00140] in F1. Filled boxes illustrate why maximizing connectivity alone would be misleading.
- **The margin model helped localize edits.** With repair it improved projected silhouettes by .0453 [.0368, .0537] over the original, winning on 115/128. Shifted silhouettes improved by .0314 [.0222, .0404] and visible edits by .0325 [.0239, .0410]. Compared with density .50, gains were .0075 [.00009, .0147] and .0117 [.0032, .0200]. These passed the protocol, narrowly for shifted silhouettes. The visible edit difference versus points was −.0022 [−.0095, .0048].

[Follow-up code](repair_control.py) · [Paired results](../run/assembly_repair_control.json)

After seeing those results we gave density .50 the same path search at .42, .33, .21 and .07 of peak. This reuses the existing dictionary without fitting new weights. On the same identities, density repair beat repaired margins by .0106 [.0038, .0177] F1 and .0099 [.0032, .0165] projection, with .0267 [.0038, .0498] less detached area. The four extra single bodies were inconclusive [fraction difference −.063, .125]. Shifted silhouette changed by −.0035 [−.0104, .0037] and visible edit by −.0091 [−.0163, −.0015]. This comparison is exploratory. Intervals throughout use 10,000 paired bootstrap samples of whole objects with seed 573, without a multiple-comparison correction. These results do not warrant a larger training run.

### Inspect successes and failures

![Three rest meshes per object with selected pieces in orange](distance_examples.png)

On chair 1482, the margin method connects the back and seat assembly, but the legs remain uneven. On 1537 it raises F1 from .384 to .828 and visible edit overlap from .447 to .589. On 1511, it connects three bodies while reducing F1 from .789 to .646 and edit overlap from .534 to .432. The [six-object gallery](distance.png) shows the translated command across three views at evenly spaced ranks of F1 change, including both extremes.

### Replay

From `latent_programs` with Python 3.12, generate the examples from published programs and weights without downloading the source observations.

```bash
python -m pip install -r joints/requirements.txt -r assembly/requirements.txt -r assembly/mesh_requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
chair=3f4846d7ab07fdf8e55c28f255979d077a98308c
python -m assembly.mesh --ranges "$chair" --surface density_repair --sub 3 --pieces 01000 --out cache/assembly/chair
python -m assembly.mesh --ranges "$chair" --surface repair --sub 3 --pieces 01000 --shift -4 0 0 --out cache/assembly/moved
python -m assembly.distance_board
python -m assembly.distance_examples
python -m unittest discover -s assembly -t .
```

The [example script](distance_examples.py) writes `cache/assembly/surface_examples.zip` with GLBs, rest OBJs, three-view PNGs and JSON traces. Read each mask from part 4 to part 0. The GLB keeps five independently addressable nodes even when the combined OBJ is connected. A local move changes node transforms and omits the OBJ. Use `--surface old` for the original default.

To reproduce the evaluations, use the [pinned data](fetch.py) subject to its source terms. The optional fit between fetching and validation is `timeout 290 bash assembly/distance_job.sh` using the committed [source dictionary](../run/assembly_local.npz). The reference gallery stays local.

```bash
python -m assembly.fetch
python -m assembly.ray_solid
python -m assembly.distance_val
python -m assembly.distance_eval --confirm
python -m assembly.repair_control
python -m assembly.distance_board --references
```

**Incremental cost.** One bounded Runpod CPU fit on 8 vCPUs with 16 GB RAM, at $0.28/hour. Creation to confirmed exit was at most 55 seconds, approximately $0.0043 at list price before billing adjustments. Evaluation and export ran locally. The 225,875-byte fitted archive has SHA-256 `5446c52b36c96597f9e6c0bfc9621a896a7a12731986cdb6d4ef0e3ea2da4fe3`.
