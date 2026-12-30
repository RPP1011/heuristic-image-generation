# From geometry programs to color images

Open [shoe_studio.html](shoe_studio.html) offline. Start with **New variation**, or pick a base shape and try each of its three surfaces. Changing color keeps the shape fixed. The silhouette toggle makes it easier to compare geometry. Export saves the current 64 × 64 view.

![First 32 color draws in seed order](generated.png)

## What the generator does

The non-neural pipeline assembles new outlines from learned disk programs and borrows appearance from real shoes. It is an exemplar-based generator. Stitching together surface regions can preserve recognizable patterns and branding, and visible seams remain. The first 32 outputs above include broken heels and straps.

1. [Sample a program](sample.py) with the earlier [grammar](../shoe_grammar/README.md). A random group of similar training silhouettes supplies a three-product target and a separate pool of donors. Greedily combine matching components, at most one per donor. This step uses the earlier discrete grammar. It bypasses the more elaborate [parameterized interpreter](../parametric/README.md).
2. [Learn the join](contour.py) as an inside/outside decision for pixels near a boundary. A 512-leaf regression tree predicts occupancy from oriented neighborhood counts on the union of disks. It learns from 348,800 sampled pixels across 13,846 training products. Choose an occupancy threshold on validation products. This operator can soften scallops and can close small holes.
3. [Build a surface](paint.py) using two of the six nearest training silhouettes. Match horizontal mass ranks and vertical extents to transport color, shift both palettes toward each other and find a low-cost seam by dynamic programming. Both products contribute substantial visible detail. A seam can divide markings or join incompatible parts.
4. [Learn recoloring](recolor.py) from photos of the same product in different colors. Ridge regression learns how local brightness and color modulate a requested shift in mean RGB. The model is linear in products of features and color shifts. It applies zero correction at zero shift. The balanced option averages this model with a direct color shift.
5. [Fit shape controls](assets.py) separately for each starting silhouette. PCA on column displacement and thickness differences to 48 nearby training masks supplies two continuous deformation directions. These controls affect both outline and color together. Their meaning changes with the example. Extreme edits can clip an edge.

The browser contains 48 generated base shapes, three precomputed two-donor surfaces for each, fitted shape directions and recoloring weights. It samples combinations and applies edits locally. Making an entirely new base program requires the Python sampler and training data.

## What helped?

The same product-hash split as before gives 13,846 training, 1,742 validation and 1,759 test products. The masks from the new color loader matched every previous training, validation and test mask exactly. The test split has been used in earlier experiments. Treat the numbers as exploratory, particularly given the rendering change described below.

### Reconstruct a held-out outline, then paint it

The model receives a disk program derived from a held-out mask. The color donors always come from training. Geometry is evaluated both before painting and after extracting a mask from the rendered RGB image using the original foreground threshold and closing. A separate ridge classifier trained on brightness and horizontal and vertical gradients of real training photos measures balanced accuracy across six categories. Labels enter only for evaluation. This is evidence of category information, not human judgments of realism.

| Method | Mask IoU before painting | Mask IoU after painting | Balanced accuracy |
|---|---:|---:|---:|
| Real catalog image | — | 100% | 86.8% |
| Direct disk union | 94.60% | 94.29% | 80.2% |
| Validation-tuned Gaussian blur and threshold | 95.29% | 94.80% | 80.7% |
| Learned join with aligned surfaces | 95.70% | 95.21% | 80.9% |
| Learned join with flat fill | 95.70% | 95.66% | 75.5% |
| Learned join without texture alignment | 95.70% | 95.20% | 81.5% |
| Learned join with random training donors | 95.70% | 95.32% | 73.5% |

The learned join beats the tuned blur by 0.41 percentage points after painting. A paired bootstrap by test product gives a 95% interval of +0.39 to +0.44 percentage points, conditional on this pipeline. Selecting similar donors helps recognition more than the learned join. Texture alignment has no demonstrated recognition advantage. It is included for geometric correspondence when moving details onto a different outline.

In the [initial render](initial.json), symmetric edge blur spread color outside the silhouette. Post-render overlap dropped to 89.17% for the learned join, below the fixed smoother at 89.55%. We inspected this result, restricted the softened edge to the foreground, and reran all methods on the same products. The classifier and IoU results above are from this second run. See [outline measurements](contour_scores.json) and [final measurements](metrics.json).

![Rows show hard union, blur, learned join, flat fill, no alignment, and random donors](comparison.png)

The same eight test outlines appear in each row. From top to bottom the methods are disk union, fixed smoothing, learned join, flat fill, unaligned surfaces and random donors. The first three rows use identical donor IDs.

### Recolor a product

The [paired benchmark](color.json) uses up to one pair per product. It selects pairs with at least 90% mask overlap, at least 100 shared interior pixels after erosion and appreciable color change. There were 1,568 training pairs, 192 validation pairs and 193 test pairs. All methods receive the target mean RGB of the common interior. The task is to predict its appearance from the source photograph. The benchmark uses matched interior pixels, so it does not measure automatic palette selection or newly generated shapes.

| Method | Mean absolute RGB error, 0–1 | Absolute contrast error |
|---|---:|---:|
| Uniform target color | 0.1174 | 0.1446 |
| Direct RGB shift | 0.1274 | 0.0445 |
| Learned response | 0.1060 | 0.0756 |
| Equal mixture | 0.1113 | 0.0572 |

The learned map lowers pixel error by 16.8% versus a direct shift and wins on 83.9% of pairs. It smooths detail. The mixture is the default because it recovers some contrast while lowering pixel error versus the shift. Contrast here is the standard deviation of mean-channel intensity.

### Generate without a test outline

All 384 new draws were distinct. Zero were byte-identical to a training photo or matched an entire training mask. The first donor supplies 33.5%–66.4% of the foreground by blending weight. The more similar of the two donors has a mean mask IoU of 91.2% with the output. This is a close recombination of familiar shapes, and exact-match checks cannot establish originality. The 1,759-product results above apply to reconstruction, not unconditional generation.

## Reproduce

The committed HTML is self-contained. To exercise its renderer and event handlers without source photos, use Python, NumPy, SciPy, Pillow and Node.js. The smoke test uses a simulated DOM. It compares the first 32 base outputs with the Python render and tests all 144 surface choices. It does not verify layout in a browser.

```sh
python build.py
python check.py
```

For the full experiment, use a separate fresh checkout because outputs are regenerated. From this directory, run the following with Python 3.11 or 3.12, a C++17 compiler, Bash and Node.js. The script downloads the catalog archive. No GPU is required. The original run used both a local CPU and a RunPod CPU, and verified mask equality between them.

```sh
python -m pip install numpy scipy pillow scikit-learn
bash reproduce.sh
```

After setup, use `python sample.py --seed 42`, then `python paint.py`, `python assets.py` and `python build.py` for a new batch. The [committed batch](all.json) uses seed 89471. The [tree](join.npz) and [color coefficients](color.json) are included. The raw images and dataset caches are excluded.

The data are [UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) by Aron Yu and Kristen Grauman, for academic, non-commercial research.
