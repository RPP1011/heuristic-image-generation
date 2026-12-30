# What does a shoe generator learn from one view?

This non-neural generator learns a joint distribution over five separately editable components of 64 × 64 shoe images. We chose the component definitions. The fit learns the directions within them, how they vary by style, and how they co-vary. A successful edit shows control of an image statistic. Identifying the physical cause of a real photograph requires stronger evidence.

Run `python build.py` with NumPy installed and open `factor_lab.html` offline. In **Swap components**, pick which layers to take from B. In **Target a trait**, compare the solver with all components unlocked to one limited to the component assigned to that trait.

![Six categories, each with two generated shoes followed by five single swaps](swaps.png)

Each column after B takes just the named component from B and leaves the rest of A intact. Seeds are 123 and 125 in every category. Look for missing straps, grain and patches that become indistinguishable from the background.

## What one view hides

On a white background a pixel can be bright because it belongs to a pale shoe, because the shoe covers only part of that pixel, or because it is strongly illuminated. Our geometry measurements infer foreground weight from mean RGB brightness g using `clip((0.97 - g) / 0.23, 0, 1)`. They therefore change when we recolor a shoe.

In [the swap test](benchmark.py), all unedited layers were bit-identical in 46,080 single-component swaps. Across 9,216 pigment swaps, only 61.8% kept all six position and shape statistics within 0.15 validation standard deviations. The corresponding fractions were 67.9% for shading, 77.5% for material response and 67.2% for texture. The internal silhouette stayed fixed in every one of these four groups.

[The background experiment](backgrounds.py) isolates that ambiguity with a separate set of 1,536 synthetic pigment swaps. For each shoe it renders two 8-bit images with identical foreground, illumination and pose. With the compositing rule `I = alpha * surface + (1 - alpha) * background`, subtracting the black render from the white one gives `1 - alpha` before rounding. We average the three channels and measure against the renderer's known opacity mask.

| Estimate | Mean absolute opacity error before editing | Swaps with apparent area change over 5% of true area |
|---|---:|---:|
| White only, brightness heuristic | 0.015864 | 434 / 1,536 |
| White and black, paired subtraction | 0.000019 | 0 / 1,536 |

These [results](model/backgrounds.json) compare a particular heuristic with a known compositing equation. The second observation recovers the projected mask under controlled conditions. It tells us nothing about the hidden side of the shoe. Even with a perfect mask, different pigment and lighting combinations can give the same RGB values. A stronger test would use the same objects under known changes of view and lighting, fit on a subset of those images, then predict withheld views and light settings with object parameters held fixed.

## How the model works

| Component | Coordinates | Definition |
|---|---:|---|
| Geometry | 28 | PCA of a 32 × 32 signed distance field from an estimated silhouette |
| Pigment | 15 | A brightness intercept, two mean chroma offsets and 12 spatial chroma coefficients |
| Shading | 2 | Fitted horizontal and vertical brightness slopes |
| Material response | 3 | Log contrast and two log detail amplitudes with regularized catalog tag offsets |
| Texture | 24 | PCA of the normalized brightness residual, plus independently drawn noise in two frequency bands |

The fit uses k-means for style selection and a regularized joint Gaussian within each style. A style also supplies probabilities for seven material groups. [Tag assignment](data.py) uses the first matching group when several materials are listed. [Rendering](factors.py) combines the surface layers, clips colors and blends with the backdrop using the silhouette. These are image-space approximations. For example, the texture residual can contain seams, shadows and highlights. Individual PCA directions need not correspond to named parts.

## How much independent control did we get?

Each trial requests a change of +0.60 or −0.60 within-style standard deviations in one measurement. Every measurement, including the target, must finish within 0.15 of its goal. We used one source per style, a separate 256 draws per style for calibration and both directions of every trait. The new solver uses damped finite differences with a second local estimate for difficult cases and a step budget of three in standardized coordinates.

| Allowed coordinates | 12 measurements | 16 measurements |
|---|---:|---:|
| [Previous generator](../shoe_disentanglement/README.md), 16–28 | 2,985 / 3,168 (94.2%) | 2,553 / 4,224 (60.4%) |
| New generator, assigned component only | 4,651 / 5,856 (79.4%) | 4,768 / 7,808 (61.1%) |
| New generator, random 16–28 dimensional subspace | — | 5,185 / 7,808 (66.4%) |
| New generator, all 72 | 5,825 / 5,856 (99.5%) | 6,611 / 7,808 (84.7%) |

The 12 measurements cover position, spread, tilt, bend, brightness, two color axes, contrast and two brightness gradients. The extended set adds area, edge strength, color range and skew. [Assignments](edits.py) route color and brightness to pigment, gradients to shading, contrast and edge strength to material, and the remaining shape measurements to geometry. Texture participates in swaps and unrestricted edits.

The 84.7% result depends heavily on allowing compensating changes. Even unrestricted, red versus blue passed only 35.5% and color range 36.3%. [Reducing the edit space](capacity.py) uses one random orthonormal subspace per style on the same inputs. It does not retrain a smaller generator. The earlier model had 132 styles versus 244 here, different calibration draws and slightly different solver regularization. The comparison cannot attribute a gain to factorization alone.

## Sample distribution

We used the earlier product-ID split of [UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) by Aron Yu and Kristen Grauman for academic, non-commercial research. Color variants of a product stay together. The six categories supplied 23,571 fitting, 3,037 validation and 2,946 test images. The search evaluated 240 combinations per category of style count, edge steepness, contrast and detail gain. This exploratory comparison reuses the previous test split. Original photographs are excluded.

Three sets of 512 samples per category gave zero exact training-image matches in 9,216 draws. Lower scores are better in both columns. The first compares [pixel and gradient distributions](../shoe_generator/score.py). The second averages absolute errors in the off-diagonal correlations between the 16 measurements.

| Sampling method | Distribution distance | Correlation error |
|---|---:|---:|
| Earlier generator | 0.020146 | — |
| Joint | 0.017289 | 0.06740 |
| Shuffle components within styles | 0.017159 | 0.06980 |
| Shuffle across each category | 0.016936 | 0.08585 |

Shuffling improves the first score slightly while making measurement relationships less realistic. Neither score establishes visual fidelity. [Material overrides](model/materials.json) had correlations of 0.63 and 0.59 with real category-centered detail amplitudes across 29 supported category and tag groups. These are associations. The original catalog images do not show the same shoe remade in controlled materials.

## Reproduce

From this folder, with NumPy and Node.js installed, run the following against the bundled [weights and results](model/). The JS tests exercise all categories with a simulated DOM and compare outputs to PyTorch fixtures.

```sh
python report.py
python test_model.py
python backgrounds.py
python swaps.py  # optional, needs ImageMagick convert and DejaVu Sans
```

For a fresh fit, start at the repository root and use a separate copy so the supplied results stay intact. The preparation script downloads the dataset archives. Training and evaluation used PyTorch 2.7.1 on an RTX A4500. Numerical results can vary across devices.

```sh
python -m pip install -r shoe_generator/requirements.txt
cp -r factorized trial
mv trial/model trial/reference
cd trial
python data.py
python train_blocks.py --out model
python benchmark.py
python material_check.py
python edits.py
python capacity.py
python calibrate.py
python report.py
python build.py
python test_model.py
python backgrounds.py
```
