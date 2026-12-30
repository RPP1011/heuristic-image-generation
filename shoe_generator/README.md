# Shoe Lab

Generate 64 × 64 RGB shoes, inspect the local model for a pixel and run new rounds of per-category model selection. All accepted checkpoints, the shared patch dictionary, training history and held-out results are in run/. No original photos are needed for inference. Use for academic, non-commercial research.

## Start here

The companion shoe_lab.html is self-contained. To rebuild it locally, install NumPy and run `python viewer.py` from this directory, then open shoe_lab.html. The browser samples locally without a server. Its pseudorandom sequence differs from Python's. Use the browser for the examples below. Save PNG writes the original 64 × 64 image.

1. Set seed 123, click Heels and select PC 1. At style 26 the three thumbnails vary only that coefficient, holding the others and all random texture draws fixed. The mean foreground RGB goes from (186, 46, 45) to (108, 105, 100). The bounding box remains 36 × 44. A foreground pixel has at least one channel below 220. This threshold is for measurement only. Identical box dimensions allow interior changes.
2. Select Sneakers and PC 2 at the same seed. In style 20 the box changes from 55 × 35 to 59 × 42 as the shoe lightens. Adjacent values are correlated by construction. Directions are local to a style, sorted by descending variance. Signs are arbitrary across refits. A style change resamples the initial coordinates for that seed in the new basis. Reset restores the current style's original coordinates.
3. Tap the large shoe to inspect the final pixel. The model adds a fitted luminance correction and random texture to each channel of the upsampled 32 px result, then clips. The display rounds the base and final values independently. Turning off patch correction bypasses the corrections and texture in both passes. The shape field still contributes at 32 px. The inspector shows the last pass only. The gallery always shows full default samples.

The direction plot is reproducible using `bash compare.sh` with Node, ImageMagick and DejaVu Sans after building the viewer. The optional `node check.cjs` test uses stub canvas and form elements to exercise the viewer math, seed reset, toggles and per-pixel identities. It prints box widths, heights, foreground counts and mean RGB for selected sweeps.

## Python

The training run used Python 3.11, torch 2.7.1+cu126, numpy 2.2.6, pillow 11.0.0 and scipy 1.17.1 on an RTX A4500. Torch supplies tensor math, resizing and linear algebra. There are no neural models, gradient updates or pretrained embeddings. CPU execution is supported in code and can be slow. Use a compatible PyTorch build for your hardware.

```sh
python -m pip install -r requirements.txt
python generate.py --seed 123 --out shoes.png
python generate.py --label 1 --seed 11 --count 6 --stage smooth --out heels.png
python results.py
```

Labels 0–5 are sneakers, heels, ankle boots, flat sandals, knee-high boots and flats. For matching Python ablations keep label, count, seed, temperature, device and checkpoint fixed. The generator offsets the input seed by 100 per category. Stages coarse, mid, smooth and full show the first render, first refinement, both with local residuals disabled and full output respectively. Use --scale 1 for native resolution.

## Fitting and continuing

Training and evaluation need the original data. The authors limit UT Zappos50K to academic, non-commercial use. See [dataset and terms](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/). Credit Aron Yu and Kristen Grauman, *Fine-Grained Visual Comparisons with Local Learning* (CVPR 2014) and *Semantic Jitter: Dense Supervision for Visual Comparisons via Synthetic Images* (ICCV 2017).

```sh
python fetch.py
python prepare.py
python test_resume.py
python train.py --out fresh --rounds 16
python evaluate.py --out fresh
```

For additional trials on the saved model, first recreate the data with fetch.py and prepare.py, then use the following commands. The trainer checks a digest of all arrays and the dictionary. If preprocessing differs, use a fresh directory. Keep the original run untouched.

```sh
cp -r run more
rm more/metrics.json
python train.py --out more --rounds 5
python generate.py --folder more --out more.png
```

Each invocation adds rounds. A fresh run also fits round zero. Each trial refits a candidate per class from a fixed fitting partition. This is incremental model selection on fixed data. New images or a new scoring rule need a fresh run. Each category must improve its fixed validation score by more than 0.000001. On resume a candidate must also beat the recomputed incumbent. Nonfinite scores fail. Checkpoint writes are atomic and precede atomic publication of the history and active map. Use a single writer per directory. A failed round may leave unreferenced candidate files. All previously published checkpoints survive. To roll back in a copy, set the relevant active filename and use that copy for inference only. Resume training from a consistent history. Keep final evaluation data separate from future tuning.

## How it works

- prepare.py groups filename prefixes before the first period to keep product variants together. SHA-256 of that ID modulo ten assigns buckets 0–7 to fitting, 8 to validation and 9 to testing. Each class is capped at 5,000/600/600 before mask filtering. White padding preserves aspect ratio. The foreground mask uses a channel below 237, closing and a minimum size. An extended color field avoids dragging white into the shoe as edges move. The silhouette uses signed distance to the boundary.
- fit.py clusters the 16 px shape and RGB fields with k-means. It keeps groups with at least rank + 3 observations. Each style stores its mean, probability and PCA directions with empirical standard deviations. Later candidates add a 32 px distance field and brightness residual sharing the same coordinates. Axes are quantized to signed bytes with separate scales. Each coefficient is standard Gaussian at temperature one. There is no retrieval of whole training examples.
- For each 2× pass a shared bank of 192 centroids is fitted to normalized, center-subtracted 5 × 5 grayscale neighborhoods. Each local regression predicts the 2 × 2 luminance residual relative to bilinear interpolation. A covariance factor adds correlated Gaussian variation to those four values. Local contrast and gain scale both terms. Near-white parent pixels suppress texture. The 32 px result blends in a direct field render, with weight 0.82 for fine models or 0.35 otherwise. The final pass uses only upsampling and local residuals. See engine.py.
- train.py tests cluster count, rank, patch gain, texture amplitude and edge sharpness. Sixteen rounds accepted 30 of 96 category proposals. Rounds 9–16 offered finer fields. Heels and both boot categories retained them. Later rounds use seeded random settings. Repeated validation selection can overfit. The initial development run used visual samples to refine texture suppression before the reported experiment. A post-run change preserves recorded incumbent scores across floating-point drift on resume.

## Measurements

23,571 fit images, 3,037 validation images and 2,946 test images across six categories. Validation uses 384 generated images per category. The test uses three draws of 512 images per class and method, with fresh random projections and seeds. Score.py computes the mean absolute difference over 100 quantiles, then equally averages four feature groups and the six categories. The groups capture thumbnail RGB, color differences, pooled gradient strength and summary statistics. See score.py for weights. Each test partition is reused across the three draws.

| Method | Distribution distance ↓ | Pixel spread | Mean absolute vertical difference |
|---|---:|---:|---:|
| Initial single Gaussian, no patch gain | 0.05562 | 0.0851 | 0.0151 |
| Selected shape and color, no patch gain | 0.04680 | 0.0941 | 0.0166 |
| Selected with regression only | 0.02997 | 0.1088 | 0.0228 |
| Selected with regression and texture | 0.02015 | 0.1104 | 0.0326 |
| Real test images | — | 0.1114 | 0.0307 |

The last three generator rows share styles and global coordinates for each draw. The last two also use the same regression weights. Added texture can help this metric simply by matching edge statistics. Mean vertical differences overshoot real data. The score for tall boots worsened from 0.01248 to 0.01446 with texture. Sandals often lose straps, silhouettes can blur together and texture may look grainy. These distances do not measure realism or establish semantic independence.

No exact same-category 8-bit training matches occurred among 9,216 full samples. Near-memorization remains possible. metrics.json includes median nearest-training-image RMSE per category for the first draw and real holdout, component distances, spread and rejection tests for blank images. The real row compares the test set with itself and its distance carries no information. This experiment uses a different dataset and metric from the earlier Fashion-MNIST model.
