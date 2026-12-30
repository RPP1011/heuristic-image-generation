# Image-balanced linear ranking

**Question.** Does changing only the readout help localized, sparse positives? The existing calibration set contains 1,021 positive lattice sites. One photo supplies 278 of them. Ordinary pointwise least squares can therefore give that image much more influence than a small target.

## Fitting

Keep the archived embeddings, normalization, offset tables, grid and four image views. For each reachable training image, give each wheel-positive site equal target mass, totaling one across all views. Use a linear score at each site. Minimize mean cross-entropy between that target and the softmax of all 4,100 site scores in the same image, plus a squared weight penalty. This is conditional logistic regression over the possible sites. The gradients increase pressure on high-scoring negatives. There is no neural network or trainable encoder.

For an image with scores *s* and positive set *P*, the data loss after removing the constant log(4100) is

    log(mean(exp(s))) − mean(s[P])

Each feature vector is centered within its training image, which leaves the loss unchanged. The penalty is half the squared norm times 0.25 times the average within-image variance across dimensions. SciPy L-BFGS-B minimizes the convex objective in double precision, then saves float32 weights. Only 50 of the 58 calibration masks contain a candidate. The remaining eight cannot define a positive distribution and are excluded from all new ranking fits. All evaluation images are retained. Scoring uses the maximal uncalibrated linear score. No softmax is needed at inference, and the contributions remain additive. This loss encourages all positive sites and is a surrogate for one-point localization.

## Comparisons

| Key | Features and readout |
|---|---|
| primary | 224 directional coordinates, image-balanced listwise fit |
| center | 56 central coordinates, identical ranking recipe |
| pooled | 224 coordinates with directions pooled, identical ranking recipe |
| balanced | 224 directional coordinates, within-image quadratic fit with positive target 4100 / count(P), zero elsewhere, and matched penalty |
| ridge | Original archived 58-image ridge readout, replayed as a baseline |

The quadratic control isolates the softmax loss from the common target weighting. Its scale is arbitrary for pointing. Do not compare raw scores between readouts. Substantial spatial overlap within each frame limits independent examples to at most 50 positive training frames.

## Reproduction

Run from the extracted wheel relations directory. The original environment and compiled optional accelerator both work. A saved fit and one new photograph suffice for the first command. Batch inference requires the original cached grids and archival predictions plus the blind list and cached grids for those extra IDs. The last command also requires the original targets file.

```sh
PYTHONPATH=. python round2/readout/explain.py example.jpg
PYTHONPATH=. python round2/readout/run.py
PYTHONPATH=. python round2/readout/explain.py
PYTHONPATH=. python round2/readout/run.py --refit
```

Use a copy before refitting, since it replaces outputs. The optional --skip-blind flag reproduces only the original 743 predictions. The weight digest, fitting counts and convergence diagnostics are in fit.json. The prediction file contains normalized x, normalized y, view width and score for every method. The script confirms the baseline peak and score for each archived frame. The explanation script reconstructs primary scores from their 56-coordinate center and three rings of 56 coordinates using the original per-ID lookup tables. For a new photograph, each term lists the offset index (−1 denotes center), L0 ID, L1 ID and their signed contributions.

## Validation

All 743 original ridge peaks and scores replayed within tolerance. Summing signed per-ID contributions plus centering bias reproduced the primary scores on all 1,043 frames with maximum absolute discrepancy 1.09 × 10⁻⁶. A preliminary single-precision optimizer encountered a line-search stopping issue near the minimum. The final double-precision fits converged on all three arms and retained the exact same peak coordinates and view choices on every image. No evaluation labels were consulted for fitting.
