# Generating continuous features by raster autoregression

The model generates one standardized 53 × 53 × 12 grid from random numbers alone. It is a model of local dependencies. An improvement in density does not establish that samples contain recognizable cars or that all the overlapping descriptors correspond to a single RGB image.

## Frozen result

On 80 validation photos the conditional mixture averaged **−3.62861 bits per feature** versus **−3.08035** for the Gaussian control. The mixture had lower negative log density on all 80 photos, a mean improvement of 0.54826 bits per feature. These are continuous densities in the supplied standardized units. Negative values are possible and do not measure compressed file size. The two columns in `validation.json` follow the order mixture, Gaussian. We fitted on the 320 discovery photos and fixed settings before validation. This script does not use confirmation data.

## Model and probability

1. Center the channels and order them as mean luminance, nine luminance DCT coefficients and two chroma means. A site's parents are the preceding three rows within three columns either side and its three immediate left neighbors. Drop out-of-bounds parents. Every parent precedes the site in raster order.
2. Estimate a shared covariance from 768 complete windows per discovery photo, sampled without replacement with seed 3180. For each boundary pattern, solve ridge regression on the available parent coordinates with a diagonal penalty of 0.00035. Compute a lower triangular Cholesky factor L of the resulting **unpenalized** residual covariance with a 1e−10 diagonal floor.
3. Whiten each residual by solving Lz = residual. For each block of z, write e for its mean squared value. Each block's context is a weighted average of log(e + 1e−7) for left, above, above-left and above-right with weights 0.42, 0.32, 0.13 and 0.13 renormalized over available neighbors.
4. The first ten entries have a spherical Gaussian scale mixture indexed by one of 16 context quantile bins. The last two use a mixture indexed by ten chroma context bins crossed with six current luminance energy bins. The top-left site has its own unconditional mixtures. Each mixture uses five zero-mean components with fitted weights and variances from 16 EM iterations. Variances have a 1e−6 floor. Tables with fewer than 50 observations fall back to the top-left fit.
5. For block size d the density is the sum over components of p × (2πv)^(−d/2) × exp(−de/(2v)), with weight p and variance v. For each site multiply both block densities and divide by the product of the diagonal entries of L. All contexts are deterministic given preceding observations and the mixture choices are marginalized. The joint density is the product over sites. `bits` evaluates its negative base-two logarithm divided by 33,708 with no clipping. The control replaces both mixtures by independent standard normal residuals, retaining the same linear predictor and L.

Ancestral sampling draws each residual block from its conditional mixture, then applies L and adds the predicted mean. The Gaussian control uses the same schedule. Neither sampler clips generated features.

## Stability and limitations

The first fit with ridge penalty 0.000002 and ridge-inflated residual covariance failed. Its 64 mixture samples at seed 75439 reached magnitude 9.25 × 10¹⁰. The Gaussian control also exploded. `unstable.npz` is the deterministic reproduction of this failed fit via `fit(grids('discover'), legacy=True)`. Keep it separate from the frozen `weights.npz`.

The radius and ridge sweep in `stability.py` used only the first 64 discovery photos and Gaussian draws. We kept radius three, increased regularization and removed ridge inflation from residual covariance. With the full refit at the same sample seed and count, the maximum magnitude was 8.03. The nine DCT standard deviations ranged from 0.958 to 0.977, but the three color means were underdispersed at 0.860, 0.749 and 0.728. This is empirical stability on the fixed grid size. The model does not enforce stability for arbitrary grids or control global layout.

## Reproduction

Run from `relations` after preparing the shared grids.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:round2/inverse
python -m round4.ar.tests
python -m round4.ar.run
# To replace the fitted weights and repeat validation
python -m round4.ar.run --fit
```

Use `state = load()`, `sample(state, 64, 75439)` and `bits(state, x)` from `round4.ar.run`. Use `sample(state, 64, 75439, normal=True)` and the second column of `scores(state, x)` for the Gaussian control. Tests exercise normalized mixtures, causal dependencies, deterministic sampling, inverse whitening and agreement between ordinary PDF arithmetic and the log-domain score.
