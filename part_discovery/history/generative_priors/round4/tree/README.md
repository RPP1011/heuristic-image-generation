# Coarse-to-fine feature density

This model generates a whole standardized 53 × 53 × 12 grid from independent random draws and fitted coefficients. Each location combines a predictable part from coarser neighbors and a random residual whose distribution depends on the visible texture. The root captures broad spatial correlations. The refinements add local variation.

## Validation

The model was fit on the 320 discovery grids and frozen before scoring the 80 validation grids. Lower differential log loss is better in these fixed standardized units.

| Model | Mean bits per scalar | SE across images |
| --- | ---: | ---: |
| Local texture bins and Gaussian mixtures | −3.11685 | 0.06452 |
| Single Gaussian per phase | −2.40078 | 0.03803 |

The primary reduced loss on all 80 validation images. The average paired decrease was 0.71607 bits per scalar with SE 0.04115. The control shares the coarse root and every interpolation coefficient. The comparison tests texture binning and residual mixtures together. It cannot separate their individual effects.

The first 64 primary samples at seed 41004 were finite. Channel standard deviations ranged from 0.922 to 1.131, versus 1 on the discovery set by construction. The largest absolute coordinate was 8.640. See `validation.json` for per-image losses and per-channel sample standard deviations.

A negative score is possible because densities of continuous values can exceed one. Overlapping patch measurements have strong linear dependencies. High density can reflect precise prediction of these dependencies even when the model misses the shape of an object. It does not measure compressed file size or visual realism. The hierarchy has no explicit parts or object identities, and it assumes conditional independence among sites generated in the same phase.

## How the joint distribution works

1. **Draw 16 coarse sites jointly.** Coordinates on each axis are 0, 16, 32 and 48. Fit a three-component Gaussian mixture in 192 dimensions by splitting discovery examples into thirds by their coarse mean squared DCT coefficients. Each covariance blends 55% within-group, 35% pooled and 10% diagonal pooled covariance, plus a small diagonal floor. During scoring all three densities contribute, weighted by their training frequencies.
2. **Halve the spacing.** At spacings 8, 4, 2 and 1, take the grid indices in units of that spacing. Fill odd-row odd-column sites first, even-row odd-column sites next and odd-row even-column sites last. Even-even sites are already known. These twelve phases together with the root cover the 2,809 locations exactly once.
3. **Predict the conditional mean.** Each phase has a ridge-fitted affine map from 12 or 16 ordered parent vectors to one 12-vector. Every parent comes from an earlier phase. Out-of-range neighbor indices repeat the nearest available index of the required parity.
4. **Predict the residual distribution.** The four nearest parents determine an activity score, the sum of average color variance across those parents and mean squared DCT coefficients. Discovery quantiles split activity into three bins for smaller phases and six for larger ones. If a nearest parent fell beyond the boundary, use a separate edge bin. Fit four centered full-covariance Gaussian components per bin by regularized expectation maximization, pooling tiny groups at the phase level. Sample a fresh component and residual for each location. The control instead draws from the same full-covariance Gaussian at every location of a phase.

For scoring, `bits` sums the log root density and log conditional densities at all later sites. Each mixture uses a weighted log-sum-exp, including the Cholesky determinant and Gaussian normalization. The parent-dependent translation from a site to its residual has unit Jacobian. No Jacobian for the input standardization belongs in this density, which is defined directly on standardized coordinates. The result is divided by −33,708 times the natural logarithm of two. Neither sampling nor scoring clips feature values.

## Reproduce and inspect

From `relations` with the shared grids prepared, run

```bash
export PYTHONPATH=.:round2/inverse OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round4/tree/run.py fit
python round4/tree/tests.py
python round4/tree/run.py validate
```

The fit command replaces `weights.npz`. Tests only need NumPy, SciPy and those weights. They check the directed dependency order, mixture weights and Cholesky factors, selected densities against SciPy, exact recovery of the independent unit Gaussian score with synthetic parameters, deterministic 64-grid replay and batch invariance.

To inspect the final phase, `list(stages())[11]` returns the target indices, ordered parent indices and edge flags. In `load()['11W']`, each consecutive block of 12 rows maps one parent into the child channels. The last row is the intercept. The arrays `11cuts`, `11w0` and `11L0` contain the activity thresholds, first-bin mixture probabilities and corresponding Cholesky factors. The control uses `11simple`. Call `sample(state, 64, 41004)` or `bits(state, x)` with `simple=True` to use that control.
