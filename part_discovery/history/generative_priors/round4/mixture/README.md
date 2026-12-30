# Joint scene spectrum model

A single draw chooses a scene component and a correlated vector of low-frequency coefficients and band energies for the entire 53 × 53 × 12 feature grid. Directions of the higher-frequency bands then vary independently. This can coordinate broad gradients, color, contrast and texture across an image. It does not explicitly place parts or align high-frequency phase with object boundaries.

## Validation

Training and normalization used only 320 discovery feature grids. The fixed settings below were used before inspecting the 80 validation scores. No confirmation data are read here.

| Model | Mean negative log density in bits per standardized feature value |
| --- | ---: |
| Independent Gaussian spectrum with shared cross-channel factors | −3.02167 |
| One joint Gaussian over low modes and log band amplitudes | −3.31348 |
| Ten-component joint mixture | −3.31245 |

Lower is better. These are continuous densities, so negative values are possible. The mixture improved over the independent Gaussian by 0.29078 ± 0.04528 bits per value but trailed the single component by 0.00104 ± 0.00009. Errors are approximate paired 95% half-widths across photos conditional on fitted weights. The additional clusters gave no likelihood advantage. Grid density alone cannot establish that samples contain recognizable objects.

## Representation and fitting

1. Apply orthonormal spatial transforms along each grid axis. Patch means and even patch-filter orders use DCT-II. Odd orders use DST-II so that odd derivative responses align with even channels at the same frequency. The unmatched sine Nyquist mode occupies slot zero. Consequently a few nominally low modes on these axes actually represent high frequencies.
2. Estimate a 12 × 12 uncentered channel second moment at each frequency, adding 0.003 times its diagonal plus a 1e−10 identity ridge. Solve with its lower Cholesky factor L to obtain standardized coordinates. All components share these factors.
3. Keep 180 signed coordinates at slots whose horizontal and vertical indices sum to at most four. Group the remaining 33,528 coordinates by six frequency bands, three orientations and five channel groups. Frequency sums have upper cutoffs 8, 14, 24, 40, 62 and 104. Horizontal and vertical sectors require the dominant index to exceed twice the other. Channel groups cover luminance, opponent colors, and first-, second- and third-order luminance terms. Each group contributes one log RMS amplitude.
4. Fit ten clusters by deterministic multi-start k-means over summaries of mean color, broad luminance variation and band amplitudes. Components are unsupervised, with no semantic labels. Weights are empirical frequencies. Fit a 270-dimensional Gaussian for each cluster on all 180 signed coordinates plus all 90 log amplitudes. Covariance shrinkage adds 100 pseudo-observations from a pooled within-cluster covariance shrunk 32% toward its diagonal, with a 1e−9 identity ridge. The single-component ablation uses the same rule with one cluster.

## Sampling and exact density

Sample the cluster, draw the joint Gaussian and convert each group log RMS to radius r by exponentiating and multiplying by the square root of its dimension d. Multiply each radius by a uniform unit vector from a normalized Gaussian. Undo channel whitening and the spatial transforms. Outputs are unclipped float32 standardized feature grids. No reference grid is retrieved at inference.

The orthonormal transform contributes zero log absolute determinant. For every band, transforming log RMS to radius contributes a factor r to the volume element and polar coordinates contribute r^(d−1). For directions measured under uniform probability on the unit sphere the additional surface area is A(d) = 2π^(d/2) / Γ(d/2). With u the 270-vector, the grid log density is

    log p(grid) = log sum_j p_j Normal(u | m_j, V_j)
                  − sum_frequency log det(L)
                  − sum_group [log A(d) + d log r].

The returned score divides its negative by 33,708 times ln(2). Exact zero-radius shells have zero density by convention and return positive infinite loss. The Gaussian ablation instead assumes independent standard normal whitened coefficients, using the same channel determinant. No Jacobian for raw RGB or feature standardization is included because the observations are defined directly on standardized grids.

## Reproduction

From relations with shared feature grids prepared, run

```sh
export PYTHONPATH=.:round2/inverse OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round4/mixture/run.py
python round4/mixture/test_mixture.py
```

The fit script writes weights.npz, single.npz and validate.json including all image scores. The tests verify orthonormality, numerical inverses, density normalization factors via a chi-radius Gaussian identity, SciPy mixture agreement, exact replay of 64 generated grids and all validation scores.

```python
from round4.mixture.run import load, sample, bits
model = load()
grids = sample(model, 64, 41004)
scores = bits(model, grids)
```
