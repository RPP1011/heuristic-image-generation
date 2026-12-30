# Hidden visual word forecasts

**Objective.** Predict missing L0 identities from fully visible L0 and L1 IDs. The RGB decoder consumes only the predicted word distribution. There are no image pixels, continuous descriptors, image identifiers or labels in the prediction input beyond those discrete IDs and the geometry. RGB targets fit the training-only spatial readout.

## Method

1. On 320 discovery images, count L0 targets given L0 or L1 neighbor IDs at 5, 8 and 11 grid steps along eight rays. Pool distances. Smooth the conditional distributions toward the target marginal using 1,800 pseudocounts. Cluster source IDs by square-root similarity between their conditional distributions, 64 clusters per level. Within a cluster, estimate the log-ratio correction for each of the eight directions using 2,000 pseudocounts per direction.
2. Predict the 9 × 9 L0 locations whose nominal 12 px footprints fit in the hole. For each target, take the first fully visible cue on each ray and combine log-ratios over rays with normalized inverse-squared-distance weights. The posterior adds these votes to the log marginal, weighting L0/L1 at 60/40. Fit one overall multiplier per arm by minimizing discovery log loss at five sites in every sixteenth training case. This is empirical score calibration on the training data.
3. Compute expected patch RGB means under these 81 distributions. A ridge regression from 243 numbers to the 36 × 36 RGB crop fits all 1,280 discovery masks. Equivalent learned per-ID RGB averages and ridge coefficients are stored in structure.npz and fit.npz. An overlap-add prototype control uses posterior means of entire patches directly. Training can read intact ID grids because the source lookup indexes only sites whose complete support is outside the mask.
4. Score only the strict 7 × 7 interior per image, excluding nominal patches whose filter tails touch visible pixels. Log loss averages the 49 predictions per image, then averages over images. These correlated token costs do not specify lossless image compression. The marginal control uses training ID frequencies with add-one smoothing and a fixed training-mean RGB crop. The tied control omits the cluster-wise directional correction. Its nearest-ray geometry remains intact. The L0-only control retains the direction correction at L0.

| Method | Validation bits / ID | Confirmation bits / ID | Validation PSNR | Confirmation PSNR |
|---|---:|---:|---:|---:|
| Marginal | 9.765 | 9.762 | 12.19 | 12.36 |
| Tied | 8.744 | 8.978 | 13.23 | 13.26 |
| L0 only | 8.688 | 8.894 | 13.43 | 13.49 |
| Primary | 8.631 | 8.891 | 13.46 | 13.36 |
| Prototype | — | — | 13.12 | 13.04 |

The directional correction improves held-out likelihood on both sets. The added L1 channel shows no clear incremental gain on confirmation, and L0 alone has better top-1 accuracy on both. RGB remains blurry. Distinct hypotheses about hidden textures often share similar average colors.

## Reproduce

Run from relations with the shared protocol, photos and cached clean word grids. For inference alone use the saved weights and call predict(case,y,x) from round3.structure.run. The output has shape (36,36,3) and dtype uint8.

```bash
export PYTHONPATH=.:round2/inverse OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round3/structure/stats.py
python round3/structure/run.py fit
python round3/structure/run.py eval
python round3/structure/run.py confirm
python round3/structure/test.py
```

The test replays three cases per split with invalid IDs poisoned and both the raw RGB and continuous channels removed. It also checks target geometry across all cases and probability normalization on replay. Per-image token measurements and paired approximate 95% intervals are in metrics.json and confirm_metrics.json.
