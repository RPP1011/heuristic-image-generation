# Does the fit advantage persist at matched visible motion?

This diagnostic follows the [original fit comparison](FIT.md), which found greater visible motion in the learned grid. The rule below was fixed before computing matched results. Preserve the same nouns, masks, target orientations, distance metric, 25 positions per grid and eight control replicates.

## Calibration on generated points only

Within each noun and mask replicate, keep the grid with smaller mean distance from neutral unchanged. Contract the larger grid's two control ranges by a common factor. Use the same five positions on each axis scaled by `t/127` and rounded symmetrically to integer codes. Search integer `t` from 2 to 127, preserving 25 distinct input pairs. Measure mean neutral-to-pose contour distance over the 24 noncentral settings after contact binding and framing, without reflection. The full grid is the upper bracket. Probe the proportional scale first, then bisect the bracket by measured motion until adjacent scales surround the target. If scale 2 still exceeds target, retain that minimum and report the residual. Leave pairs with equal original motion unchanged, including static cases.

Use randomized rounding between the bracketing grids. Set the probability of the higher scale to (target − lower motion) / (higher motion − lower motion). This matches average visible motion in expectation separately in each pair. Store scales and probabilities before loading the test drawings. No held-out scores determine the calibration.

## Evaluation

Use the [original scoring rule](FIT.md). For a randomized range compute the exact expected error by weighting the two **separately minimized** 25-setting errors. Never select the better range on the target or pool 50 settings. This simulates a single 25-setting search while spending extra evaluator compute to eliminate sampling noise. Average over eight paired comparisons and 48 drawings per noun. Report the mean paired difference, scrambled minus learned, and the residual motion difference with 10,000 paired noun bootstrap draws, seed 71821, development then evaluation. Require a positive 95% lower bound to describe a persistent advantage. Matching the mean displacement leaves its distribution, direction and local distortions unconstrained.

Run after the original grid generator from `latent_programs/`.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m posebank.range_fit
OPENBLAS_NUM_THREADS=1 python3 -B -m posebank.range_score
```

The first command invokes the [JS decoder helper](range_grid.mjs) and saves calibrated scales plus packed, one-bit raster grids in `cache/posebank/ranges.{json,npz}`. For calibration, nearest occupied pixels are found with SciPy's Euclidean nearest-neighbor trees. The scoring command uses the same contour metric with the distance transform from [fit_grid.py](fit_grid.py). In the [report](../run/posebank/range.json), each noun has eight pairs in the original control mask order. Each pair lists learned then scrambled. Entries in `scales` are `[t, probability]`.

## Results

On the evaluation split, contraction applied to the learned grid in 280 of 416 pairs and to the control in 88. Both grids remained unchanged in 48 static pairs. Expected mean displacement was **2.0752 pixels for each method**. The largest absolute difference in expected displacement within a pair was below 10⁻¹⁴ pixels.

| Split | Neutral | Scrambled | Learned | Paired gain over scrambled, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Evaluation, 52 nouns | 6.673 | 6.004 | 5.973 | 0.031 [−0.018, 0.073] |
| Development, 12 nouns | 7.637 | 6.647 | 6.502 | 0.145 [0.029, 0.300] |

**The advantage after matching is inconclusive.** The evaluation estimate fell from 0.109 to 0.031 pixels and the paired interval includes zero. The learned grid fit better for 34 evaluation nouns, worse for 12 and equally for six. Its largest advantage was 0.316 pixels for angel and its largest loss was 0.675 for banana. The evidence does not establish an improvement from coordinated motion at matched mean displacement. It also cannot establish that range explains the entire original gap.

Every uncontracted grid and all neutral scores reproduced the original errors at the reported precision. Local calibration took about 71 seconds and scoring 62 seconds.
