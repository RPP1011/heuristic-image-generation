# How closely can the two controls fit independent drawings?

This exploratory follow-up was specified after the initial pose experiment and before running or inspecting the grid comparison. It reuses the [same evaluation drawings](../partfirst/PROTOCOL.md). The question is how closely each family **can** fit the observed contours when given the noun and the entire target drawing. There is no prediction of hidden geometry, recognition task or retraining.

## Fixed protocol

For each of the 64 original bank subjects, enumerate all 25 pairs from
`[-127, -64, 0, 64, 127]` in x-major order. Decode the [compiled bank](../run/posebank/bank.bin)
with [model.mjs](model.mjs), including contact binding. Retain all 64 points per stroke.
The neutral control is grid index 12.

Compare the learned grid to eight independent control grids, each with the same 25 settings. Within one control grid, keep a **single sign per stroke fixed** across all settings, both axes and all four transform coefficients. This retains the magnitude of each stroke's intended motion for every setting before binding. A global sign reversal only permutes the grid. Fix the first moving stroke positive and sample independent fair signs for the remaining moving strokes, rejecting the all-positive mask. With fewer than two moving strokes keep the original grid. Use the linear congruential generator in [fit_grid.mjs](fit_grid.mjs) seeded with 71821, in bank order. Sample masks with replacement, so two moving strokes have just one possible nontrivial control. Report distinct masks. Some configurations can still coincide. No noun is excluded.

Independently center each drawing's bounding box and scale its longer extent to 113 pixels on a 128 × 128 canvas. Rasterize every polyline as one-pixel 8-connected ink with nearest-integer coordinates, retaining single points. Compute the average Euclidean distance from each occupied pixel to the other drawing's nearest occupied pixel, then average the two directions equally. Units are pixels and lower is better. Allow either horizontal orientation of every target. No additional alignment or matching. This symmetric contour distance ignores pen order and may reward matching an outline even if individual parts are wrong.

For every one of the 48 held-out drawings per noun, take the minimum over the 25 configurations and both orientations within each grid. For neutral minimize only over orientations. **Average the eight control minima**, never minimizing across control grids. Score all 48 drawings equally within noun, then give each noun equal weight. The primary contrast is scrambled distance minus learned distance across all 52 evaluation nouns. Report the 12 development nouns separately. Draw 10,000 bootstrap samples of nouns with replacement within split, in development then evaluation order, using NumPy's default generator seeded with 71821. Use the same draws for each mean and paired difference. Require a positive lower 2.5th percentile for evidence of an advantage against scrambling in this follow-up. The 95% intervals condition on the gallery, bank and sampled masks.

The gap from neutral measures what fitting can recover. The learned grid includes neutral, making a nonnegative gain automatic. To check whether the controls offer equal *visible* motion, also report the mean distance from each grid's 24 noncentral settings to its own neutral, without reflection. Binding and removal of global translation and scale can change the effective motion range. An advantage over scrambling alone cannot isolate correspondence quality or demonstrate physical joint semantics.

## Reproduction

Run from `latent_programs/` with Node, NumPy, SciPy and OpenCV. The scripts use the frozen bank and `cache/partfirst/test.json`. Generated grid coordinates and mask metadata stay in `cache/posebank/`. The [report](../run/posebank/fit.json) includes aggregate intervals and per-noun results.

```sh
node posebank/fit_grid.mjs
OPENBLAS_NUM_THREADS=1 python3 -B -m posebank.fit_grid
```

## Results

Mean nearest-ink distance in pixels after searching the grid, with paired 95% bootstrap intervals on the gains.

| Split | Neutral | Scrambled | Learned | Gain over scrambled | Gain over neutral |
| --- | ---: | ---: | ---: | ---: | ---: |
| Evaluation, 52 nouns | 6.673 | 5.996 | 5.887 | 0.109 [0.054, 0.167] | 0.786 [0.659, 0.916] |
| Development, 12 nouns | 7.637 | 6.634 | 6.236 | 0.398 [0.069, 0.944] | 1.401 [0.945, 1.899] |

The learned grid fit 37 evaluation nouns more closely on average. The randomized grids did better for nine and the six static subjects tied. The largest advantage was 0.730 pixels on alarm clock. The largest reversal was 0.502 pixels on axe.

**The learned grid also moved farther.** Its mean distance from neutral was 2.367 pixels versus 2.111 for the scrambled grids, a paired excess of 0.256 [0.157, 0.363]. The small fit advantage at equal search budget could reflect this wider range as well as useful coordination. The result holds for whole-drawing contour fit with the target visible. It gives no evidence that an encoder could choose these settings without seeing the target.

The per-noun `settings` list gives the first minimizing learned grid index in test drawing order. `errors` gives corresponding per-drawing errors for each method, with controls averaged after minimizing. `replicate_means` gives the 48-drawing mean for each control in mask order. Each reported interval uses unrounded data.

Grid generation took about four seconds locally and fitting about 23 seconds. The first fitting run halted before aggregation because OpenCV's distance transform produced discrepancies around 0.00000002 pixels between identical neutral masks. SciPy's Euclidean distance transform passed the same consistency check. The metric, controls and analysis stayed fixed.
