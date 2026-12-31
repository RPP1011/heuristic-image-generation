# Local depth weighting for articulated points

The display rule in `motion/front.py` was frozen on KUKA and A1 before running the six-robot comparison. SHA-256 of that file is `3acf37853159aa7e9b6ff44c25ceef77ab7c55f5f29115ce2ad4a9dcfd24d39a`.

Use the original fitted trees, original inclusive masks and the same pose interpolation, RGB quantization, position quantization, source tag, camera parameters and background as `joints.draw.draw`. Hold out Panda, xArm, Aliengo, Laikago, Mini Cheetah and Vision 60 from renderer tuning. These six have previously been evaluated in the tree experiment. No probe corrections. Use all three previously specified combined poses from three additional cameras each.

**Criteria.** Require better mean silhouette IoU and edit IoU with no increase in mean foreground RGB MAE. Report excess silhouette area, missed foreground and false edit area as diagnostics. Also report individual robot gains, win counts and paired 95% percentile intervals from 10,000 resamples of the six robots with seed 23. These intervals are descriptive given the small number of related assets.

## Rule

Each point contributes only to pixel centers within one pixel of its projection. A Gaussian with a 0.20 pixel standard deviation estimates support. Average the number of contributing points over a 3×3 neighborhood and divide by π to estimate local density. Compare support with 9% of this density, clamped to [0.13, 1.30]. Fill a missed pixel if it has positive support and at least six supported neighbors. This replaces the previous 3×3 silhouette dilation.

Average RGB with a 0.22 pixel Gaussian, exponential depth falloff of five quantization steps, a preference for nearer source cameras, and the existing confidence tag. The color weights are independent of RGB so recoloring cannot change point visibility or silhouette. The display adds no learned quantities or saved features.

## Reproduce

Use the cached sensor observations, evaluation views and original compiled models produced by the [tree experiment](../tree/README.md). The evaluator checks the cached model against `run/tree_<name>_fit.npz`. It reads `cache/tree/<name>.npz` and never recompiles the trees. From `latent_programs` run

```sh
OPENBLAS_NUM_THREADS=1 python -m motion.front
OPENBLAS_NUM_THREADS=1 python -m motion.front --confirm
```

The first command evaluates development only. The second also scores the six held-out robots and writes [the report](../run/motion_front.json). Each view measures RGB MAE across the true foreground, including missed pixels painted gray. Edit IoU uses the existing pink recolor, threshold of 32 in any channel, and simulator link visibility from `tree.evaluate`. Average controls within each view, omitting empty unions for edit IoU, then average views within robot and robots equally. False edit pixels count changes outside the requested visible links per intervention.

## Results

All 72 original views reproduced the three previously reported image metrics exactly, including the 18 development views. Development foreground error fell from 14.82 to 10.49, silhouette IoU rose from 0.646 to 0.885 and edit IoU rose from 0.453 to 0.661. The following table covers the 54 confirmation views only. Positive gain favors the revised renderer.

| Metric | Original | Revised | Robots improved | 95% interval for gain |
|---|---:|---:|---:|---:|
| Silhouette IoU ↑ | 0.631 | 0.838 | 6/6 | +0.153 to +0.247 |
| Edit IoU ↑ | 0.401 | 0.533 | 6/6 | +0.056 to +0.216 |
| Foreground RGB MAE ↓ | 14.93 | 14.04 | 5/6 | −1.91 to +3.28 |
| False edit pixels ↓ | 159.5 | 53.6 | 6/6 | +71.9 to +141.3 |
| Excess foreground pixels ↓ | 521.3 | 124.2 | 6/6 | +290.9 to +494.1 |
| Missed foreground pixels ↓ | 8.7 | 31.2 | 0/6 | −36.7 to −10.0 |

The revised display met the mean criteria. It trimmed excess silhouette area and reduced edit spill on every robot. The cost was lower coverage on every robot. In particular, xArm missed 97.2 foreground pixels per view, up from 44.4, and RGB error rose from 20.42 to 25.66. Its original pose estimate already had a 70 mm mean error on moving points. Narrower support can expose misalignment that a wide brush covers. The RGB interval spans zero, so evidence for a consistent RGB improvement is weak.

This experiment changes only the renderer. Geometry, inferred controls and point errors stay fixed. The local density rule was tuned for dense calibrated depth observations at 128 × 128 and may leave holes in sparse reconstructions. There was no independent perceptual sharpness assessment. The six confirmation robots are simulated and share design features with the development subjects.
