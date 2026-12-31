# RGB stereo with spatially regularized depth

Freeze the [reconstruction rule](real.py) at SHA-256 `ad3ee7b6348337805a4ff5b708211a4d3db0df869785ee79281551796f162766` after development on eight uCO3D preview sequences in `cache/motion/real.npz`. Compare once on the eight sequences in `fresh.npz`. Require improved means on whole-frame RGB MAE, center RGB MAE and luminance SSIM before calling this a gain. Also report PSNR. These are reused evaluation subjects from the [previous renderer experiment](../motion/RESOLVE.md).

## What changed

For each calibrated source ray, test 78 depth planes and compare RGB against four neighboring cameras. Combine the best two matches with weights 0.8 and 0.2, with more emphasis on pixel agreement and a weaker preference for planes near the estimated orbit center than in the earlier stereo method. The search also reaches farther behind that center.

The new step uses dynamic programming along image rows and columns in both directions. Continuing at the same depth plane is free. Moving one plane costs four RGB units. A larger jump costs up to 36 units on a smooth patch and approaches four at a strong color boundary. Add 35% of each directional penalty to the local match cost and select the least expensive depth. This promotes spatially coherent surfaces while allowing depth changes at visible edges. Changes to plane selection, matching weights and spatial regularization are tested together.

The source views are 00, 01, 03, 04, 06, 07, 09 and 10. Only RGB and calibrated cameras enter reconstruction. Keep [the previous quantizer](../motion/view3d.py), cross-view confidence calculation, six-byte point format, 16,384-point cap, 112 bytes of camera and scene metadata, and [the same renderer](../motion/resolve.py). Some alternative rendering weights were explored on development clips. The reported comparison keeps the renderer fixed so only the point cloud changes. There is no training or semantic input. This is new-view synthesis of observed scenes.

## Reproduction

From `latent_programs` with the original local preview caches run

```sh
OPENBLAS_NUM_THREADS=1 python -m stills.real_eval --confirm
```

Omit `--confirm` for development only. [The evaluator](real_eval.py) compares against the original “candidate” in [the saved report](../run/motion_resolve.json), matching sequence IDs and indices. It regenerates previous view 05 for the comparison sheet and checks those metrics against the saved numbers. Score views 02, 05, 08 and 11 equally within each sequence, then average over sequences. Center MAE uses the middle 64 × 64 pixels. Positive gains favor the revised rule. Intervals are paired 95% percentile intervals over 10,000 resamples of eight sequences using seed 412. With eight related preview clips, uncertainty is substantial.

## Results

[Per-frame scores](../run/stills_real.json) · Local comparison sheet `cache/stills/real.png`

Development averages moved from 23.82 to 23.71 full-frame MAE, 20.71 to 20.23 center MAE and 0.6702 to 0.6766 SSIM. The eight confirmation sequences gave the following results.

| Metric | Previous | Regularized | Sequences improved | 95% interval for gain |
|---|---:|---:|---:|---:|
| Full-frame MAE ↓ | 24.046 | 23.888 | 6/8 | −0.105 to +0.348 |
| Center MAE ↓ | 22.497 | 22.088 | 5/8 | −0.187 to +0.995 |
| Luminance SSIM ↑ | 0.5872 | 0.5929 | 6/8 | −0.00014 to +0.01024 |
| PSNR, dB ↑ | 17.701 | 17.748 | 5/8 | −0.054 to +0.153 |

All three primary averages improved slightly. Every interval includes zero, so the evidence for a consistent gain is weak. In view 05 a seam on the orange ball in the development set becomes clearer. On confirmation, small details including the book lettering and motor wiring remain unreadable. Large areas of the backgrounds are still mottled. These results provide little reason to replace the previous renderer or claim improved object abstraction.
