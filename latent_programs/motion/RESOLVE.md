# Resolving a frozen point cloud from a new camera

## Rule fixed before confirmation

This local CPU experiment uses the [six-byte point representation](VIEW3D.md) unchanged. Development used the first eight uCO3D scenes in `real.npz`. Select the rule there, then run once on the eight separate scenes from `fresh.npz`. The second split was used previously in other studies. It is new to this renderer comparison. The query views remain 2, 5, 8 and 11. The remaining eight RGB images supply the reconstruction. All methods receive the same calibrated query camera.

The frozen [implementation](resolve.py) has SHA-256 `54dcf7ef5163fbbe365f2674fc0c716c16100ef0e79961b7d89a3663941459f8`. The old weighted renderer and revised renderer share the exact same point bytes. The original uniform-confidence control retains its separately sampled, equal-size cloud.

1. Start from the camera-distance weight in the old renderer. Replace four of the five units of distance penalty with the chord length between the input and output sightlines at each point. Favor nearer depths exponentially and use a confidence floor of 0.15 with squared normalized confidence.
2. Splat into a local RGB mean and depth distribution at 1.6 px Gaussian width. Use a depth standard deviation floor of 0.02 scene radii. Downweight depth outliers on both sides and colors far from their neighborhood mean. This weakens support from isolated foreground points and from surfaces seen through nearer objects.
3. Splat the reweighted samples at 1.35 px, then interpolate with broader kernels of width 2, 4, 8, 16 and 32 px as evidence drops below 0.0002. Apply a 7 px bilateral filter with color width 60 and spatial width 2. The decoder can read quantized points, the scene reference frame, eight source camera centers and the query camera. No source images are available at rendering time.

**Decision rule.** Compare against both original stereo controls. Report whether the revised renderer lowers full-frame and central 64 × 64 RGB mean absolute error and increases luminance SSIM relative to both controls. Require all six paired improvements to have a positive lower 95% bootstrap bound before recommending a general replacement. Average the four queries within each sequence. Resample the eight sequence means 10,000 times with replacement, seed 412. Report PSNR as a secondary metric. Keep this rule even if confirmation fails.

### Diagnostic conventions

The camera term is `exp(5 × minimum distance − source distance − 4 × chord)`, with distances in scene radii. The front-to-back factor is `exp(1 − depth)`. A point at normalized depth residual `d` and mean absolute RGB disagreement `e` keeps `exp(−0.5 × min(5, d²)) / (1 + 0.5 × (e / 40)²)` of its incoming weight. A closer point can lose to a well-supported farther surface. This soft visibility rule cannot guarantee occlusion boundaries.

The development sweep varied confidence, view and depth weights, local agreement, splat widths, interpolation thresholds and smoothing. The trial with the best development full-frame error among the final combinations was retained. The study compares the entire rule, so a gain cannot identify the specific contribution of each step. The scene payload is unchanged at 98,416 bytes including the reference frame and source camera centers. The current view's projected statistics are temporary working memory.

## Results

**The revised renderer improved all six confirmation means. It missed the replacement rule on one interval.** The improvement in central error over the original weighted cloud remains uncertain. Keep the new renderer available for comparison.

| Split and renderer | RGB MAE ↓ | Center MAE ↓ | Luma SSIM ↑ | PSNR ↑ |
|---|---:|---:|---:|---:|
| Development, uniform | 25.74 | 22.92 | .555 | 17.45 |
| Development, weighted | 27.10 | 21.85 | .630 | 16.87 |
| Development, revised | **23.82** | **20.71** | **.670** | **17.56** |
| Confirmation, uniform | 25.87 | 25.28 | .462 | 17.45 |
| Confirmation, weighted | 25.99 | 23.88 | .534 | 17.30 |
| Confirmation, revised | **24.05** | **22.50** | **.587** | **17.70** |

Positive differences below favor the revised method. Intervals resample whole sequences because repeated views share content. MAE uses RGB channel values from 0 to 255. The center square can include background.

| Confirmation comparison | Gain | 95% paired interval | Sequences improved |
|---|---:|---:|---:|
| Full frame vs weighted | 1.95 | 0.90 to 2.95 | 7/8 |
| Center vs weighted | 1.38 | −0.34 to 3.04 | 6/8 |
| SSIM vs weighted | .053 | .030 to .074 | 7/8 |
| Full frame vs uniform | 1.82 | 0.69 to 3.07 | 7/8 |
| Center vs uniform | 2.78 | 0.40 to 4.97 | 7/8 |
| SSIM vs uniform | .125 | .104 to .147 | 8/8 |

In confirmation, a mean of 13,580 points projected into each view. Local consistency cut the weight of 44.2% of projected points by at least half. About 18.0% were over two local depth deviations from the mean. This measures disagreement among samples. True visibility was unavailable.

The local comparison sheet shows query **05** for all 16 sequences. The book's outline separates from the table more clearly, but the lettering disappears. The motor loses its thin wires and breaks into patches. On that sequence central error rose from 34.27 to 37.53 despite higher SSIM. The cap's central error fell from 18.73 to 14.02. Some of the gain comes with visible smoothing. A higher average score does not establish faithful geometry.

## Scope and reproduction

These are 16 selected short or easily compressed uCO3D public preview videos, eight per split. The camera estimates may use information from the full capture. Input frames are resized to a square. The method still needs known poses and several views of the same static scene. It cannot reveal details absent from the point samples. No training or paid compute entered this comparison.

The existing [preview loader](real.py) and [second split loader](fresh.py) describe the input sampling. With `cache/motion/real.npz` and `cache/motion/fresh.npz` staged, use the [motion dependencies](requirements.txt) plus DejaVu Sans from `latent_programs`.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest motion.test_view3d motion.test_resolve
python -m motion.resolve
```

The command reproduces [per-frame metrics, diagnostics and intervals](../run/motion_resolve.json) and writes `cache/motion/resolve.png`. The recorded SHA-256 matches the frozen script above. The four predictions per scene use identical cloud bytes for old weighted and revised rendering.
