# Forecasting motion from RGB alone

A separate test of short-term 2D motion prediction on the passive clips. The predictor sees only an array of eleven RGB frames per camera at 192 × 192. Each of six camera streams is processed independently. No calibration, depth, labels, future images, simulator states or action vectors enter prediction. No fitting or model weights.

## Protocol frozen after KUKA and A1

Use [OpenCV DIS](https://docs.opencv.org/4.x/de/d4f/classcv_1_1DISOpticalFlow.html) with the medium preset. Convert RGB to grayscale. Estimate dense **backward** flow from frame 10 to 9 to anchor each vector at an observed frame-10 pixel. Negate that vector and multiply by one or two to forecast offsets from frame 10 to frames 11 and 12. This is the primary forecast.

Compare with stillness, a global translation from phase correlation, and dense Farnebäck flow with identical extrapolation. Two diagnostics also read frame 8. Let D1 and D2 denote negated flows from frame 10 to 9 and 8, respectively. The first uses h × D2 / 2 for a horizon of h. The second adds half the constant-acceleration correction to h × D1, using 2 × D1 − D2 as the acceleration estimate. No parameter search. On the two development robots primary error was 1.422 pixels versus 2.569 for stillness.

The evaluator unprojects visible foreground pixels from frame 10 using millimeter depth and camera matrices, applies the reference link transform for the requested future frame, then projects back to the same camera. The TinyRenderer principal point is (96, 95) with integer pixel coordinates. Later occlusion does not remove a query point. A pixel moving along the optical axis can have large 3D motion and little image motion.

**Primary error** is the mean Euclidean distance in pixels between forecast and true 2D endpoints for samples moving at least 10 mm in 3D over the requested horizon. Average pixels within each camera, then nonempty cameras, horizons and robots equally. Also score the whole foreground, at least one pixel of true projected motion, and stationary samples below 0.001 mm of true 3D motion. The six remaining robots each have one trajectory and related models. Use paired bootstrap intervals over robots, 10,000 resamples, and report wins over stillness and Farnebäck. No claims about 3D recovery or longer horizons follow from this test.

## Held results

**Moving-point error fell by 36.7% versus stillness.** Constant-velocity DIS improved five of six robots, with a paired 95% interval for the reduction of 0.201–2.526 pixels. Its advantage over Farnebäck was uncertain. Four of six improved and the interval for the mean difference spanned −0.107 to +0.211 pixels.

| Method | One step | Two steps | Mean | Whole foreground mean | Stationary mean |
|---|---:|---:|---:|---:|---:|
| Stay still | 2.649 | 4.003 | 3.326 | 1.093 | .000 |
| Global translation | 2.462 | 3.760 | 3.111 | 1.301 | .649 |
| Farnebäck | 1.563 | 2.773 | 2.168 | .744 | .176 |
| **DIS, last step** | **1.545** | **2.668** | **2.106** | **.654** | **.099** |
| DIS, two-step rate | 2.031 | 3.348 | 2.689 | .821 | .087 |
| DIS, half acceleration | 1.315 | 2.287 | 1.801 | .622 | .131 |

All entries are pixel endpoint errors, lower is better. The first three numeric columns cover samples with at least 10 mm motion. The last two columns use separate sample sets. Under the alternative threshold of at least one pixel of projected motion, the primary DIS forecast scored 2.050 versus 3.347 for stillness.

| Robot | Stay still | DIS, last step | DIS, half acceleration |
|---|---:|---:|---:|
| Panda | 5.632 | 1.614 | 1.956 |
| xArm | 2.519 | 2.060 | 1.364 |
| Aliengo | 2.930 | 2.265 | 1.994 |
| Laikago | 4.819 | 2.839 | 2.709 |
| Mini Cheetah | 1.815 | 2.387 | 1.519 |
| Vision 60 | 2.241 | 1.473 | 1.264 |

The half-acceleration diagnostic improved five robots but increased stationary drift. The paired 95% interval for improvement over the primary rule was −0.001 to +0.617 pixels. More independent motions would help establish whether this generalizes.

**Sparse motion matters.** Only one Mini Cheetah pixel met the 10 mm threshold at frame 11 across all cameras, versus 843 at frame 12. Across the six robots, 67 of 72 camera-horizon combinations had qualifying pixels. After seeing this imbalance we also pooled eligible pixels across cameras and horizons within each robot, retaining equal robot weights. This sensitivity check gave 2.284 for DIS, 3.502 for stillness and 1.970 for half acceleration.

This success on smooth simulated movements is evidence for short-term image-plane prediction. The primary forecast only reads the last two images for its velocity estimate. It has no representation of parts, joint structure or causal control. The 2D errors cannot be directly compared to the physical displacement errors of the calibrated 3D experiment.

## Reproduce

Run in `latent_programs` with NumPy, SciPy, OpenCV (4.11.0 in this run) and PyBullet for clip generation. Use `python -m passive.capture` if the clips are missing. The [capture script](capture.py) keeps references in separate archives.

```bash
python -m unittest passive.test_rgb
python -m passive.rgb --dev
python -m passive.rgb
```

The [full JSON report](../run/passive_rgb.json) includes camera-level counts and errors, horizon and robot means, paired intervals and the sensitivity check. [Prediction and evaluation code](rgb.py) run on CPU.
