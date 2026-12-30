# Shoe Lab | Testing independent controls

This project uses the six frozen 64 × 64 RGB shoe generators from the previous experiment. It learns control directions and adjusts the inputs to the existing renderer. It uses no neural networks. It does not claim that every possible visual concept has an independent cause.

## Using the viewer

Open shoe_controls.html in a local browser with JavaScript enabled. The page is self-contained. To rebuild it from this archive, run `python build.py` with NumPy installed. The first edit on a new shoe can take longer because the adaptive solver is measuring its response. No data is sent over the network.

Start with seed 123, Heels, style 26, and a red versus blue change of −0.60. Switch methods without changing the seed. The 12-control second pass nearly exactly hits that target, but color range moves by about −0.38 standard deviations. Choose All 16 to include the extra readings in the objective. An orange number marks any miss larger than 0.15. Zero on a slider requests preservation. Reset returns to the unedited seed. Changing category or seed keeps the requested changes. The last four goals apply only in All 16 mode.

Each change is measured relative to the original shoe. You can combine changes in the viewer. The reported success rates cover single changes at ±0.60 only. They do not predict performance on simultaneous or larger edits. The model may return an unchanged shoe if every candidate misses by more than doing nothing. The pixel inspector shows the edited pixel's last refinement. The residual explorer includes all 4–16 remaining directions in the null space of the original 12-row local style approximation. It changes the initial input for the adaptive solver. Corrections can counteract this change.

## What counts as a feature?

The inputs consist of a categorical style, 16–28 standardized Gaussian coordinates per style and the random patch texture draws. All comparisons within a shoe keep style and the texture random numbers fixed. The renderer may still switch patch regressions and change textures as shape or color changes. There are 132 styles and 2,976 Gaussian coordinates across the six models. The category and cluster IDs are discrete selections. No global meaning is assigned to the same PC number across styles.

Measurements are computed from final floating-point RGB pixels before 8-bit export. Let g be the mean channel value on a 0–1 scale and w = clip((0.97 − g) / 0.23, 0, 1). This soft foreground weight helps exclude the white background but can confuse light material with background. Let X and Y be centered, standardized horizontal and vertical coordinates under those weights. Positive y points down.

| Control | Statistic |
|---|---|
| X and Y position | Weighted centroid in pixels |
| Width and height | Weighted standard deviations of x and y, not bounding box limits |
| Tilt | Weighted mean of XY |
| Profile bend | Weighted mean of X²Y |
| Brightness | Weighted mean of g |
| Red versus blue | Weighted mean of R − B |
| Green versus magenta | Weighted mean of G − (R + B)/2 |
| Contrast | Weighted standard deviation of g |
| Right and lower light | Weighted mean of Xg and Yg |
| Area | Sum of w |
| Edge strength | Sum of absolute vertical grayscale differences divided by 4,096 |
| Color range | Weighted mean of the difference between the largest and smallest RGB channel |
| Horizontal skew | Weighted mean of X³ |

The last four were withheld from the 12-control optimization. They serve as extra checks on that experiment. They become fitted targets in the exploratory 16-control experiment. Some traits have natural dependencies, such as area and width. Holding area fixed when increasing width may require a change elsewhere. These are measurable proxies, not anatomical labels for straps, toes or heels.

## Calibration and editing

1. For each style, draw 256 Gaussian vectors and their opposites. Use one shared texture draw within each pair. Measure the 512 outputs, estimate within-style standard deviations, and regress standardized paired differences on the Gaussian vectors. There are 67,584 calibration renders. A fresh random vector for the same style is a held-out sample of the generator, not a previously unseen real-world photo.
2. The single-PC method chooses the axis of largest absolute response separately for each trait. Different traits can choose the same PC. Orthogonal rotation uses the row polar factor of the 12 × d response matrix M. Completing it with the right null space gives a square orthogonal map, preserving the original standard normal distribution when sampling. Slider steps are then scaled to the requested predicted change. This scaling and manual editing do not carry that distribution guarantee.
3. Linear inverse uses the Moore–Penrose inverse of M. It cancels all other predicted first-order changes for a full-row-rank M before the step limit. Exact cancellation in this fitted approximation does not imply cancellation after rendering. The remaining 1,392 directions across styles have zero fitted effect on the twelve readings. Unit probes on those directions still produced a median maximum actual shift of about 0.16 SD in the first evaluation.
4. Adaptive mode estimates the final pixel measurements' Jacobian around the current sample with centered differences at ±0.55 latent units. It mixes 90% local response with 10% style response. A damped least-squares inverse with regularization 0.012 makes up to eight corrections toward the target. Retain the candidate with least squared error, including the starting point. The second pass re-estimates a Jacobian if the remaining error norm exceeds 0.13, using ±0.275, a 95% local weight, regularization 0.005 and six further corrections. All methods limit the norm of the final displacement to three latent units. The 16-control method uses the same process and purely local response estimates for the four extra rows.
5. Adaptive control is a search for the requested intervention within this generator. It does not create 16 statistically independent random causes. Feature labels, image quality and separability outside the controlled statistics have not been established. At fixed style and texture, the local smooth response has at most d independent directions. More controls and additional constraints can make the inverse poorly conditioned. Hard changes in patch selection and clipping can defeat a local fit.

## Evaluation protocol

A success requires the requested signed change to land within 0.15 SD of ±0.60 and **every** other checked reading to remain within ±0.15 SD. All readings are normalized per style. The initial evaluation uses six new latent vectors per style, 12 traits and two signs. The 19,008 attempts share 792 underlying samples. Styles receive equal weight regardless of frequency. For the second pass, 132 fresh latent vectors supply 3,168 paired comparisons across all methods. All 16 mode reuses these samples, adding eight requests per shoe. The all-16 comparison is exploratory and has no further unseen audit features. Each metric is an empirical success rate on this generator.

See scores.json for results by method and feature on both original evaluations, extended_scores.json for the 16-control experiment and summary.json for additional diagnostics. results.npz stores differences as sample × method × signed target × measured property. The first half of the signed targets is positive. The second half is negative. refresh.npz adds the second pass. extended.npz contains only the expanded method. The first twelve targets in each sign group match the earlier methods. examples.json gives browser measurements for the three illustrations in edits.png.

## Reproducing the experiment

Run from the extracted directory on Linux with Python 3.12, NumPy, Matplotlib, Node.js 24 and a recent g++ with OpenMP. The optional illustration script needs ImageMagick 6 and DejaVu Sans. Rebuilding viewer and reading existing results requires no C++ compilation. The run directory includes the six selected category models and shared patch bank. The history records earlier candidates, whose weights are in the original training archive only.

```sh
python build.py
node check.cjs
python analysis.py
python diagram.py
node examples.cjs
python examples.py
```

To rerun calibration and tests, use a copy of this directory. These commands replace its local maps and metrics.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7
g++ -O3 -std=c++17 -march=native -ffast-math -fopenmp -shared -fPIC render.cpp -o render.so
python verify.py
python fit.py
python evaluate.py
python report.py
python extra.py
python extended.py
python analysis.py
python diagram.py
python build.py
node check.cjs
```

The numerical kernel matched the JavaScript renderer on 18 paired inputs with maximum absolute difference below 0.000001 on a 0–1 scale in the original run. Platforms, compiler options and near-tied nearest patches can affect floating-point results. The Node checks use stub elements to validate the logic and canvas values. They do not validate browser layout. The rate estimates measure control on synthetic outputs, not quality relative to photographs.

The underlying [UT Zappos50K dataset](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) is for academic, non-commercial use. Credit Aron Yu and Kristen Grauman, *Fine-Grained Visual Comparisons with Local Learning* (CVPR 2014) and *Semantic Jitter: Dense Supervision for Visual Comparisons via Synthetic Images* (ICCV 2017). The archive contains fitted parameters and generated examples, no original dataset photographs.

## Results at a glance

| Method | Passed the 12 checks | Passed all 16 checks |
|---|---:|---:|
| Single PC | 2 / 3,168 | 0 / 3,168 |
| Rotation | 190 / 3,168 | 53 / 3,168 |
| Linear inverse | 479 / 3,168 | 122 / 3,168 |
| Adaptive | 2,781 / 3,168 | 547 / 3,168 |
| Adaptive with second pass | 2,985 / 3,168 | 567 / 3,168 |
| All 16 with second pass | 2,304 / 3,168 | 2,172 / 3,168 |

The table compares only the same original 12 edit requests in both directions on the same 132 samples. Requiring the solver to preserve four more traits lowered the success rate on the original twelve checks but more than tripled the number meeting all sixteen. Across the expanded set of 4,224 requests, including direct changes to the extra four, All 16 passed 2,553 (60.4%). Right-side shading passed 93.2%, color range 15.9% and red versus blue 20.1%. Jointly preserving one measure of chromaticity while changing another was particularly hard. Full disentanglement remains unproven even on a passing edit because other visible properties are unmeasured.
