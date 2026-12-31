# Does the dictionary spend its bits in the right places?

Decision after inspecting weights, before reading eligible ShapeNetPart test0 ranks 513–640. The original decoder stores one five-bit choice in each of 32 regions. Estimate each region's average fraction of sampling mass from the frozen 2,048 training codes and the fourth power of the selected decoder weights. Sort by that fraction, breaking ties in slot order. Define quiet and busy as the lowest and highest eight. All options and assignments are fixed.

Use the six range views of each new identity and the direct least squared-error encoder. Evaluate against the original 2,048 samples, following the previous [capacity diagnostic](../run/assembly_capacity.json). This is a representation test with known orientation and dense input. It is separate from the independent-sample rotation experiment.

1. Replay each full learned code. Hold the quiet eight at their individual most frequent training options. Repeat for the busy eight. Compare with dropping eight arbitrary slots sampled once with seed 913. Each ablation retains 120 variable bits. No pixel reference is used for choosing the default.
2. Keep the quiet eight at their defaults. Reuse their 40 bits as second choices for the busiest eight. At each of those locations, choose the mean of two dictionary entries by exhaustive field error minimization, allowing repeats. Store the second choices in the freed slots, in order of increasing mass. Also try doubling the busy regions without dropping any to quantify the upper benefit of that extra capacity at 200 bits. Keep the 160-bit linear code as a control.
3. Score silhouette IoU over three oblique views, symmetric 3D distance, field squared error and top-1 identification of the corresponding uncompressed shell by invariant shape descriptors. Check mean effects and tails. Report paired intervals by resampling identities 10,000 times with seed 913. To retain the new 160-bit allocation require a gain of .01 IoU with positive lower bound, no worse mean 3D distance or identification rate, and at least parity with linear IoU. For the ablation hypothesis require that dropping busy costs at least .05 more IoU than dropping quiet with positive lower bound. This tests a particular use of the freed bits. A negative result does not establish that all reallocations fail.
4. Test orientation sensitivity by exact 90° permutations of the same dense field around each axis. Compare re-encoding each rotated input with rotating the original decoded field. This isolates weight and partition orientation from camera sampling, rounding and registration. Measure field SSE on the identical lattice. Include fixed grid and linear controls.

## Result

**The imbalance is real. Reallocating those bits to pairs of prototypes did little for average image quality.** Freezing the busiest slots cost .182 more overlap [.165, .199] than freezing the quiet ones. At 160 bits, averaging two prototypes in the busiest regions changed silhouette IoU by just +.0002 [−.0039, .0038] against the original. It lost on identification and trailed PCA. Keep the original renderer and the original code as the default.

![Mean share of decoder draws by region](usage.png)

| Intervention | Variable bits | Silhouette IoU | Mean nearest distance ↓ | Field SSE ↓ | Top-1 |
|---|---:|---:|---:|---:|---:|
| Full code | 160 | .6798 | .0426 | 143.5 | 30/128 |
| Reset eight quiet slots | 120 | .6745 | .0431 | 151.8 | 20/128 |
| Reset eight busy slots | 120 | .4925 | .0837 | 447.3 | 9/128 |
| Reset eight random slots | 120 | .6156 | .0573 | 301.0 | 14/128 |
| Reallocate from quiet to busy | 160 | .6800 | .0418 | 138.5 | 19/128 |
| Add 40 bits to busy | 200 | .6846 | .0413 | 130.2 | 25/128 |
| PCA | 160 | .6932 | .0391 | 95.4 | 7/128 |

Top-1 here matches decoded points against the original shell of the same observation. This isolates distortion and is a different task from [matching independent observations](MEMORY.md). The reset conditions save expanded codes with the fixed defaults filled in for replay. In the 200-bit variant the last five bytes append the eight second choices. In the 160-bit variant the same eight choices reuse the eight reset positions. Only the latter two require the special [pair decoder](budget.py).

![Ranked effects of resetting and redistributing choices](ablation.png)

## The four corners of object 545

This table had the **largest** silhouette loss after quiet-slot reset. Inspecting it after the test illustrates a failure and cannot estimate its frequency. Only four of the eight targeted slots differed from their defaults. Their 176 sampled points lay at four distinct corners below the surface. All 176 had nearest reference points with the same reserved part label, 48. The geometry changed locally in the field when we reset a single option. The global point sampler then redistributed its fixed number of draws, so other pixels may change too.

![One choice reset at a time with its original points in orange](corners.png)

| Slot | Option → default | Training uses | Sampled points here | IoU after reset |
|---|---:|---:|---:|---:|
| 3 | 1 → 30 | 7 | 31 | .773 |
| 7 | 30 → 19 | 22 | 52 | .759 |
| 10 | 23 → 0 | 20 | 45 | .769 |
| 15 | 3 → 0 | 15 | 48 | .772 |
| All four | | | 176 | .675 |

Full overlap was .814. The four entries appeared in 27 distinct training objects and co-occurred as a set in just three. After scoring, we checked the dominant nearest segment on each of the 64 training activations. Segment 48 dominated 61. Slot 7 option 30 had three uses in another category with three other segment IDs. This is evidence of context-dependent use. The counts alone cannot distinguish a shared support primitive from unrelated geometry in the same place. The vocabulary stores separate arrays under separate spatial addresses and has no parameter that means “repeat this leg at four offsets.” The height editor makes a different choice again, grouping same-height points by construction.

[Replay codes and activations](../run/assembly_corners.json) · [Inspect each intervention](corners.py) · [Full paired scores](../run/assembly_budget.json) · [Weight audit](USAGE.md)

## Orientation dependence

Rotate each uncompressed field by an exact quarter turn before projection, with no interpolation. A rotated version of the original decoded field has exactly the original squared error by permutation invariance. Re-encoding after rotation instead incurs the errors below.

| Model | Original SSE | Around X | Around Y | Around Z |
|---|---:|---:|---:|---:|
| Learned | 143.5 | 289.3 | 233.4 | 287.6 |
| Grid | 147.7 | 283.1 | 232.9 | 282.3 |
| PCA | 95.4 | 272.0 | 200.1 | 236.1 |

All three representations depend on canonical orientation. The PCA control shows that this sensitivity also occurs without a hard partition. The comparison changes how shape is presented to a fixed codebook. It does not determine how much of the problem comes from the training orientation distribution, dictionary size or locality of each option. Estimating orientation separately avoids having to rediscover every prototype at every angle.

## Reproduce

With the [same installation](README.md), run from `latent_programs`. All operations are local inference, analysis or replay of existing Runpod weights. No added training cost.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m assembly.fetch
python -m assembly.weight_use
python -m assembly.budget
python -m assembly.weight_board
python -m assembly.corners
# Change only slot 3 (zero-based) from 1 to its default of 30
python -m assembly.replay --hex 841e1ec3fe9aeefe73c335c00000009000030000 --set 3=30 --out cache/assembly/single_reset
```
