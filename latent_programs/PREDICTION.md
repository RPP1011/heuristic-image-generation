# Does prediction change the learned visual vocabulary?

**Yes. It favors smoother continuations.** Adding both losses cut corner RMSE by 5.4% and 2× detail RMSE by 2.5% relative to reconstruction training. The gains largely disappeared with a center hole and were small at 4×. The new dictionaries still represent local brightness structure. There is no evidence in these results of objects or consistent semantic parts.

![Eight 16 × 16 starting IDs after four different objectives](prediction.png)

Read down a column to follow a shared starting ID. In the first fit, #220 has an isolated bright lower-right corner under reconstruction. Both fits with masking replace it with a broad diagonal transition. #89 loses a narrow bright horizontal stripe. Cross-scale training alone preserves much of that stripe. The illustration deliberately selects the eight largest squared changes between the combined and reconstruction dictionaries. IDs start aligned, but assignments can drift. The same index need not retain its meaning.

**Try it.** Run `python build.py` and open `prediction.html`. Compare the largest differences with the most frequently selected IDs or a systematic sample. Choose a scale and any of the 256 IDs to see its four children, selection frequency and gradient fit. The demo uses the first training sample, seed 410. The results table pools three samples. The public build uses synthetic replay inputs. The optional evaluation build adds one real patch per scale from each of the first 96 validation photos.

## Did the rest of the vocabulary change too?

Fit a plane to each normalized tile after training and compute the share of its variation explained by horizontal and vertical gradients. All 256 patterns get equal weight. A perfectly straight brightness ramp scores 100%. A symmetrical stripe can score near zero. This is a geometric diagnostic, not a semantic score.

| Training objective | 8 × 8 | 16 × 16 | 32 × 32 | 16 × 16 entries with at least 80% explained |
|---|---:|---:|---:|---:|
| Reconstruction | 45.2% | 45.4% | 45.3% | 25.0 |
| + Masked | 54.1% | 53.6% | 53.7% | 48.3 |
| + Cross-scale | 50.1% | 46.2% | 45.2% | 25.3 |
| + Both | 57.2% | 54.0% | 53.7% | 43.7 |

Counts are averaged over three subsamples. At 16 × 16, weighting by actual selection frequency on the four corner tasks also raises the plane fit from 52.2% to 56.9% for both losses. That diagnostic counts visible patches with standard deviation above 4. Mean squared differences between adjacent pixels in the normalized 16 × 16 templates fell from 0.135 to 0.106. Masking drove most of the shift. The extra cross-scale loss changed the finest parent level most.

## Prediction results

Lower RMSE is better. Scores are in grayscale intensity units on a 0–255 scale. Reconstruction PSNR is measured separately on RGB images and higher is better.

| Training | Missing corner | Missing center | 2× detail | 4× detail | RGB PSNR |
|---|---:|---:|---:|---:|---:|
| Reconstruction | 38.260 | 29.169 | 14.275 | 25.858 | 28.112 dB |
| + Masked | **36.057** | **29.109** | 14.187 | 26.436 | 28.111 dB |
| + Cross-scale | 38.686 | 29.186 | **13.883** | **24.617** | 28.110 dB |
| + Both | 36.196 | 29.166 | 13.912 | 25.771 | 28.109 dB |
| Resize the original 4 × 4 patterns | 37.113 | 28.829 | 13.723 | 23.949 | 28.114 dB |
| Visible mean for masks, bilinear for detail | 41.393 | 34.585 | 13.832 | 20.887 | — |
| Separate linear predictors | 29.987 | 22.879 | 12.220 | 19.634 | — |

Bold marks the best of the four matched vocabulary fits. The center hole and 4× task were unseen during those fits. The linear baseline gets a separate ridge regression trained for **each** size and task, including center and 4×. It uses the same first sample of training patches, more parameters and no shared discrete template constraint. It is a reference for achievable prediction quality. Its advantage on corners and 2× suggests a single global template per patch leaves useful local information unused.

- The combined-minus-reconstruction RMSE differences had paired 95% photo bootstrap intervals of [−2.096, −2.032] for corners, [−0.024, +0.019] for the center, [−0.370, −0.356] for 2× and [−0.110, −0.062] for 4×. These cover image sampling only. The 4× change reversed direction across training samples. Both trained tasks improved in all three fits.
- The combined 2× gain was concentrated on 8 × 8 patches, where RMSE fell from 14.550 to 13.596. At 32 × 32 it shifted from 14.221 to 14.215. Even simple bilinear interpolation beat the combined model on pooled 2× error.
- On two illustrative 16 × 16 bottom-right masks, COCO 5001 went from 154.53 to 14.02 RMSE when the combined model kept the corner dark. COCO 7816 went from 66.29 to 123.23 when it extended a dark edge into a bright area. These were selected after evaluation as the largest win and loss among 96 patches at (64, 64). They illustrate the mechanism and do not estimate the average gain.

## What changed in training

All four fits use the [previous experiment's](EVOLUTION.md) initial three-level dictionary before correction feedback. They share the frozen 4 × 4 primitives, 256 entries at each larger scale, identical 2 × 2 composition, and the same sampled patches and number of rounds. Each learned vocabulary adds 9,216 bytes. Each parent stores four child IDs and their quantized offsets and gains.

1. **Reconstruct.** Select a pattern and least-squares brightness offset and nonnegative gain using all pixels. Measure full-patch squared error.
2. **Mask.** Hide each quadrant in turn. Select the ID, offset and gain using only the three visible quadrants. Score only the hidden pixels. Summing the four disjoint targets gives one patch worth of errors.
3. **Predict fine detail.** Average nonoverlapping 2 × 2 blocks. Select a pattern and fit its amplitude using only these averages and downsampled templates. Repeat the observed averages, then add the scaled high-frequency component of the template, which has zero mean in each block. Measure error against fine pixels. Clip for evaluation. The 4× test substitutes 4 × 4 averages.

The reconstruction loss is always present. Added losses each have unit weight. The update freezes the current assignments and gains, accumulates gain times residual per affected coordinate and divides by summed squared gains floored at one. It takes 70% of this correction, normalizes, then projects back onto four children from the same fit. For cross-scale the error is already a high-frequency residual. This is an approximate projected least-squares update with reassignment, with no neural layers or backpropagation. Quantization and reassignment can increase a loss. No new operator or choice of scale was learned.

## Protocol and scope

Use the same pinned COCO training shards and source split as the previous experiment. The base vocabulary was pretrained on the larger training partition. Each of seeds 410, 411 and 412 samples 32,768 aligned patches without replacement per scale from 5,255 training photos with patch standard deviation above 4. Each arm gets eight updates per scale. These are overlapping resamples with shared initialization, not independent pretraining runs.

Evaluate all aligned patches of all 4,952 separate COCO validation photos at 128 × 128. The training contrast cutoff does not filter prediction scores. Each photo, scale and resample gets equal weight in mean squared error before taking the square root. All four corners have equal weight. This differs from the earlier bottom-right-only, contrast-filtered probe. We have used this validation set for earlier experiments. No validation examples enter fitting. The photo bootstrap uses 2,000 paired draws and seed 413. The RGB codec retains the earlier adaptive allocation with the original dictionary in both 4 × 4 slots. The ceiling of 27,648 bits includes the extra dictionaries amortized across validation photos. This isolates parent learning from the previous correction updates. Text-to-image quality and semantic control were not measured.

## Reproduce on Runpod

Use the [existing training environment](README.md#reproduce-the-training-run) and the archived `run/book.npy` and `run/vocabulary.npz`. Use a fresh copy to preserve recorded outputs. CUDA reductions may vary. One A40 at $0.59/hour with a 24 GB temporary disk ran for about 140 seconds, roughly $0.023 of compute before storage and billing adjustments. It was stopped after download verification.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python evolve_data.py
python fit_predict.py
python measure_predict.py
python predict_linear.py
python summarize_predict.py
python build_prediction.py cache/predict_examples.npz
python -m unittest -q
python check_prediction.py  # optional, needs Playwright and Chromium
```

[Aggregate metrics](run/predict.json) include per-size and per-seed RMSE. Shape rows in scale order contain mean plane fit, number at or above 80%, count of identical four-child IDs, neighbor difference energy and selection-weighted plane fit. Each `predict_scores_SEED.npz` has rows in the ID order of `run/evolution_scores.npz`, verified against the current validation IDs. Columns are corner, center, 2× and 4× MSE at each of 8, 16 and 32 pixels, followed for codecs by RGB MSE and payload bits. The linear archive stores the same first twelve measures as three groups of four. The learned child triples and selection histograms are stored separately. Raw photo patches stay outside version control.

## Manual decoder test

Can a hand-written code recover a better patch when prediction fails? On the selected COCO 7816 example above, hold the three context tiles fixed and edit only the fourth. Each tile stores a 5-bit level repeated in RGB, an 8-bit ID and a 4-bit gain index, plus two tag bits. A split bit and four 29-bit leaves cost 117 bits.

| Source of bottom-right code | Grey level, pattern ID, gain index | Corner RMSE |
|---|---|---:|
| Masked prediction encoded into a leaf | 14, 232, 13 | 122.13 |
| Hand-selected narrow right edge | 26, 64, 12 | 37.36 |
| Ordinary encoder with the true corner visible | 26, 97, 12 | 35.25 |
| Exhaustive search of all 131,072 single grey tiles | 26, 97, 12 | 35.25 |

The 16 × 16 masked predictor selected #219 and produced 123.23 RMSE before quantization. Encoding its proposed 8 × 8 corner selects #232. The manual choice was made after looking at the target. It reduced error by about 69% relative to the encoded prediction and changed no other decoded pixel. Here the visible-target encoder already matched the best single tile. The failure was inferring a hidden corner. The residual error shows the limit of this particular single-tile representation. This is a selected illustration and supplies no estimate of automatic prediction gains.

Reproduce the three decodes without any source data. These are real program edits using the existing tree decoder.

```python
from manual_case import write_tree
from predict import library
from vocabulary import decode

levels = library("joint", 410)[:3]
context = [(29, 161, 10), (21, 102, 14), (21, 208, 13)]
for corner in [(14, 232, 13), (26, 64, 12), (26, 97, 12)]:
    bits = write_tree(context + [corner])
    image = decode(bits, levels, side=16)
```

After running `measure_predict.py`, run `python manual_case.py` to build `manual_case.html` from the local evaluation patches. Move the sliders, select any of the 256 learned tiles, and export a bitstream as JSON. The optional `python check_manual.py` replays five browser exports through the Python decoder.
