# One grid from words

A text prompt generates a single 32 × 32 grid, decoded once to 128 × 128 RGB. The model uses no foreground masks, separate background, alpha blending, retrieved object grids or stored photos. It fails to draw recognizable subjects on most of these examples. For a comparison that uses layers, see [the separate experiment](../fullscene/README.md).

![All twelve seed zero comparisons](example.png)

The left member of each pair is the original single-grid [grammar](../program.py). Both versions use the same sampled layout. The 12 hand-written prompts and three seeds are development examples. [All 36 traces](../run/continuum_draws.jsonl) include explicit split codes and final pattern and gain choices. These examples do not measure any of the eight official benchmarks.

## What went wrong

Seed 2 selected layout 98 for both “A horse standing in a grassy field” and “A giraffe beside an elephant in a field”. The two generated PNGs are byte-identical. The text enters once, through the distribution over 512 global layouts. Once that index is chosen, the remaining random choices depend only on the layout and seed. A single 9-bit choice cannot carry independent control of subjects, number, arrangement, action, surfaces and setting in open-ended text. The seed provides variation but no additional instruction.

A follow-up should carry explicit subject handles and learned relations through each subdivision. A handle should condition the distribution of local splits, including splits where subjects interact. It should not require a stored object image. Check whether changing one noun or relation at a fixed layout and seed changes the relevant spatial structure in held-out combinations. Changing the seed based on the prompt could conceal collisions without solving this problem.

## Mechanism and training

1. Use the earlier caption counts in [grammar.npz](../run/grammar.npz) to select a coarse 8 × 8 RGB layout. This stage learned from COCO and DOCCI. The new refinement stage learns from 17,837 COCO photos in the fitting partition. No class labels, polygons or descriptions enter refinement.
2. For each scale draw 16 distinct parent locations per photo. Subtract each parent mean from its four child RGB5 triples. Quantize the resulting 12-vector with 128 mini-batch k-means centers. Each center is a signed 2 × 2 color change, with zero spatial mean up to floating-point error. Clipping at generation may change the mean.
3. Fit a decision tree on 285,392 parent observations per scale. Up to 384 leaves hold smoothed histograms of the 128 split choices. The 10 parent features summarize position, color and surrounding coarse edges. The four additional features measure how already generated cells just above and left continue the local edges. [All feature definitions](grid.py) are explicit. Advance diagonally across the image to avoid looking ahead.
4. Refine from 8 to 16 and from 16 to 32. The earlier local brightness grammar draws a pattern ID and gain for each 4 × 4 cell. Decode with the same learned [dictionary](../run/book.npy). A saved program can replay just the chosen offsets and atoms. To change a contrast locally, edit a split ID and replay with the other choices fixed. To resample dependents use the override grids in [Canvas.sample](generate.py), with −1 for free choices.

[Observed mean negative log probability](../run/continuum_fit.json) in bits per split on 31,072 held-out observations per scale from 1,942 photos follows. Both conditional tests supply real prior cells, unlike free generation. These values exclude the model cost and residuals. They measure predictability of quantized local changes.

| Scale | Marginal | Parent features | Also use already generated neighbors |
|---|---:|---:|---:|
| 8 → 16 | 6.468 | 5.887 | 5.537 |
| 16 → 32 | 6.404 | 5.686 | 5.297 |

Neighboring cells help predict local structure. The extra structure in the free samples often looks like noise. There is no evidence here of better object recognition.

## Reproduce

Use the `latent_programs` directory. The sampler and report require NumPy, Pillow and DejaVu Sans for captions. The report writes three comparison sheets to `cache/fullscene/direct{0,1,2}.png` and rewrites the traces. The two samplers reuse the same starting layout for each prompt and seed.

```sh
python -m continuum.generate "A horse standing in a grassy field" --seed 2 --out cache/horse
python -m continuum.report
python -m unittest continuum.test_grid
```

To reproduce fitting on Runpod use Python 3.11, one OpenBLAS thread and two OpenMP threads. This fetches the pinned COCO training data, extracts the shared grids and overwrites the fitted checkpoint.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m pip install numpy==1.26.4 scipy==1.15.3 Pillow==11.3.0 pyarrow==15.0.2 requests==2.32.5 scikit-learn==1.6.1
python -m regions.sources
python -m scenery.extract
python -m continuum.fit
```

The [checkpoint](../run/continuum.npz) contains the final trees and split centers. The fit also computes the simpler controls. Refits may vary across CPU math libraries. [COCO 2017 source and credit](../regions/DATA.md). Only image ID and license metadata from annotations were needed in the extraction step. See [earlier training sources](../README.md) for the shared layout model.

Runpod CPU5c worker `esg5elva7x0bdr` ran from 02:27:04 to confirmed EXITED by 02:30:05 UTC on 2026-12-31. Eight vCPUs at $0.28/hour imply about $0.0141 compute including downloads. The billing endpoint still had zero records for the pod at verification. This is an estimate.
