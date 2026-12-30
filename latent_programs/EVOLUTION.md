# Which changes to the visual vocabulary actually helped?

**The codec improved. The larger learned patterns contributed very little beyond resizing the old ones.** With the same storage ceiling, the full system reduced pooled RGB squared error by 27.34% from the original. Against the simpler version with resized patterns and a learned correction dictionary, it reduced error by 0.083%. The useful discoveries were mostly smooth changes in brightness and a separate role for fine detail.

## What the encoder picked

![Ten most frequently selected non-flat patterns at each scale](vocabulary.png)

Each row shows the ten most frequently used first patterns in a complete four-scale encoding, before feedback. The model spends more detail on textured patches and collapses many smooth patches into larger regions. The common tiles show edges, ramps in different directions, and soft transitions. The pixel shares exclude flat color regions and count each pixel once. Shape names are human interpretations after fitting. No labels were supplied.

![Exact four-level ancestry of a brightness ramp](gradient.png)

At 8 × 8, rule 235 selected four copies of pattern 101. The four offsets in reading order are −43, −41, +42 and +42. The respective gains are 24, 24, 23 and 22. After assembly the parent is centered and scaled to unit RMS. At 16 × 16, rule 86 uses four copies of 235. At 32 × 32, rule 117 uses four copies of 86. This happens to be the most frequent parent at each of the three larger scales.

| Scale | First-pattern assignments | Distinct IDs used | Pixel share |
|---|---:|---:|---:|
| 4 × 4 | 3,250,485 | 256 | 64.10% |
| 8 × 8 | 222,335 | 256 | 17.54% |
| 16 × 16 | 12,032 | 253 | 3.80% |
| 32 × 32 | 303 | 74 | 0.38% |

The 32 × 32 dictionary had 182 entries with no direct use. The four-child structure, scale progression, and 256-entry capacity were fixed by design. Only IDs and coefficients were learned. This is evidence of geometric reuse. It does not establish automatic discovery of an operator, object, or semantic category.

Run `python build.py` and open `evolution.html` to inspect all entries and follow the child references. The bundled demo contains learned patterns only. Optional local examples from the evaluation run include real patches for the ten most used IDs per scale and the first four validation photos in file order.

## Reconstruction was the objective

The encoder allocated a fixed budget to reduce squared pixel error. The fit alternated approximate clustering and projection into the discrete vocabulary. Feedback used actual encoder assignments. There was no reward for guessing unseen content, producing realistic samples, or separating meanings.

| Model | Pooled RGB PSNR ↑ | Change from previous row |
|---|---:|---:|
| Original fixed 4 × 4 codec | 26.861 dB | |
| G0, vary detail per cell | 27.864 dB | +1.003 |
| G1, allow 8 × 8 parents | 28.114 dB | +0.250 |
| G2, allow 16 × 16 | 28.115 dB | +0.002 |
| G3, allow 32 × 32 | 28.114 dB | −0.001 |
| Feedback 1 | 28.196 dB | +0.082 |
| Feedback 2 | 28.229 dB | +0.034 |
| Feedback 3 | 28.248 dB | +0.019 |

### What explained the gain?

Every comparison below has access to the same adaptive encoder, including two detail slots in a 4 × 4 tile. The first slot always uses the frozen original dictionary.

| Alternatives to the full model | PSNR ↑ |
|---|---:|
| Only constant color allowed above 4 × 4 | 28.007 dB |
| Resize hand-built edges and cosine patterns | 28.097 dB |
| Resize original learned 4 × 4 patterns | 28.114 dB |
| Update only the parent tables at inference, keep old correction table | 28.117 dB |
| Use G3 parents with the new correction table | 28.244 dB |
| Resize old patterns and use the new correction table | 28.244 dB |
| Use all updated tables | 28.248 dB |

The correction table was learned jointly with the parent updates. These are swaps at evaluation time. The model with resized patterns did not have its own independent feedback run. G3 vs resizing before feedback was −0.00021 dB (paired 95% interval −0.00077 to +0.00037). After feedback the gain over resizing with the same correction table was +0.00359 dB (+0.00294 to +0.00427). The full model won on 48.3% of individual photos in the latter comparison. The average error advantage was tiny and uneven.

At **20% fewer bits** the full model reached 27.612 dB, higher than the original fixed codec at its full budget. Resizing plus corrections reached 27.599 dB at the same reduced budget. This is a fixed-rate comparison at two operating points. It does not measure a 20% reduction in lossless description length.

## Separate test of missing content

For each aligned patch with visible grayscale standard deviation above 4, hide the bottom-right quarter. Use only the other three quarters to choose a template and fit a continuous offset and nonnegative gain by least squares. Predict the hidden quarter and clip to [0,255]. Lower grayscale RMSE is better.

| Patch | Groups | Constant | Analytic | Resized original | Learned G3 |
|---|---:|---:|---:|---:|---:|
| 8 × 8 | 1,060,757 | 36.53 | 31.72 | **31.36** | 33.02 |
| 16 × 16 | 294,072 | 42.34 | 38.44 | **37.48** | 40.16 |
| 32 × 32 | 77,491 | 48.89 | 46.27 | **44.97** | 47.55 |

The learned parents lost to both stronger controls at every scale. This probe tested G3 before feedback. There was no post-feedback completion test. No conclusions about improved text-to-image generation or semantic editability follow from reconstruction. Inspect early to catch redundant patterns, but make predictive transfer a separate criterion for promoting an abstraction.

## Methods and reproducibility

- **Data.** Use the first two training shards of the [pinned COCO mirror](shards.txt) with the existing source-ID exclusion, leaving 5,255 photos. Start with the [earlier dictionary](run/book.npy), which saw the larger COCO training partition. Test on the 4,952 separate validation images at the same revision, resized to 128 × 128. Train and validation IDs are disjoint. The validation set was used in earlier work. Feedback and the reduced-budget test were exploratory follow-ups on that same split. No validation pixels were supplied to fitting. The 2,000 paired photo bootstrap replicates measure image sampling variation only.
- **Build.** Sample up to 180,000 aligned groups per scale without replacement, retain grayscale standard deviation above 4, and project each normalized group onto four children. Cluster the resulting representations with 18 spherical updates, reprojecting the centers after every update. At 8, 16 and 32 pixels, 152,674, 168,110 and 82,543 examples survived. A child has an 8-bit ID, an offset biased by 128 and an unsigned gain. Coefficients are rounded in units of 1/48 before normalizing the assembled tile. No gradient training is involved.
- **Encode.** At 4 × 4 choose color only, one pattern, or two sequential patterns for 16, 29 or 41 bits. At larger scales split for one bit plus four children or store a flat or detailed tile for 17 or 29 bits. Each tile has 15 color bits and each detail has an 8-bit ID and a 4-bit gain. Minimize squared error plus a rate penalty by tree traversal. Bisect the penalty per image and take the feasible side. This can leave bits unused. Full budget is 27,648 bits per image, reduced budget 22,118. Each extra parent table costs 3,072 bytes and the correction table 4,096 bytes, amortized across validation images and rounded up in bits. The common 16 KiB base dictionary, code, file headers and byte padding are excluded for every method. These are bitstream costs, not NPZ file sizes. Pooled PSNR is computed before byte rounding.
- **Revise.** Re-encode training photos after each update. For used parent patterns, collect mean-centered patches weighted by selected amplitude. For the second slot collect the residual after the first pattern. Normalize the sums, quantize correction shapes to signed bytes at 32 units per RMS and project parent shapes back onto their updated children. Preserve coefficients below 16 uses, though a child's appearance may change. In the first round, all 256 correction entries, all 256 8 × 8 parents, 177 16 × 16 parents and only six 32 × 32 parents qualified. The roles and update threshold are supplied. There is no open-ended split, merge or pruning search.
- **Compute.** One Runpod A40 at $0.59/hour with 24 GB temporary storage ran for about 4 minutes 20 seconds. Estimated compute cost was about $0.04. The worker was stopped after verifying downloads. Disk charges and billing rounding may differ.

Use the [training environment](README.md#reproduce-the-training-run) and a fresh copy of this directory on Runpod. The scripts replace the fitted artifacts. The demo and score summaries need only the offline dependencies. The browser checks use Playwright and Chromium.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python evolve_data.py
python fit_vocabulary.py
python measure_vocabulary.py
python revise.py
python audit_vocabulary.py
python summarize_vocabulary.py
python build_evolution.py .  # include local examples, omit the dot for patterns only
python check_evolution.py
python -m unittest -q
```

The [initial vocabulary](run/vocabulary.npz), [usage and probe results](run/evolution.json), [final revision](run/revision3.npz) and per-photo arrays in `run/*_scores.npz` are included. Each score row contains payload bits and total RGB squared error in the image ID order of `evolution_scores.npz`. CUDA reductions can vary slightly. The ancestry illustration and numerical narrative describe the archived run. Original photos and sample streams are excluded from Git.
