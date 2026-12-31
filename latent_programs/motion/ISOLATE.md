# Which part of a video identifies the sequence?

**The background dominates the full-frame color match.** Keeping only object colors also works well on this particular sample. Each of the eight sequences shows a different category in a different setting. The pinned preview contains 52 RGB sequences and 52 unique category directories, so there is no within-category identity test here.

## Change one source of evidence

Take the color counts from foreground and background cells separately, dropping ambiguous boundary cells. Combining them gives 97.9% sequence retrieval at an offset of six samples. Keep the query's foreground counts and its total number of background cells fixed. Substitute the background color proportions from another sequence at the same query index. Keep gallery counts untouched.

Across all 672 such substitutions, the match followed the **donor background in 93.6%**, the **original subject in 2.7%** and neither in 3.7%. This follow-up intervenes directly on the histogram. It tests which evidence controls that particular lookup. No image was composited. The earlier [unfiltered test](README.md#a-real-video-shortcut) retained boundary cells and scored 99.0%.

## More than one reference

Each query competes against all eight sequences at identical gallery indices. Choose the best similarity over the supplied references for each candidate. Uniform credit for ties, including all-zero scores. Chance is 12.5%. Each column uses the same 96 query views, with 12 correlated observations per sequence. Offsets wrap modulo 12 and describe time-sampled frames. They do not denote fixed angles. Median separation of the camera forward axes at +6 was 63.9°.

| Retrieval accuracy | +1 | +3 | +6 | Best of +5,6,7 | Best of +3,6,9 |
|---|---:|---:|---:|---:|---:|
| Foreground color, 128 frame | 92.2% | 86.1% | 84.8% | 94.1% | 96.2% |
| Background color, 128 frame | 97.9% | 99.0% | 95.8% | 99.0% | 99.0% |
| Isolated color, 256 crop | 99.0% | 97.9% | 100% | 100% | 100% |
| Isolated gray, 256 crop | 69.8% | 61.5% | 60.4% | 71.9% | 77.1% |
| Silhouette, 256 crop | 37.5% | 24.0% | 24.0% | 30.2% | 34.4% |
| Interior SIFT, 256 crop | 25.3% | 17.1% | 19.8% | 22.5% | 27.1% |

The isolated crops retain a distinctive palette, including a green shirt, yellow scraper and orange ball. Only 8 of 96 queries at +6 produced verified SIFT matches to the true crop. Three spread references raised that to 16. Strict interior matching on foreground cells in the original frames yielded no verified true matches. Three pacifier views had no fully interior foreground cells. All were kept. Cropping changes scale, resolution and aspect handling, so the gain over the full-frame foreground control cannot be attributed to masking alone.

## Reproduce and inspect

Run in `latent_programs/` with the [motion environment](README.md#reproduction) after `python -m motion.real` has prepared the eight sequences, source MP4s and metadata. The extra range reads are 262,144 bytes for the ZIP directory and 9,182,347 bytes for the eight mask members, cached under `cache/motion/`. The [pinned uCO3D examples](https://huggingface.co/datasets/facebook/uco3d/tree/56f6662a6aada86f8da7a6087330ba46e7e48dd3) supply the masks. No weights were fitted. Providing masks bypasses foreground discovery.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest motion.test_isolate
OPENBLAS_NUM_THREADS=1 python -m motion.isolate
```

- [Source and feature extraction](isolate.py) check ZIP CRCs, RGB hashes and each decoded RGB frame against the original probe. The mask video uses the same frame indices, with a timestamp check within one frame. Threshold the first mask channel at 127. Median absolute mask-area discrepancy relative to the metadata was 0.81%. Four motor-vehicle views differed by 14.7–22.4%. The masks can include other objects or omit parts. Keep these cases visible.
- For the 128 frame, area-resize the original masks to cell-pixel coverage. For the crop, replace excluded pixels with neutral gray at source resolution, crop the bounding box and resize its longer side to 240 pixels, preserving aspect on a 256 square. Keep pixels with selected coverage ≥0.99999, erode by one pixel, then keep only complete 4×4 cells.
- Compare square-root normalized histograms of the existing codec's RGB5 cell means, using eight bins per channel. Gray uses eight bins of channel-average intensity. Silhouette compares normalized 32×32 coverage by cosine similarity. The [local matcher](identity.py) requires at least four distinct mutual SIFT matches passing a 0.8 ratio threshold and a 3-pixel similarity-transform RANSAC. Keypoint centers must be farther than 5.5 keypoint diameters plus one pixel from excluded cells. No evidence gets a zero similarity.
- [Results](../run/motion_isolate.json) include per-query scores, candidate indices, support counts, mask quality and the histogram substitution summary. These are descriptive checks on eight sequences. A stronger identity experiment needs similar-looking objects from the same category and the same physical object in multiple settings.
