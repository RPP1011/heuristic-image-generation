# Cross-scene identity within MOVi-E categories

## Protocol recorded before inspecting asset repeats or scores

Use 128 px MOVi-E test shards 0–4. No fitting, threshold search or remote compute. Primary task is two-way choice of the same asset ID across different scenes, against a different asset from the **same category**. Both candidate instances must be visible in the **same reference scene and frame**. Thus the global reference background is identical for both candidates. Masks and metadata are supplied to construct and isolate evaluation examples. The comparator receives RGB features alone.

Within each scene keep one occurrence of each asset, preferring the largest peak visible area, then lower instance index. Use the query frame with most visible mask pixels. Choose the reference pair's frame maximizing the smaller mask area. Resolve temporal ties by earliest frame and require at least 64 visible pixels for all three observations. Include all admissible ordered triplets. Average correct choice within query asset, then equally across distinct query assets. A tie earns half credit. Chance is 50%.

The primary comparator uses the dot product of square-root normalized object RGB histograms, eight bins per channel from five-bit quantization. The simpler baseline chooses the closest mean five-bit RGB vector in Euclidean distance. Compare paired accuracy and report numbers of wins, ties, assets and scenes. Report background-only and brightness-only controls separately. These controls do not select the method. Use supplementary multi-view matching if possible. Repeated triplets share scenes and assets.

If fewer than 40 distinct query assets or 100 eligible triplets exist, also use test shards 6 and 7 together as a separate check, with new query scenes against references from shards 0–4 and identical scoring. Otherwise stop at 0–4. This is a diagnostic on synthetic renders, not evidence of generalization to new real objects.

## Descriptive controls specified after checking coverage, before scoring

The first five cached test shards clear both sample-size thresholds. No additional downloads. Use up to three shared reference frames. After the first, greedily select another by the same area criterion at least six frames from every preceding choice. Compare the single reference against the best feature match among three references on the same complete subset. Include a difficult subset where the two distances to query mean RGB5 differ by at most one unit, and another where the two reference mask areas differ by a factor of at most 1.25. Report paired, descriptive 95% intervals resampling query assets 10,000 times at seed 4408. These intervals condition on the chosen scenes and distractors.

## Outcome

**A color histogram identified the repeated asset 80.48% of the time, versus 71.41% for mean color.** That is a 9.07 percentage point improvement, with a descriptive paired asset interval of +7.00 to +11.17 points. The histogram won on 77 query assets, lost on 13 and tied on seven. Averaging over assets matters because individual assets contributed from a few trials to 644.

The five cached shards contained 78 scenes and 103 distinct asset IDs. All 103 cleared the pixel threshold in more than one scene. Of these, 97 had an eligible same-category competitor in a shared reference frame. There were 11,210 ordered trials across seven category IDs. Every scene contributed queries and references. No additional shards were used. These are many correlated comparisons of the same small asset pool.

| Fixed comparator | Mean accuracy by asset | Trial wins | Trial ties | Trial losses |
|---|---:|---:|---:|---:|
| Masked RGB5 histogram | 80.48% | 8,834 | 24 | 2,352 |
| Mean RGB5 | 71.41% | 8,029 | 0 | 3,181 |
| Gray histogram | 64.88% | 7,299 | 2 | 3,909 |
| Adjacent contrast histogram | 64.74% | 7,177 | 0 | 4,033 |
| Active codec pattern IDs | 51.85% | 3,550 | 4,712 | 2,948 |
| RGB5 histogram of bounding rectangle | 74.49% | 8,152 | 10 | 3,048 |
| Local background RGB5 | 49.55% | 5,351 | 331 | 5,528 |
| Whole background RGB5 | 50.00% | 0 | 11,210 | 0 |

The shared reference frame makes the whole-background tie inevitable. The more informative control samples only background pixels within eight pixels of each mask, using a square neighbourhood. It scored near chance. Including the entire bounding rectangle also hurt compared to clean foreground. Masks remove most background cues, but lighting, shadows and boundary mixtures remain. Other objects are excluded from both background controls.

The histogram still scored 75.51% against 58.69% for the mean on the 1,234 close-mean trials covering 90 assets. For comparable reference areas the results were 79.95% and 69.96% on 2,764 trials with 88 assets. Three references improved histogram accuracy only from 81.20% to 81.71% on 8,469 matched trials with 95 assets. Time separation within the same two-second clip does not guarantee a different visible surface.

Some category IDs group visibly dissimilar products. Category 14, which includes multiple similar shoes, contributed 5,025 trials across 29 query assets. The histogram got 74.15%, mean color 68.05% and pattern IDs 50.15%. One difficult example was `MARTIN_WEDGE_LACE_BOOT`, with 50.9% histogram accuracy across 57 trials. The simulator reuses the same textured digital asset across scenes. Success shows that its surface colors can help associate isolated observations. The experiment does not establish shape-based recognition, persistence through occlusion or autonomous extraction of instances.

## Implementation and reproducibility

[The evaluator](instances.py) uses the [official MOVi-E](https://github.com/google-research/kubric/tree/main/challenges/movi) 128×128 test data. Instance index i corresponds to mask value i+1. Pixel counts are recomputed at 128×128. The higher-resolution visibility metadata does not define eligibility. Only RGB-derived quantities enter comparisons. Category and asset IDs define the evaluation task.

Quantize each visible pixel with the codec's five-bit color rule before binning. Gray bins the average of the three quantized channels. Contrast bins the maximum absolute channel difference on adjacent foreground pairs. Pattern histograms use the earlier frozen [dictionary](../run/book.npy) on complete, aligned foreground 4×4 cells with nonzero gain. Exactly 812 trials lacked active pattern evidence in at least one observation. Unsupported comparisons receive half credit. For multiple views only score a reference frame when both candidates have evidence. No parameters were learned.

Run with the [motion dependencies](requirements.txt) from `latent_programs/` after staging test shards 0–4 in `cache/motion/`. The evaluator verifies the [source hashes](source.py) without downloading data.

```sh
python -m unittest motion.test_instances
OPENBLAS_NUM_THREADS=1 python -m motion.instances
```

[The result file](../run/motion_instances.json) records hashes, per-asset and category breakdowns, actual frames, candidates and outcomes. Scene rows map zero-based instance indices to the asset table. In each trace the final two strings encode the one-reference decision and the best available references in method order. The values 0, 1 and 2 represent loss, tie and win. All primary accuracies were independently reconstructed from those traces.
