# ImageNet-1K results

**66.208% top-1 and 83.630% top-5** with shift and zoom, evaluated on 50,000 validation images. We counted 33,104 correct first choices, 104 correct predictions above the 33,000 threshold for 66%. Compared with the previous 48.060% classifier, the change was +18.148 points, or 9,074 additional correct predictions. The final rule corrected 10,537 previous errors and introduced 1,463. The paired 95% interval for that change was +17.749 to +18.547 points.

| Validation stage | Top-1 | Top-5 |
|---|---:|---:|
| Previous full pipeline | 48.060% (24,030) | 70.516% (35,258) |
| New classifier before final score adjustments | 63.124% (31,562) | 81.118% (40,559) |
| New classifier after score adjustments | 65.666% (32,833) | 82.792% (41,396) |
| Average of two patch sampling densities | 66.180% (33,090) | 83.492% (41,746) |
| Additional shifted or zoomed views | 66.208% (33,104) | 83.630% (41,815) |

## Extra inference experiments

After the first validation pass, we ran another round of experiments with the same trained weights. No validation labels or predictions were used to tune the weights or choose view settings. This was a repeated benchmark evaluation. It would take a new test set to estimate performance on unseen data independently of the experiment history.

We measured the effect of denser patch sampling on the training holdout with the initial classifier. We compared four weights on the dense view using the first 160 shards in the shuffled training order. The existing grid steps by six pixels on the three largest views, while the denser one steps by three throughout. We combined class scores before applying the conditional adjustment.

| Dense fraction | Development top-1 | Development top-5 |
|---:|---:|---:|
| 0 | 69.180% (8,855) | 85.227% (10,909) |
| 0.5 | 69.750% (8,928) | 85.633% (10,961) |
| 0.75 | 69.211% (8,859) | 85.312% (10,920) |
| 1 | 68.250% (8,736) | 84.617% (10,831) |

The selected dense weight of 0.5 improved confirmation from 5,408 to 5,441 correct out of 7,680. We also compared moving the image one pixel down and right, adding a centered zoom, and combinations of these with the original view. This search used 128 shuffled shards. The best development result was 7,165 of 10,240, compared with 7,094 using the original grid. The winning weights were 40% on the original image, 20% on the one-pixel shift and 40% on the zoom. On the corresponding confirmation subset, the number correct rose from 4,322 to 4,346 out of 6,144. A change needed more than ten additional correct development predictions to qualify. We compared the two searches by their top-1 gains on their respective development subsets, which overlap and differ in size. Only a larger gain than the mixed-density rule triggered a separate shift and zoom validation pass.

The difference in top-1 accuracy between shift and zoom and the mixed-density rule was +0.028 points. The approximate paired 95% interval was -0.142 to +0.198 points. The intervals here account for paired image outcomes, excluding variation across training runs and any effects of repeated benchmark use.

The selected inference rule added +0.542 points over the single-grid result, correcting 1,002 of its misses and losing 731 correct predictions. Relative to the prior 48.060% pipeline, the final top-1 count increased on 981 classes, tied on 9 and decreased on 10. The sample of 12 one-image replays is recorded in jitterval.log.

## Original grid and classifier comparisons

The following sections cover the first pass through validation, before the additional inference experiments. Use `python views.py` to recompute the comparisons above. Use `python final.py image.jpg` to run the selected recipe.

| Comparison | First-choice errors | Net points | Approximate paired 95% interval in points |
|---|---|---:|---:|
| Previous pipeline to new first pass | 9,558 corrected and 2,026 introduced | +15.064 | +14.663 to +15.465 |
| New first pass to final | 2,479 corrected and 1,208 introduced | +2.542 | +2.305 to +2.779 |
| Previous pipeline to final | 10,360 corrected and 1,557 introduced | +17.606 | +17.207 to +18.005 |

The first pass includes the new nine-scale feature extractor, regularized class scores, selected penalties, weight compression and score normalization with exponent 1.35. These changes were tested together. The second comparison isolates the final decision rule, including any change to normalization, frequency correction and conditional reranking on exactly the same scores. The intervals measure variation across matched images conditional on the two fits. They omit variation from retraining, repeated benchmark use and tuning.

The new method improved top-1 counts on 973 classes, tied on 14 and declined on 13. Each class has only 50 examples. The counts for correct answers at ranks one through five were 32,833, 4,867, 1,883, 1,069, 744. The other 8,604 answers fell outside the top five.

## Training-only search

A 132-class pilot compared four sampling densities using 4,096 fitting images and 2,048 comparison images. The best top-1 counts by spacing were 1,067 for fast, 1,076 for balanced, 1,106 for mid and 1,106 for dense. We picked mid for the full fit. This small pilot cannot establish whether using dense sampling throughout would help on all 1,000 classes.

We then fit 1,241,487 images, chose settings on 24,800 development images and checked the frozen settings on 14,880 more. Each split comes from the training set. A fresh fit used all 1,281,167 images before scoring validation. The original image files come from the same pinned mirror as the previous experiment. The validation set was used in that earlier experiment as well.

| Training holdout | Before adjustments, top-1 | Before adjustments, top-5 | After adjustments, top-1 | After adjustments, top-5 |
|---|---:|---:|---:|---:|
| Development | 65.798% (16,318) | 82.956% (20,573) | 69.048% (17,124) | 84.895% (21,054) |
| Confirmation | 66.841% (9,946) | 83.743% (12,461) | 70.060% (10,425) | 85.470% (12,718) |

We compared seven sets of penalties using uncompressed weights and an approximate score normalization. The first three penalties control variation within the true class and the last two control false positives ranked 1–2 and 3–8. The selected row is marked below. These comparisons precede the four-bit conversion and recalibration, so their absolute scores can differ from the first pass above.

| Penalties | Development top-1 | Development top-5 |
|---|---:|---:|
| [0, 0, 0, 0, 0] | 58.645% (14,544) | 79.613% (19,744) |
| [45, 45, 45, 0, 0] | 62.266% (15,442) | 82.548% (20,472) |
| [0, 0, 0, 18, 7] | 64.657% (16,035) | 81.927% (20,318) |
| [45, 45, 45, 18, 7] | 65.637% (16,278) | 83.056% (20,598) |
| [45, 45, 45, 28, 11] | 65.060% (16,135) | 82.250% (20,398) |
| [18, 18, 18, 18, 7] (chosen) | 65.895% (16,342) | 83.089% (20,606) |
| [60, 60, 60, 12, 4] | 65.593% (16,267) | 83.444% (20,694) |

On the compressed classifier we tested 84 combinations of candidate count, frequency penalty and conditional weight. We selected the top 25 candidates, a log frequency penalty of 0.5 and a conditional weight of 0.4. The conditional model uses 512 other scores per class. On the same compressed classifier, the published reranking settings of 25 candidates, 0.5 frequency penalty and 0.25 conditional weight scored 17,057 correct on development. The selected settings scored 17,124. This is a comparison of the last scoring step alone. All settings and counts are in frozen.json. The relative residual of the initial ridge solve was 0.000483.

## Second search and component checks

We next tried 1,089 combinations of the direct score exponent, log frequency penalty and conditional weight, keeping the selected candidate set and the original normalization inside the conditional model. The best development count was 17,137 at [1.35, 0.25, 0.35]. The rule required a gain of at least 38 images to change the settings. The final choice was **[1.35, 0.5, 0.4]**, in the same order. See refined.json for the full grid and ablation.json for the confirmation results. The first search and second search both used the development split. The confirmation scores were calculated separately and did not guide selection.

| Decision rule | Development top-1 | Development top-5 | Confirmation top-1 | Confirmation top-5 |
|---|---:|---:|---:|---:|
| Winner of first search | 69.048% (17,124) | 84.895% (21,054) | 70.060% (10,425) | 85.470% (12,718) |
| Direct score with final exponent | 65.798% (16,318) | 82.956% (20,573) | 66.841% (9,946) | 83.743% (12,461) |
| Direct plus frequency only | 65.960% (16,358) | 82.770% (20,527) | 66.909% (9,956) | 83.770% (12,465) |
| Direct plus conditional only | 68.976% (17,106) | 85.355% (21,168) | 69.946% (10,408) | 85.894% (12,781) |
| Final choice | 69.048% (17,124) | 84.895% (21,054) | 70.060% (10,425) | 85.470% (12,718) |

## Verification

Run `python check.py` to recount the predictions and `python analyze.py` to regenerate paired.json and classes.csv. The CSV reports correct image counts out of 50 for each class, plus first-choice wins and losses. The validation arrays follow the numeric shard order in manifest.json. Only zero-based class IDs and labels are stored. README.md explains the input source, implementation differences and how to repeat the run.
