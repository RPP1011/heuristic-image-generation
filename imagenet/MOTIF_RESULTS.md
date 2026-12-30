# Do recurring nine-region arrangements improve ImageNet classification?

**The pairwise model remains the top-1 choice.** Learning the order of nine regions helped a smaller classifier on the training holdout. That gain did not carry over to the full model at the selected weight. The new branch traded 28 correct first choices for 25 additional top-five hits across 50,000 validation photographs. Both changes are small relative to the uncertainty in the paired comparison.

| Model | Top-1 | Top-5 | Correct first | Correct in five |
|---|---:|---:|---:|---:|
| Previous pairwise model | 66.366% | 83.568% | 33,183 | 41,784 |
| With ordered neighborhoods | 66.310% | 83.618% | 33,155 | 41,809 |

| Criterion | Errors corrected | New errors | Change in percentage points | Approximate paired 95% interval |
|---|---:|---:|---:|---:|
| Top-1 | 108 | 136 | −0.056 | −0.117 to +0.005 |
| Top-5 | 98 | 73 | +0.050 | −0.001 to +0.101 |

The same 1,000 classes had 50 validation examples each. Top-1 counts improved for 85 classes, stayed level for 800 and declined for 115. All 50,000 ranked baseline lists matched the saved top-five IDs from the preceding run. Single-image inference matched the batched top-five IDs for both classifiers on all 12 replay checks.

The regularization and class scaling parameters came from development data. The ordered branch used a ridge penalty of 0.05 and a scaling exponent of 1.6. It was refitted on all 1,281,167 training images and added to the previous score with a fixed multiplier of 0.024. The experiment tested one transfer weight without tuning it on validation. The smaller classifier and the full classifier make different errors. A useful next test would fit a score correction on out-of-fold errors of the full classifier, using training images only.

## Does the classifier use positions?

The compact experiment reserves 14,880 training images for confirmation. Each branch learns 384 Gaussian components and produces 74,112 features. We use the same neighborhoods and test the same blend strengths. Both branches selected a weight of 0.10 on the separate 24,800-image development set. Adding ordered neighborhoods to the compact pairwise model gave 58 more correct first choices on development. The unordered branch gained 34.

| Compact comparison on confirmation | Top-1 | Top-5 | Top-1 hits |
|---|---:|---:|---:|
| Pairwise baseline | 45.618% | 66.996% | 6,788 |
| Pairwise + unordered | 45.605% | 67.446% | 6,786 |
| Pairwise + ordered | 45.786% | 67.487% | 6,813 |
| Pairwise + permuted | 45.625% | 67.251% | 6,789 |
| Unordered alone | 30.968% | 52.278% | 4,608 |
| Ordered alone | 31.472% | 52.554% | 4,683 |
| Permuted alone | 17.319% | 33.569% | 2,577 |

The compact pairwise refit differs from the archived compact run on 65 first choices, with four additional hits. The table compares all additions against the same fresh refit. Its ordered blend corrects 167 errors and introduces 142. The gain of 0.168 percentage points has an approximate paired 95% interval of −0.064 to +0.400. Against the unordered blend, the ordered blend gains 0.181 points with an interval of −0.046 to +0.409.

The intervention moves all eight outer regions within each 3×3 neighborhood while preserving the center and the collection of sampled regions. This leaves their mean unchanged. The ordered classifier loses 2,106 top-1 hits on its own. Combined with the compact pairwise model, it loses 24 of its 25 extra hits. This experiment establishes sensitivity to the arrangement of regions. The permutation also creates unfamiliar combinations, so the size of the drop cannot be interpreted as the benefit of learning positions. The separately trained unordered control is a better measure of that benefit.

## What one pattern looks like

In [the interactive atlas](patterns.html), search for **020** and click the lower-left square. The lower-right region has an average relative squared difference of 0.35. The top middle scores 1.63. The two lower corners therefore look much more alike than either looks like the region above them. These are averages over soft matches. Several unrelated classes share this arrangement. To see whether a pattern influenced a particular decision, run `python classify_motifs.py --explain photo.jpg` and look up the reported IDs.

## Reproducibility

The new branch reuses the earlier visual vocabulary and regional PCA, both fitted from scratch on ImageNet training images. It learns a second vocabulary of neighborhoods and solves a regularized linear classification problem. No stage uses neural networks, pretrained embeddings or teacher outputs. Training uses the original ImageNet-1K photographs from the pinned benjamin-paine/imagenet-1k mirror and resizes them at multiple scales. See [the method](ARRANGEMENTS.md) for details.

The fitting log records the same model choice twice. The first reporting pass tried to combine scores for the full development and confirmation pool with permuted scores computed only on confirmation. The corrected pass slices the other scores to the same confirmation rows. It reused the fitted models and the selected weights. The audit checks the ordering of the labels against the earlier experiment.

Run `python verify_motifs.py` with NumPy to recompute the counts and paired changes from the saved top-five class IDs. In motif_audit.json the first entry of each comparison measures top-1 and the second measures top-5. The intervals use a paired normal approximation across images. Both the training holdout and the official validation set have been used in prior experiments. Treat all intervals as descriptive. They do not account for repeated model selection, class clustering or any near-duplicate images.
