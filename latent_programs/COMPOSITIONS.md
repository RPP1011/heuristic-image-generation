# Which visual rules survive a hidden cell?

**Four-cell groups improved hidden-pattern accuracy from 8.94% to 10.76%.** Most of the improvement came from immediately adjacent cells. Wider context added 0.34 percentage points over the smallest learned model. The decoder, 256 patterns and sampler from [PR #1](https://github.com/RPP1011/Heuristic-Learning/pull/1) remain frozen. This experiment tests prediction and editing. It makes no claim about better text-to-image generation.

![Observed hit and miss on the left, four shapes rendered against two sets of colors on the right](interventions.png)

The two left examples are groups from COCO source 136 at different locations. The orange slot is the prediction target. Both groups have the same three visible **families**. The predicted family contains #125 and excludes #206. On the right, bright and near-black backgrounds produce different degrees of clipping when we insert the same shapes.

## Read a rule

Cluster the 256 signed patterns into 16 families by Euclidean distance, starting with farthest-first exemplars and running 20 Lloyd iterations. The two most relevant representatives here are #248, which darkens to the right, and #125, which brightens to the right. Use the letters F1 and F0 for their families.

| Upper left | Upper right |
|---|---|
| F1 | **Predict F0** |
| F1 | F0 |

At a spacing of one cell, this training-ranked rule matched **2,423 of 3,744** applicable groups in 960 reserved images (64.7%). Its training rate was 64.1% versus 16.8% for F0 in that slot unconditionally. At two-cell spacing the same rule matched 1,249 of 2,419 (51.6%). A family match allows several IDs. These percentages should not be compared directly with exact-ID accuracy below.

[The rulebook](run/rulebook.json) lists 12 rules per spacing. Each fixes three active families and predicts the most frequent fourth. Candidates require at least 1,000 occurrences of the context, 100 different training images supporting the predicted tuple, at least two different families and a positive advantage over the marginal. Rank by that advantage times log(1 + context frequency). Only training data select rules. The first held-out hit and miss, when available, include their four codes in row-major order.

## Compare identical queries

The [frozen baseline](run/visual.json) and its new replay agree to floating-point precision. The score is the probability of one hidden ID out of 256 given all cell colors, contrast levels and other IDs. Each query is evaluated independently. A higher top-1 rate and fewer bits (mean negative log₂ probability assigned to the actual ID) are better.

| Predictor | Top-1 | Bits per ID |
|---|---:|---:|
| Frozen local table | 5.95% | 7.118 |
| Hand-written neighbor vote | 7.73% | 7.152 |
| Original single-scale attention | 8.94% | 6.910 |
| Original + contrast-aware attention | 9.32% | 6.899 |
| Original + all wider attention keys, no groups | 9.90% | 6.877 |
| Original + group tables only | 9.07% | 6.738 |
| Original + contrast + adjacent group | 10.42% | 6.673 |
| **Full multiscale mixture** | **10.76%** | **6.642** |

The hand-written rule raises exact hits over the local table but assigns worse probabilities on average. The full model fixes 406 original errors and loses 197 original successes. Its paired top-1 gain over the original is 1.81 percentage points (95% bootstrap interval 1.41 to 2.24). Against the adjacent model the interval is 0.03 to 0.65 points. Bootstrap resampling used 2,000 draws of whole images with all 12 queries retained. The same benchmark has been used before, so a new dataset is needed to establish broader generalization.

[Scores and ablations](run/groups.json) · [Paired trial records](run/group_trials.npz) · [Learned tables and weights](run/groups.npz)

### How the predictors work

- **Frozen inputs.** Encode all 117,266 COCO training photos with the original dictionary. Repeat the original hash split, shard ordering, batch size and seed-52 draws. There are 104,642 images for new tables, 960 for tuning and 960 held-out images with 11,520 scored queries. The remaining reserved sources do not enter the comparison. The existing dictionary and local prior were fitted on PR #1's training side, including tuning sources. The new tables exclude those tuning sources.
- **Hand rule.** Mix 75% local probabilities with 25% votes from the other active cells in the aligned 2 × 2 square. If all are inactive use the local table. The composition rule is hand-written and it shares the frozen learned prior with the other methods.
- **Groups.** A cell belongs to one four-corner group at each spacing of 1, 2 or 4 cells (4, 8 or 16 pixels). Flip the corresponding row or column bit to find the other corners. The geometry is imposed. Which pattern families occur together is learned. Count all-active ordered tuples without labels. At prediction, index the other three families only. Divide the conditional family frequencies, smoothed with 32 marginal observations, by the marginal at that slot. Multiply the local probabilities by these ratios and renormalize. Inactive neighbors trigger a local fallback.
- **Attention.** Keep the original predictor and add three voting heads. The first new key appends gain index divided by 2.5. The next two add opposing luminance differences divided by 75 at successively larger distances. All use the original 0.64 temperature and exclude self and zero-gain sources. The inspector exposes each map and the probability assigned to the winning ID by each component.
- **Weights.** Fit nonnegative mixture weights summing to one by 250 expectation-maximization iterations on the tuning queries. Each ablation refits its own weights. The adjacent group received 58.6% of the full mixture. The widest group received 1.7%. The CLI uses the full mixture for repair because both primary metrics improved. Select `--method original` or `--method hand` for comparisons. The initial Python `Model.repair` API retains the original method.

## Extract a short formula from a pattern

[Candidate formulas](run/rules.json) use 846 hand-specified ramp, edge, ridge and wave forms. Project centered pixel coordinates onto each candidate direction. Normalize the proposed values, then fit an offset and gain. Repeat the entire search 16 times, hiding a different pixel each time. The withheld score pools the 16 errors relative to the energy of the centered pattern. It measures recoverability within an already learned tile.

- 138 of 256 patterns clear R² ≥ 0.8 when fitted on all pixels. **99** clear the same threshold on omitted pixels. Median withheld R² is 0.636.
- Pattern #125 is close to a horizontal ramp (withheld R² 0.997). Pattern #241 is a failure (−4.636). In all, 74 negative scores mean the zero-centered mean would have predicted better.
- The candidate family is a modeling choice. Several formulas may explain a small grid. There is no evidence for a unique causal origin or a single semantic role.

## Transfer and intervention

Of the adjacent tuples containing at least three distinct families, the most widely supported occurred in **29,077 fitting sources**. Its family sequence is [5, 9, 2, 2]. The chosen representatives are [101, 216, 27, 27]. In the held-out grids the family tuple appeared naturally 374, 240 and 174 times at the three spacings. The exact representative IDs need not co-occur. Most possible tuples are covered by this large training sample, so recurrence alone is weak evidence.

Stamp the same four representatives with contrast index 8 at row 16, column 16 on each of 960 images at each spacing. Keep the destination colors. Across **2,880 interventions** the renderer changed **zero pixels outside** the four cells. Inside, mean absolute RGB changes were 22.72, 22.77 and 22.19 levels. After clipping, mean cosine between centered output brightness and the requested patterns was above 0.998 at each scale. A near-black host fell to 0.930. This measures preservation of a low-level effect. Locality follows from the decoder, and the experiment does not show that the edit is appropriate for any particular object.

## Reproduce

With the original checkpoint, install the pinned [training dependencies](requirements.txt) on Runpod. Use a fresh copy, since new runs replace the group files. The COCO-only path uses about 18 GiB of downloads. The frozen prior can also be reconstructed from the original training counts with `np.savez_compressed("cache/prior.npz", counts=np.load("run/grammar.npz")["fine"][:,1:].sum(1).astype(np.int32))` if transferring only the prior and dictionary to the worker.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python composition_data.py
python train_groups.py
python rules.py
python rulebook.py
python examples.py
python build.py
python -m unittest -v
```

For an optional browser parity test, install Playwright and Chromium, then run `python check_viewer.py`. In the offline inspector try **Copy group**, select a different sample and press **Paste group**. Change the spacing to see how membership changes. **Stamp test group** replays the intervention. The count of changed pixels uses rounded display values. Attention and membership are computed from the current program and the histogram panel uses only the three visible families.

The additional Runpod job ran on one RTX 4090 with a 53 GB temporary disk, approximately 4 min 53 s at $0.89/hour plus disk (about $0.07). Combined with the A40 pilot this is an estimated $0.23 against $25. Both pods were stopped. These are elapsed-time estimates. Billing records had not posted when checked.
