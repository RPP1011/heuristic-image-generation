# Can primitive measurements give every label its own detector?

[Independent rule bank](../run/shared_vocab/label_bank.json) · [Experiment record](../run/shared_vocab/label_experiment.json) · [Default encoder and role counts](HARBOR.md)

This opt-in pilot asks whether a label has direct visual support before a parent is named. **The coupled default encoder still performs much better.** No matches below are added to its score.

## Run a probe

In `latent_programs`, supply an unpadded RGB photograph and separate new output folders. All paths use the usual quantizer and editable scene. Inspect latent.json for geometry and decisions.json for scores. The scores rank proposals within a method. They are uncalibrated across methods.

```sh
python3 -B -m shared_vocab.label_probe input.jpg head --role person_head --minimum 0
python3 -B -m shared_vocab.label_probe input.jpg alone --objects --minimum 0
python3 -B -m shared_vocab.label_probe input.jpg pairs --objects --method paired --minimum 0
python3 -B -m shared_vocab.label_probe input.jpg fields --method votes --limit 2
python3 -B -m shared_vocab.label_probe input.jpg contour --method contour --role sky
```

The independent path computes the primitive measurements once. Specifying a label filters the requested programs. Its result can be exported without a parent. Each label keeps one proposal at most, and the default output limit is one. The paired path lets other part programs supply evidence before the final output filter. A part supporting an object is not automatically added to its latent. The contour path uses a distinct program for sky and the vote path only emits labels with a calibration threshold. An empty scene indicates abstention.

## What was supplied and learned

1. The 178 observed roles each have a record. Prior automatic RGB outputs on 3,200 development photographs supplied noisy examples. This distills existing knowledge and also inherits existing errors. No reference annotations, filenames, category IDs, corrected scenes or reviewed detections enter the fit. Evaluation uses a predefined object vocabulary. The weak labels are never read during inference. There are 154 roles with examples. Requiring three distinct positive photos left 113 active, including 42 object classes. The other 65 abstain.
2. [Region primitives](region_primitives.py) propose boxes from closed contours, small gaps, vertical extensions and horizontal boundaries. They measure 44 quantities, including opposed edges, interior and exterior detail, mirrored differences and alternating ridges. The programs operate on grayscale thumbnails with a 160-pixel long side. The training set yielded 900,119 proposals. At least one reached 0.50 box IoU with 4,154 of 7,669 earlier emitted pieces. No part location is supplied at prediction time.
3. [Clause discovery](label_rules.py) treats each label separately. It uses automatic extents and up to two overlapping proposals as positives, plus sampled proposals treated as negatives. A missing positive can therefore become a false negative during training. For each role, 5,000 negative candidates are drawn from the sample. Greedy information gain picks thresholds on observed positive quantiles. Each clause has up to five tests supported on at least three photographs. Up to three clauses cover different examples. The score is the highest smoothed fraction of training positives in a matching clause. Equal weights retain proposal order. This score overestimates precision after searching many regions.
4. [Pair learning](label_pairs.py) estimates relative center and log-size offsets for 29 parent and child label pairs across 20 parent labels. It takes medians within each training photograph and then across at least six photographs. A separate part can boost an already supported region using its score times an exponential penalty for deviation from the learned relation. The strongest boost multiplies the whole score by one plus the boost. The identical candidate cannot endorse itself. A control reverses the vertical offset.
5. [Weighted votes](vote_rules.py) use 2,400 training photos and reserve another 800 for choosing cutoffs. Each step picks an ordered scalar comparison and upweights errors. Only ground and sky met the criterion of at least three correct localizations and 50% agreement with the previous automatic detector on the calibration split. Agreement with the teacher does not establish correctness.

## What transferred

The evaluation covers 1,732 photos outside the fit, comprising 35 original, 35 low-coverage and 1,662 reserved. Earlier development saw these photos. The earlier encoder used to generate the training examples was developed on this collection. These are exploratory comparisons with repeated evaluation. Each of the following rows permits one object guess per photo, with the same 0.50 box and visible mask criteria as the default audit.

| One guess per photo | Joint hits | Hits in saved JSON where checked |
|---|---:|---:|
| Size, aspect and position alone | 22 | |
| All measurements, independent clauses | 29 | 29 |
| Same clauses, reverse vertical part offsets | 29 | 28 |
| Same clauses, learned part offsets | 40 | 41 |
| Learned label choice with independent placement | 41 | |
| Independent label choice with learned placement | 29 | |
| Weighted votes using full measurements | 21 | |
| Weighted votes using only size, aspect and position | 7 | |

The paired path gained 22 previously unmatched photos and lost 11 of the independent hits. Its 40 matches include 20 targets missed by the default system. The 1,692 other guesses fail the joint test. At the default system’s budget of 1,148 predictions, the default system had 629 joint hits, independent clauses 23, paired clauses 29 and flipped offsets 20. This comparison sorts the one-per-photo experimental entries by descending score. The independent cutoff ties were resolved by split order. Only the default system can spend more than one guess in a single photograph. Adding the experimental guesses to the default scene would introduce many false positives. Holding the label fixed explains the effect. Relative geometry helped choose a category more than it helped locate an instance. Restricting predictions to people gave 26 independent and 23 paired hits out of 1,659 attempts. The person share of the overall correct top guesses rose from 2 to 18 as the paired ranking displaced pizza and zebra guesses. Stronger cross-label calibration is needed. With the 500 highest-ranked guesses only, learned offsets tied flipped offsets at 15 hits.

The default 0.5 clause cutoff across all active object roles generated 21,000 guesses. Drawing these in descending score order gave only 13 joint matches, since later boxes can obscure earlier ones. A 0.9 cutoff gave 35 out of 5,544. The separate CLI reverses the display order so that the strongest hypothesis is visible. The one-guess results are invariant to drawing order.

### Proposal, recognition and ranking failures

Of 12,037 target objects, 9,205 belong to active classes. The independent search could place some rectangle meeting both criteria in isolation for 2,301 targets, without enforcing one-to-one assignment. This oracle check uses answers only for diagnosis. It counts 1,721 distinct photo and class pairs with suitable geometry. A matching clause fires on some good region in 383 pairs. The correct class ranks such a region first within its candidates in only 118. For people these three counts are 452, 236 and 27. For chairs they are 78, 0 and 0. A ranking change alone cannot recover those chairs.

## Separate tests using fresh visual evidence

- **Sky.** A contour program uses a top-connected low-texture region and boundary measurements. A reviewer judged 384 randomly drawn regions, with 377 usable examples. The selected twelve signed tests reached 30 true and 3 false positives among 183 disjoint evaluable proposals, with 46 missed positives. Precision was 90.9% and conditional recall was 39.5%. On 189 evaluable unfiltered scenes only 22 of 36 broad skies got a proposal, and eight passed. On the larger 1,732-photo split 93 passes included 33 scenes previously missing sky. The indoor wall in 99451 passed both the contour and box votes. These are visual judgments, separate from mask scoring.
- **Footrests.** Transverse ridge measurements can be made before looking for a toilet. In 49183 two fields reached 0.812 and 0.922 mask IoU. Smooth ledges in 25014 were missed. Tests learned from persistence under perturbations proved sensitive to blur and tilt. The existing structural encoder already finds the 49183 ledges.
- **Microwave parts.** Separate estimators shared 31 primitive measurements. Fresh visual marks covered 40 fit and 41 disjoint development photos. Proposal geometry reached 12 of 14 microwave windows, 7 of 15 appliances and 5 of 13 controls. Short learned clauses matched none of the 3 window, 4 appliance or 6 control predictions on evaluation. A follow-up ensemble recovered only one window among its ten highest guesses. Similar profiles on screens, ovens and cabinet doors remain difficult.

The experiment bundle contains the splits, training and evaluation scripts, positive and negative visual reviews, rule JSON, diagnostic controls and sample latents. Fresh training needs the local RGB corpus and the corresponding automatic structural audit. The portable runtime only needs its bundled programs and a supplied RGB input. The generation controls in HARBOR.md use the same latent format.
