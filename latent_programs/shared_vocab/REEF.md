# What an independent detector learns for each label

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

[Independent experiments](../run/shared_vocab/branch_experiment.json) · [Full audit](../run/shared_vocab/reef.json) · [Earlier table experiment](COVE.md) · [Label inventory and tests](LABEL_RULES.md)

## Move a window by hand

Run this from `latent_programs`. This hand-authored control bypasses recognition. The pane follows the frame and the shelf stays still. Removing the pane's parent makes it stay still as well.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "window", "form": "frame",
         "outline": [40,32,128,32,128,180,40,180]},
        {"role": "window_pane", "form": "panel", "parent": 0,
         "outline": [48,40,120,40,120,172,48,172]},
        {"role": "shelf", "form": "wood",
         "outline": [20,204,184,204,184,212,20,212]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "window", move=[24, 8]))
```

## Inspect what an image produces

Pass a photograph to the experimental detector or to the integrated encoder. Use new output directories.

```sh
python3 -B -m shared_vocab.branch_probe photo.jpg votes --limit 4
python3 -B -m shared_vocab.branch_probe photo.jpg adjusted --limit 1 --balance 0.25
python3 -B -m shared_vocab.branch_probe photo.jpg parts --role person --role person_head --role wheel
python3 -B -m shared_vocab encode photo.jpg automatic --evidence
```

The probe saves a normal editable `latent.json` and a separate `decisions.json`. The latter describes every measured feature, comparison and leaf on each selected path. Boxes, cuts and votes remain outside the latent. Pass `--boxes` to skip contour tracing. Each label may occupy up to four distinct sites. The minimum vote defaults to 0.02, with overlapping proposals of the same label suppressed at box IoU 0.36. The total output limit is separate.

[Inventory](../run/shared_vocab/branch_inventory.json) covers 80 benchmark names plus 135 other roles including the new cargo rack. Independent trees could be fitted for **39 object classes and 44 other roles**. Of the remaining 132, 44 had candidate positives in only one or two training photographs and 88 had none. Unsupported names produce an explicit abstention. A label can still have an existing handwritten detector or be inferred as a part of another object. These counts describe independent learned programs only.

## From shared measurements to decisions

1. Generate region proposals from grayscale structure. Measure 44 existing primitives and 32 new ones, including contrast around the boundary, continuation into neighboring regions, direction of edges, asymmetry and how energy is distributed over three bands. Every independent detector sees the same measurements.
2. Use the previous automatic encoder on 3,200 training photos. Combine each automatic parent's extent with its descendants. For each extent take up to two best proposals at box IoU of at least 0.50. A proposal can support several roles. Require positives in three distinct photographs. This transfers errors and blind spots from the earlier encoder. COCO instance data, review masks and filenames do not supply targets or features.
3. For each role, train ten randomized trees on positives and a sample of 18,000 proposals with positive rows removed. From a second draw of 80,000 proposals take the 1,200 highest scoring nonpositives. Fit 24 trees on the expanded sample, depth at most ten, two rows per leaf, 32% of features considered at each split. These nonpositives include objects missed by the teacher. The scores are ranking signals, not calibrated probabilities.
4. [The fitter](learn_branches.py) uses scikit-learn during training. [Inference](branch_detector.py) reads [49 initial programs](../run/shared_vocab/branch_rules.json) and [34 more part and background programs](../run/shared_vocab/branch_parts.json) and traverses them with NumPy. Refitting four labels reproduced all split features, branches and leaf values. Some thresholds differed by at most 0.0000028. The archived parameters define this evaluation.

For example, one tree in photo 87348 votes for an airplane after observing outer edge energy 2.96 ≤ 10.18, closure 2.06 > 1.09 and top edge response 5.07 ≤ 6.22. These are rounded for display. The mean across 24 trees was 0.319. The integrated encoder then checked the measured silhouette. A single matching path cannot establish an airplane.

## Independent experiment

The 1,732 comparison photographs are outside the training rows. The split follows the earlier Harbor experiment to keep comparisons paired. Prior development has seen the images, and we examined the results when trying settings. These exploratory numbers cannot establish generalization to untouched photographs. The object experiment uses the 39 supported classes. A joint match requires the same correctly classified instance at box and visible mask IoU of at least 0.50, assigned one to one.

| Selection | 44 measurements | 76 measurements |
| --- | ---: | ---: |
| One guess per photo | 91 | 104 |
| One per photo after integer replay | 87 | 104 |
| Best 100 proposals in the batch | 18 | 25 |
| Best 500 | 42 | 55 |
| Four per photo, 6,928 guesses | 149 | 151 |

These counts measure independent matches. Of the 104, 49 were missed by the previous automatic encoder. Merging can occlude existing detections. The 44 other roles produced 168,334 guesses at the low threshold. They recovered 1,031 of 2,697 earlier automatic boxes in a one-to-one comparison. This only measures agreement with the earlier system. No independent part accuracy follows from it.

The raw winners were overwhelmingly people. We tried dividing each vote by the number of positive training windows for that role raised to a power. The exponent affects ranking across labels only.

| Exponent | Person guesses | Joint matches out of 1,732 | Classes with a match |
| --- | ---: | ---: | ---: |
| 0 | 1,622 | 104 | 7 |
| 0.125 | 1,451 | 117 | 11 |
| 0.25 | 925 | 126 | 16 |
| 0.5 | 0 | 45 | 16 |
| 1 | 0 | 23 | 12 |

At 0.25, nonperson matches rose from 20 to 55 while person matches fell from 84 to 71. The result still has only 7.27% precision. The raw top four and adjusted top one choices agreed with the separate batch scorer on all 1,732 photos. The adjusted integer replay also yielded 126 matches. At 0.25 the kite in 44478 wins over a person, but the cargo bicycle in 97712 becomes a zebra and a tray of donuts in 99997 becomes pizza.

A second control learned relative head positions and sizes from 870 training photos. Ranking person proposals using a separately detected head reduced joint matches from 84 to 72. A softer combination got 81 and reflecting the learned vertical relation got 55. The independent detectors do not yet reliably support this binding.

## What entered the automatic encoder

Only the **airplane** program of these 83 supplies new candidates to the default path. We tested changes on top of the previous automatic scenes across 4,932 photos. The silhouette-only control tests every eligible rectangle. The learned search ranks and suppresses duplicates before the silhouette checks. The table measures each complete search policy, including changes to the visibility of other objects.

| Airplane search | Extra predictions | Joint matches gained | Earlier matches lost |
| --- | ---: | ---: | ---: |
| Geometric check alone | 5,214 | 6 | 61 |
| Votes of at least 0.20 alone | 51 | 8 | 5 |
| Votes plus geometric check | 8 | 7 | 0 |

[Shape confirmation](span_profile.py) requires horizontal support and a wide, concave outline. A sustained downward tether rejects the kite in 44478. A clipped strip cannot establish a tether, which preserves an airplane in 82611. Among 65 photos selected for a high raw vote, the silhouette test fired in 24 before merging. Reflection preserved all 24, dimming preserved 20 and blur 19. Shuffling rows still triggered two photos. The clipped airplane in 67726 fails the joint check.

Three additional handwritten searches entered the same editable latent.

- [Windows](sash_shape.py) use a sill, an upright and sometimes a shared post. The search changed 21 scenes. Some candidates cover only part of the opening or could be bright walls. A small irregular crown may occlude part of a pair of panes. In the live encoding of 93875 the window now contributes 26,611 more visible pixels without changing any of the 3,809 foliage pixels. Moving the window preserves the crown. This measures ownership, not semantic accuracy.
- [Rings](pastry_shape.py) join repeated annular measurements and check local color contrast to reduce false positives on eyes. They run only when there are no existing donut claims. Four of six guesses in 99997 passed, out of 13 annotated donuts. Blur lost this tray and triggered false rings elsewhere. Transfer remains uncertain.
- [Bicycles](cycling_shape.py) use partial wheels, frame support and parallel rack rails. The extra object in 97712 looks plausible but gets no reference credit. Removing the rack requirement added a bicycle symbol and a blanket. The restriction followed inspection of these errors, including images in the historically reserved partition. This is a single positive example so far.

## Development audit

The full study reuses the previous structural scenes and applies the new checks to all 4,932 photographs. Fresh RGB replay of all 31 changed photos, the original and priority sets and 44138 reproduced the three recorded structural modes for all 98 distinct photos tested. On 12 separate live encodings, eight latents were identical and nine had the same selected geometry. All 12 had the same joint assignments. The live path can add a canopy even on a pastry stand. It has not been audited end to end on the entire collection.

| Automatic structural measurement | Previous | Current |
| --- | ---: | ---: |
| Predictions in the 80 classes | 3,353 | 3,368 |
| Box matches | 2,244 | 2,255 |
| Visible mask matches | 2,076 | 2,087 |
| Joint matches | 1,942 | 1,953 |
| Joint matches after integer replay | 1,927 | 1,938 |
| Photos with no visible names | 1,601 | 1,591 |

The automatic results have 57.99% precision and 5.90% recall on 33,078 individual objects. No previous joint matches were lost in either representation. Comparing the two current representations, rounding gained 13 matches and lost 28. There are 11,849 named pieces, including 4,975 attached pieces and 182 distinct roles. Only 47 of 80 benchmark classes were matched.

The original 35 photos stayed at 46 of 240. We refreshed the low-coverage set by taking 35 previously blank development photos with many objects. Four now have labels. Only four of the 698 individual targets matched, all in one photo. Even perfect selection among existing rectangles could match just 60 original and 117 priority targets jointly before accounting for foreground conflicts. This diagnostic uses reference masks solely to measure candidate quality. It does not bound a system that proposes new geometry or traces different contours.

The 441 supplemental regions have 92 outline matches, 86 visible matches and 85 visible matches after integer replay. Another 24-photo review went from 14 to 15 matched outlines. Of 331 reviewed crowds, 209 are clear, 108 uncertain and 14 mismatched. Only five have at least half their area covered by relevant claims. All manual judgements, crowd reviews and corrected scenes are kept separate from automatic detection credit. Many subjects, parts and backgrounds remain missing or spurious.
