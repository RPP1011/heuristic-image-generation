# Diagnosing perception one decision at a time

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

[Results and controls](../run/shared_vocab/lagoon.json) · [Previous audit](REEF.md) · [Original label experiment](LABEL_RULES.md)

## What can be edited?

Change into `latent_programs`. The manually written example below bypasses the encoder. Moving a dish moves its rim, but leaves a nearby cup fixed. Remove the rim's parent to detach it, and it stays in place during the same operation.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "dish", "form": "clay",
         "outline": [28,92,64,68,108,68,144,92,120,136,52,136]},
        {"role": "dish_rim", "form": "paper", "parent": 0,
         "outline": [28,92,64,68,108,68,144,92,120,88,68,80,48,92]},
        {"role": "cup", "form": "paper",
         "outline": [184,68,232,68,224,124,192,124]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "dish", move=[24, 8]))
```

Six edits to automatic scenes check the decoded transformations directly. A jet engine moves with its intake. A plane moves with seven windows. A window can move alone. A plane can move independently of its five neighbors. A dish moves with its rim, and its rim can move independently of fruit. The editable state contains only the existing roles, outlines, material forms and optional parent links. Images, votes and explanations stay outside it.

## Diagnose the search separately from the classifier

```sh
python3 -B -m shared_vocab encode photo.jpg automatic --evidence
python3 -B -m shared_vocab.branch_probe photo.jpg control --search contour --balance 0.25 --limit 1
python3 -B -m shared_vocab.branch_probe photo.jpg gaps --search bridge --balance 0.25 --limit 1
```

The second and third commands are diagnostic tools. Both export decisions, including the actual path through every tree for each returned proposal, separately from the editable scene. They can return multiple regions for the same role. The third runs a [new search](bridge_regions.py) that looks for edges on opposite sides of an object even if interrupted. It tests multiple scales and aspect ratios, clips the contributions of strong gradients, measures support along four sides relative to nearby texture, and chooses local maxima at each scale. Its output budget equals the earlier contour budget on each photo. The internal compute costs differ. No external model, stored label, filename, or reference mask guides inference.

We assigned candidates one to one against the labeled boxes and masks **after inference** to measure the best possible selection of these rectangles. A usable rectangle must have at least 0.50 IoU against both the box and the visible mask of the same object. This is a diagnostic on rectangles before refined outlines, depth conflicts or rounding. The default encoder uses other proposals and explicit parts too.

| Search | Original 35 of 240 objects | Low coverage 35 of 698 | Total of 938 |
| --- | ---: | ---: | ---: |
| Contours | 60 | 117 | 177 |
| Fixed grid with no image evidence | 38 | 68 | 106 |
| New search | 69 | 128 | 197 |
| New rectangles rotated to the opposite position | 35 | 54 | 89 |
| Contours plus fixed grid | 77 | 148 | 225 |
| Contours plus new search | 92 | 189 | 281 |

Each single source returned 23,549 rectangles across these 70 photographs. The two combined arms each had twice that budget. Only 221 of the 281 possible matches had a matching learned detector in the corresponding search. Of these, 73 passed the 0.02 vote threshold and 27 survived suppression and the four-per-role limit in each search. Ranking votes divided by the fourth root of each role's training count left seven possible matches among the best 20 guesses per photo and one among the top guesses. The diagnostic retains all plausible classes until each filtering stage. A new one-to-one assignment at each stage avoids counting duplicate proposals.

## Try learning again on the new candidates

We used the same 3,200 training photographs, earlier automatic Cove extents and 76 shared measurements as in [the earlier experiment](REEF.md). We rebuilt training pairs from the new search's 900,119 proposed boxes, using the two best above 0.50 box IoU for each automatic extent, then the same random negatives and hard-negative mining. At least three source photos are required for a label. The [37 fitted programs](../run/shared_vocab/bridge_rules.json) include sheep and oven. Bottle, spoon, sports ball and suitcase lack support here. A possible label in either bank does not establish that the role is recognized reliably. No reviewed or benchmark labels supplied training targets. This teacher can pass its own errors to every branch.

One guess was allowed on each of 1,732 comparison photos with 485,411 rectangles per source. As in the previous study, some comparison material was seen during earlier development. Results are exploratory.

| Region source and classifier | Raw matches | Frequency-adjusted matches |
| --- | ---: | ---: |
| Contours with earlier rules | 104 | 126 |
| New regions with earlier rules | 71 | 64 |
| Both with earlier rules | 94 | 103 |
| New regions with refitted rules | 88 | 78 |
| Both with their own rules | 116 | 114 |

Requiring the separate top choices to agree on class and overlap at least 0.50 retained only 27 correct adjusted guesses out of 250. The independent runtime replay of the new adjusted winner agreed with the batch scorer on all 1,732 choices and gave 83 joint matches after rounding. The earlier contour probe remains the stronger adjusted choice. More candidates cannot compensate for weak evidence about their labels.

## Default changes

These are programmed visual tests. They run independently of the experimental ranking.

- [Cabin windows](porthole_shape.py) can identify a clipped fuselage from the spacing of several apertures, converging edges, a wing and a supported engine. Another test requires a long cabin and swept fin. The previous whole-body search discarded the clipped boundary in 77123 before wing evaluation. The new search added three planes and 18 cabin windows. Two planes passed both checks. In 53111 the mask passed and the box failed. The wing in 77123 is incomplete. The engine intake has the jet engine as its direct parent, whereas the supplemental annotation expects the airplane. We kept the physically useful edit relationship and counted the disagreement.
- [Formation search](sortie_shape.py) separates dark contours from attached smoke using local contrast against a quiet field. It tests elongation, concavity and alignment with another distinct region. A center-distance check treated the two wings of a bird in 97201 as two aircraft. The new check requires separation along at least one axis. Requiring peers added 18 proposals, 15 joint gains and zero losses. Dropping that test added 35 proposals, 16 gains and three losses. Reflection and dimming preserved the seven firing photos and their proposal counts before duplicate removal. Blur lost a formation and mistook part of 91638 for aircraft. Row shuffling triggered no proposals. The rule cannot identify the birds in 97201.
- [Dish rims](place_setting_shape.py) measure visible arcs, including clipped rims. We suppress candidates already occupied by a bowl, plate or cup. Twelve new dish and rim pairs looked plausible on review, with imperfect boundaries. Generic dishes have no matching COCO category. No automatic object credit comes from these reviews. Allowing all raw dishes to cover the foreground would have lost eight earlier matches. Placing them behind food preserved those detections. A mirrored umbrella was a false dish in a stress test.
- [Slatted blinds](blind_shape.py) stay experimental. The change in 3823 obscured a previously matched window. Five plausible additions on 1,770 adaptation photos and zero on a separate 1,500 development photos do not establish transfer.

## Full structural audit

We kept the previous partitions, including the original 35 and 35 low-coverage cases. We reused the earlier measured scenes and searched all 4,932 photos for new claims. The structural RGB path was rerun in three modes on all 87 distinct changed, focus and 44138 photos. Of 12 separate live tests, ten had identical latents, 11 identical selected geometry and all 12 identical joint assignments. A spurious canopy in 87383 illustrates why this limited check does not certify every live encoding.

| Measurement | Earlier | Current |
| --- | ---: | ---: |
| Predictions in the 80 reference classes | 3,368 | 3,389 |
| Box matches | 2,255 | 2,275 |
| Visible mask matches | 2,087 | 2,105 |
| Same instance passes both | 1,953 | 1,970 |
| Both after integer replay | 1,938 | 1,956 |
| Visible matches on 441 supplemental regions | 86 | 89 |
| Photos without a visible name | 1,591 | 1,577 |

All 17 added joint matches are airplanes. No prior joint match was lost. Six additions came from one reserved photograph, 90106. Original results rose to 47 of 240. The 35 low-coverage photos still have four of 698 matched instances, despite three additional photos gaining dish labels. Across all 33,078 non-crowd instances the measured precision is 58.13% and recall is 5.96%. Rounding alone gains 15 and loses 29. There are 11,915 named pieces, 5,008 attached pieces and 187 observed roles.

The 441 supplemental regions yield 96 outline and 89 visible matches, or 94 and 88 respectively after rounding. Another 24-photo review has 15 matched outlines. Of the 331 reviewed crowds, 209 are clear, 108 uncertain and 14 mismatched. Five have at least half their area covered by same-class proposals. Group coverage, human reviews and corrected geometry supply no individual detection credit. Substantial omissions and spurious labels remain.
