# Learning which measurements support an object

[Results](../run/shared_vocab/cove.json) · [Earlier structural audit](HARBOR.md) · [Independent detectors](LABEL_RULES.md)

## Move a cabinet door

Start in `latent_programs`. This scene bypasses recognition. The knob should move with the door, leaving the shelf unchanged. Remove the knob's parent field and repeat. The knob now stays in place.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "cabinet_door", "form": "wood",
         "outline": [40,32,128,32,128,180,40,180]},
        {"role": "door_knob", "form": "metal", "parent": 0,
         "outline": [108,100,120,100,120,112,108,112]},
        {"role": "shelf", "form": "wood",
         "outline": [20,204,184,204,184,212,20,212]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "cabinet door", move=[24, 8]))
```

## Trace the recognition error

A chair's root can be just the top rail, the seat or part of the upholstery. In the previous detector experiment, all three chair clauses required a region wider than tall. Of 78 test photos where a rectangular region could meet both the box and mask requirements for a chair, the aspect tests admitted 25, 40 and 15 respectively. Additional tests of edge coherence, vertical differences or closure ruled out every remaining region. The geometry also revealed many wrong training labels, including food and a computer keyboard.

To test the representation change alone, I replaced each automatic teaching extent with the union of that part and all its descendants. This affected 1,643 of 7,669 training observations across 3,200 development photographs. Candidate generation, the previous split, number of clauses, thresholds searched and scoring stayed fixed. The automatic targets supply weak supervision. Missing or wrong labels in the earlier encoder propagate through this experiment.

| Test on the earlier 1,732 evaluation photographs | Root only | Include attached parts |
|---|---:|---:|
| Training extents with a proposal at box IoU of 0.50 or higher | 4,154 | 4,410 |
| Test photo and class pairs with suitable geometry | 1,721 | 1,721 |
| Pairs where a suitable region fires any clause | 383 | 340 |
| Pairs where it ranks first within its class | 118 | 169 |
| Chairs with a suitable region ranked first | 0 | 3 |
| People with a suitable region ranked first | 27 | 53 |
| Joint matches with one object guess per photograph | 29 | 33 |

The first three diagnostics use individual candidate overlap in isolation and are outside the main score. The independent chair detector still offered 1,329 guesses for only three matches. Its output remains experimental.

### Fresh examples and hard negatives

I reviewed development RGB contact sheets, including indoor scenes prioritized by measured line structure and earlier automatic context. I marked 48 approximate chair extents in 32 photos and used 32 visual negatives including the earlier detector's false chairs. These are deliberately selected, sparse examples. The input consisted of 44 grayscale and geometry measurements from anonymous candidate regions. Jittering positive regions supplied additional geometric views. The short clauses gave six hits in 1,665 proposals. Weighted comparisons gave two hits in 1,732, shallow randomized trees using size and position gave three, and trees using the full measurements gave four. In the top 50 none of these methods found a correct chair. No reviewed extents enter any reported detection.

## Confirm existing proposals

The more useful task was to check a smaller set of plausible structures. I visually reviewed all default chair proposals in the 3,270 development photos, giving 15 plausible and 20 spurious examples in 32 photos. The [rule learner](context_rules.py) searches logical ORs of integer thresholds on observed scene and part counts. It minimizes four times the number of dropped positives plus retained negatives plus 0.4 per test. Equivalent sets of accepted examples share a search state. Ties favor broader support for the weakest test.

One search distinguishes spindle roles. The other pools slats and spindles and counts repetitions. To avoid discarding a good observation, either program can support the chair. The [compiled checks](../run/shared_vocab/chair_context.json) use a floor, a vertical interior surface, a work surface, another seat, a spindle or at least five attached uprights. An occupant alone cannot establish a chair. Evidence is computed before removing any candidates. Removing a chair removes its descendants and remaps all remaining parent indices.

With each photograph left out in turn the combined checks kept 11 of 15 plausible seats and rejected all 20 visually identified errors. This small, biased sample leaves real uncertainty about isolated, padded and outdoor chairs. A previous tie-breaking variant kept 12 of 15 on the same review. Its full-data rule dropped a real chair behind a cake in 54260. Seeing that failure prompted the repeated-support experiment, so the revised comparison is exploratory. Only development observations set the threshold. The resulting rule restored that one photo, reducing removals from 41 to 40 and preserving every earlier joint match. Clearing a chair-shaped patch on the food in 79667 restored enough of the table's visible area to pass.

## Other independent measurements

- **Motorcycles.** Two equally visible wheels were unreliable in parked or oblique views. A lower arc, a shaft from a hub, texture of the ground and a supported body led to seven proposals on six development photos. Five passed both object checks. All seven passed the visible mask check. Reflections and dimming preserved the scores. Blur gave six matches in nine proposals and confused an animal leg for a support. No reserved photo produced a motorcycle. The low contrast of 38808 remains an issue.
- **Cabinet doors.** Two aligned interruptions and three sustained upright edges reduced 56 candidate pairs to two on development images. The interruptions alone retained 23, upright evidence alone four. The rule also found a plausible cabinet under the sink in 19380 outside development. The six doors and six knobs lack independent reference masks. Mirror and dimming controls retained both development pairs. Blur lost one.
- **Sky.** The previous manually supervised sky vote is now used after checking for indoor evidence, prior sky and foreground coverage. A second search tests partial openings under a contrast perturbation. Of 75 development additions, 71 looked plausible, three spurious and one ambiguous. Reflection retained 75, mild blur 66, upside-down images two, and row shuffling zero. The simple high-margin control had 79 returns and the same three clear errors. Extra checks recover some interrupted openings but do not demonstrate higher precision. Visual review of the 36 other additions found clear mistakes on indoor surfaces in 99451 and 56433. Sky presence and contour quality remain distinct questions.

Only the chair context and sky votes are learned in the default changes. The front-wheel and facing-door geometry was programmed from RGB observations. Nothing in the default detector reads image names, annotations, stored scenes or evaluation masks. The encoder still produces sparse, approximate geometric scenes.

## What changed across 4,932 photographs

The automatic audit assigns each non-crowd reference at most once per metric. A joint hit requires the same prediction to match the same reference at both bounding box and visible mask IoU of at least 0.50. The full audit rescored the incremental structural results. Ground truth, reviewed examples and experimental guesses receive no detection credit.

| Automatic metric | Earlier | Current |
|---|---:|---:|
| COCO predictions | 3,386 | 3,353 |
| Joint hits out of 33,078 | 1,936 | 1,942 |
| Joint precision | 57.18% | 57.92% |
| Joint recall | 5.85% | 5.87% |
| Joint hits after integer JSON replay | 1,921 | 1,927 |
| Chair hits / guesses | 17 / 63 | 17 / 23 |
| Named pieces / distinct roles | 11,759 / 178 | 11,783 / 181 |
| COCO classes with any joint hit | 46 | 47 |
| Photographs with no visible name | 1,619 | 1,601 |

The six additional hits are five motorcycles and a dining table. No earlier joint matches were lost in either comparison. Integer projection gained 13 assignments and lost 28 relative to the current unrounded result. Chair precision rose from 26.98% to 73.91%, with recall still at 17 of 1,473. The new checks changed 159 photographs. Thirty gained a first label and twelve lost their last one. Background labels and parts can change that count without matching a COCO object.

The original 35 scored 46 of 240, or 45 in saved JSON. Six of the next 35 previously blank development photos gained a name and two of their 709 objects matched. The 1,662 reserved photos retained 581 matches on 20 fewer predictions. All new joint matches were in development. This is a repeated diagnostic study. Prior work has seen the reserved photos. The 181 roles observed here cover more than the earlier 178-role independent probe. Only 113 programs in that probe had enough evidence to run.

Of 31,136 missed instances, 6,488 belong to classes never proposed, 19,654 lack any prediction for their class in that photo, 3,930 exceed the number predicted locally, and 1,064 remain after accounting for those counts. Even perfect localization at the present class counts could reach only 3,006. There are 1,411 unmatched predictions. Independent discovery of plausible regions and their names remains the main limitation.

Of 441 supplemental review regions, 92 match an outline with the expected role and parent, 86 match the visible region and 85 survive visible integer replay. Among 331 crowds, 98 have any overlapping same-class area and five reach half. Group review records 209 clear, 108 uncertain and 14 mismatched. Neither audit improved in this pass. The additional cabinet and sky outlines lack exhaustive independent validation.

## Reproduction and controls

The evidence archive includes both chair programs, their training judgments, the independent proposal experiment, ablations, original and revised audit logs and the measurements for each prediction. The portable runtime includes the default detector, the independent probe and the learned parameters. The fit and full audit require the separate local image collection and intermediate caches. The chair programs can be recovered from development proposals with `cache/inlet/reproduce.py`. Inference on new photographs uses only the runtime and the supplied pixels.

A fresh RGB run checked the first version on 225 photographs, including every change, both sets of 35 and 44138, under three structural modes. The only subsequent detector change was the chair check. A fresh run on all 56 photos that originally offered a chair agreed in all three modes. The revised version changed only 54260 relative to that first pass. The full structural score does not describe every output of the live Observer. Eight of twelve example latents matched it exactly. Live output added curtain pieces in 94317 and canopy pieces in 96436 and 101749. Some sky vertices in 97782 differed by one vertical grid unit. All twelve retained the same joint target identities. JavaScript compiled all automatic and evaluation scenes. The six edit examples exercise a door, a knob, a motorcycle, a wheel, a chair and a sky region separately.

## Give each label its own measurements

[Current probe programs](../run/shared_vocab/label_tables.json) · [Detailed probe results](../run/shared_vocab/label_table_experiment.json)

Run these commands from `latent_programs` with an unpadded RGB photograph and empty output folders. Scores and the exact feature values, bins and contributions are in decisions.json. Only role, form and coordinates go to the editable latent. The first command is the one-object evaluation protocol. The default image encoder remains separate.

```sh
python3 -B -m shared_vocab.table_probe input.jpg result --objects
python3 -B -m shared_vocab.table_probe input.jpg box_control --objects --boxes
python3 -B -m shared_vocab.table_probe input.jpg wheel_only --role wheel --raw
python3 -B -m shared_vocab.table_probe input.jpg parts --role person_head --role person --limit 2
```

There are 214 records covering 181 observed roles plus the other 33 COCO names. All roles can be queried individually. A missing program returns no region. This stricter experiment requires support at inference-like proposals. The older 113 active clause detectors used exact teaching extents in addition to proposals.

| Stage | All labels | Object classes |
|---|---:|---:|
| Names in inventory | 214 | 80 |
| Automatic teaching examples | 157 | 47 |
| Matching proposals on at least three training photos | 83 | 39 |
| Learned pairs of primitive measurements | 83 | 39 |
| Enough agreement to compete across labels | 33 | 16 |

1. The earlier 3,200-photo detector split supplies 900,119 anonymous region proposals. The current automatic RGB encoder supplied 7,708 teaching extents including attached parts. For 4,486 extents a proposal reached box IoU 0.50. The two best qualifying proposals per extent can supply support. This is weak supervision from an imperfect, coupled detector. A slot in the vocabulary does not imply a working detector.
2. Each of 44 measurements gets eight bins shared across labels. For each label [table selection](label_tables.py) tests all 946 pairs. It measures how often each bin combination occurs among positives relative to ordinary proposals, with 12 prior observations distributed like the background. Each photo's positives are withheld together when estimating that photo's gain. The common unsupervised background includes all training regions. A greedy search takes up to six pairs with positive mean log gain and no reused feature. Per candidate, the six log ratios add. For example, the person program first considers height with horizontal intensity change. The chair program combines the bottom position and evidence for horizontal rails. These scores are uncalibrated.
3. Four 800-photo folds withhold positive observations during table selection and fitting. The [agreement rule](label_reliability.py) measures how often the highest-scoring region for a role coincides with a supported teaching proposal. A score threshold needs at least three such cases. Its rank is the number agreeing divided by the number offered plus ten. The program keeps the best rank at or below the observed score. This measures agreement with the automatic teacher, not the probability that an object is present. The portable table keeps the first improvement in each 0.001 interval, reducing 47,270 thresholds to 1,288. Three top choices changed from person to kite, without changing the hit count. Raw mode skips this filter.
4. The [shape rule](proposal_outline.py) follows a closed edge with the same bounds, simplifying to at most twelve vertices. The choice of box or contour is learned from overlap with automatic teaching polygons. Each photo has one average difference per role. Using a contour requires at least three photos and positive mean and median differences. Fifteen roles opted in. The contour improved agreement in all 15 airplane photos, but only 3 of 20 TV photos and 71 of 163 person photos. Synthetic proposals and unsuitable contours retain boxes.

### One proposal per evaluation photograph

The probe uses the previous 1,732-photo evaluation split, including the earlier low-coverage 35. None of these photos contributed positive examples to table fitting. This is a development comparison. The automatic teacher and the choice of experiments have seen evaluation photos. In particular, the contour experiment followed inspection of three correctly localized airplane boxes that failed the visible mask test.

| Independent ranking and outline | Joint hits |
|---|---:|
| Position and size pairs only | 17 |
| Twelve single measurements | 18 |
| Six measurement pairs | 31 |
| Six pairs with a training frequency prior | 28 |
| Rank by cross-photo agreement and retain boxes | 74 |
| Trace every available contour with the uncompressed ranking | 83 |
| Learn when to trace, using the portable ranking | 87 |
| Reopen the resulting integer scenes | 86 |

The last shape decision changed 79 regions and gained 14 matches while losing one relative to the portable box control. The 87 hits include 63 people, 10 aircraft, eight TVs and six kites. Forty target identities were missed by the default encoder, including the aircraft in 36533. The detector proposed a person 1,548 times. It made 1,645 unmatched predictions, including a clock labeled as an airplane. These results are excluded from the default audit.

The three strongest aircraft boxes all localized the correct plane. Tracing fixed two of their masks. The third lacked a suitable contour. All three already had correct detections in the default system. The four new airplane hits came from other photos. Forcing contours on all roles also lost six person and two television matches. The role-specific choice avoids those losses. Per-label behavior varies sharply. When asked for a chair alone, the raw paired program produced 1,730 guesses and no joint matches. The filtered probe abstains on chairs.

As a stability control, repeat recognition under reflection, 95% brightness and mild blur. Require the same top label and at least 0.50 box overlap with the original after undoing reflection. All three agreed on 508 photos with 38 joint hits. Requiring a teacher agreement rank of at least 0.10 reduced that to 10 of 53. At 0.15 it was four of seven, all airplane guesses, including two stable false labels. Stability alone cannot establish correctness. This is a diagnostic, excluded from the portable probe.

The evidence bundle includes `cache/duets` training scripts. Run data, learn, predict, grade, calibrate, compare, shapes, export, trace, recheck, live, stability, stats and report in order. Training uses the RGB proposal measurements, vocabulary names and training automatic scenes. The separate scoring scripts read evaluation metadata. Fifteen probes from unpadded RGB reproduced the saved latents and decisions. The same fitted parameters were reproduced byte for byte from the saved binned training data.
