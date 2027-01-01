# A second person, book spines, swivel chairs and floors

[Measurements by class](../run/shared_vocab/fellows.json) · [Previous run](FLANK.md) · [Audit protocol](COVERAGE.md)

In 63521 the old fit found only the child on the left. The next fit finds the second child. Each head moves with its own torso and both children pass the box and visible-mask tests. Neither child's legs have been recovered. In 95455 several heads line up correctly while the outlines of the people behind the table still overlap. These are different failure stages.

## What the counts mean

Match same-class automatic proposals to individual objects one to one at intersection over union of at least 0.50. Score the box and the visible mask after occlusion separately. Both assignments must agree on the same prediction and reference for a joint hit. There are 33,078 non-crowd objects and 1,994 predictions in 4,932 local COCO photos. All splits have informed rule development.

| Test | Previous | Current | Recall | Precision | From saved integer coordinates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,178 | 1,239 | 3.75% | 62.14% | 1,232 |
| Visible mask | 1,050 | 1,102 | 3.33% | 55.27% | 1,098 |
| Both | 968 | 1,016 | 3.07% | 50.95% | 1,013 |

No previously matched reference was lost in the full precision comparison. Rounding the new outlines loses 12 joint matches and gains nine. Joint precision fell from 51.22%. Of 34 previously unnamed photos with a new label, 14 have a joint hit. Five photos lost their only labels, all unmatched. The 2,705 remaining unnamed photos contain 15,931 individual objects. Across all photos 48 of the 80 categories have zero predictions, accounting for 10,378 targets. Only 793 photos have any joint hit. Only 65 have all individual hits without extra proposals. Parts, backgrounds, groups and omissions outside the COCO vocabulary need separate evaluation.

* In the original 35 photos, 39 boxes, 36 masks and 35 joint targets pass out of 240. Two newly matched book spines in 69768 account for the improvement.
* The supplemental audit rose from 29 to 30 of 441. The floor in 65358 overlaps the marked region by 0.7454, or 0.75157 after rounding. The separate 24-photo audit remains at 6 of 239.
* For the 331 crowd groups there are three group proposals, one box hit and no visible-mask hits. Individual head counts cannot establish group coverage.

## Diagnosing missing people

Across ten previous head surveys, keeping one review per photograph, 1,366 of 2,101 marks lacked a match. Of these misses, 503 had a width under five pixels in the 160-pixel working view. For 1,023 misses the best 80 peaks lacked a sufficiently close candidate scoring at least 3.45. Replacing just the head location and scale with the review and fitting each body separately gave 614 box hits, 461 mask hits and 410 joint hits. This probe permits repeated claims and bypasses other objects. It earns no credit in the table. Even a supplied head often leaves the body wrong.

The new [search](fellow_shape.py) uses the [existing fitted head scores](FLANK.md) and adds two small widths. A nearby candidate needs its own crown and shoulder evidence. It must lie 1.03 to 16 head widths away horizontally with a height difference below 1.4 widths and a log width ratio within 0.44 of zero. The initial head list stays fixed throughout the search so a new mistake cannot support another candidate. Of 53 accepted additional people, 31 passed the box test, 26 the mask test and 24 both.

For weaker [isolated proposals](flank_shape.py), check evidence at 0.88 and 1.14 times the width and compare the same center under three quarter-turns. A relaxed test for cropped subjects misidentified a dog and a zebra. The revised test uses the same threshold at the boundary. Of 41 additions in photos previously lacking a person or head, 15 passed both tests. One more person passed in 92696 where the earlier fit already had a head. In 91349 a second proposal fails both tests.

Three agents [marked 226 heads](../run/shared_vocab/fellows_review.json) in 60 unmarked photographs with rulers. The sample includes 30 potential group additions, 18 possible changes in blank photos, six other active photos and six controls. It is selected for diagnosis. Some distant and occluded marks are uncertain. Using one-to-one center matches within 35% of the marked width and widths between 60% and 150% of the mark, hits rose from 53 of 62 predictions to 88 of 103. Among 38 photos with multiple marked heads, those with at least two matches rose from 10 to 24. In 40 photos outside the earlier fit, matches rose from 31 to 54 of 149 marks. Of 26 new nearby heads in the survey, 21 matched. A head mark alone provides no evidence about eyes or face identity.

## Structural checks across all photos

The first four columns count proposals from each search in isolation. Each perturbation uses the same 4,932 photographs.

| Search | Original | Reflected | Mild blur | 10% brighter | Joint hits in original inventory |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Book spines](volume_shape.py) | 13 | 11 | 0 | 10 | 6 |
| [Swivel chairs](padded_shape.py) | 2 | 2 | 2 | 2 | 2 |
| [Floor](floor_shape.py) | 6 | 6 | 4 | 4 | Outside COCO |

Bounded spines sharing a baseline separate individual books in six shelving scenes. Only six of 1,218 books pass, and mild blur removes all proposals. A padded seat above a central post and paired supports with caster tips identifies two of 1,473 chairs independently of people. Blur loses one backrest. Floors require receding edges meeting an upright or separated upright ends along a common base. Five proposals occur in previously unnamed photos. The lower shelf of a coffee table in 101450 intrudes into the estimated floor. Of 14 reviewed floor regions, seven lack a long detected base, five lack separated supports and one has short uprights.

## Direct edit control

Move the chair by 16 units right and eight down. The caster follows, and the floor stays fixed. Removing the caster's parent link should leave it fixed under the same edit. This example bypasses perception.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "floor", "form": "wood", "outline": [8,160,248,160,248,240,8,240]},
    {"role": "chair", "form": "wood",
     "outline": [56,72,176,72,168,92,123,94,123,180,110,180,110,94,64,92]},
    {"role": "caster", "form": "frame", "parent": 1,
     "outline": [108,180,124,180,124,196,108,196]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "chair", move=[16,8]))
```

The automatic edits move the right child in 63521, the chair with six attached parts in 95828, just the left caster in 5643, one book in 69768 and the floor below the oven in 65358. In each case the other groups retain their coordinates. This checks the programmed hierarchy and schematic decoder. The full observer reproduced 13 of 18 audit latents exactly and 16 role sets. It added a canopy in 87248 and 95828.

## Reproduction and costs

Follow the [inventory procedure](COVERAGE.md#reproduce-the-audit) on the same photographs. Run the head audit separately on each inventory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.audit_profiles "$out" --fellows
python3 -B -m shared_vocab.accuracy "$out" > "$out/accuracy.json"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```

All searches ran on eligible frames. The nearby-head diagnostic examined 6,399 peaks in 1,012 photos in about four minutes on one local CPU worker. No new scores were fitted. Reference overlaps and inspection guided threshold choices. Inference reads image measurements and shared coefficients. Reviews and references are scored separately. The inventory reuses unaffected records. A fresh check found a skipped second person in 91349, so all 178 photos using the tentative rule were reprocessed. In a final check all 337 selected photos matched fresh inference in each of three modes. JavaScript checked 7,263 automatic and 33,850 reference bindings separately. No frozen detector, external inference or paid compute was used.
