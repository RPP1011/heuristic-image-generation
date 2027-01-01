# Glasses and place settings

[Full audit](../run/shared_vocab/atlas.json) · [Previous audit](DOMES.md) · [Scoring protocol](COVERAGE.md)

In photo 98029 the encoder found four plates and traced a round table around them. The table's box reached 0.84 intersection over union and the visible mask reached 0.73. The outline extends past the far edge onto the floor. This was the only new joint match in the 26 lowest-coverage photos. All nine new glass matches came from fitting photos. The new rules have yet to improve object recall on the reserved photos.

## Automatic scores

Each measurement uses one-to-one matches of the same class with at least 0.50 intersection over union. The joint test requires both overlaps for the same pair. The last column repeats the evaluation after rounding the editable geometry for JSON. All 4,932 photos have been development data across iterations.

| Test | Earlier hits | Hits | Recall of 33,078 | Precision of 2,750 | JSON hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,747 | 1,761 | 5.32% | 64.04% | 1,751 |
| Visible mask | 1,585 | 1,595 | 4.82% | 58.00% | 1,586 |
| Both | 1,470 | 1,480 | 4.47% | 53.82% | 1,470 |

All previous joint matches survived. There are 1,270 unmatched predictions. Of 31,598 missed objects, 7,611 belong to the 38 categories with no predictions, 19,591 lack a prediction for that class in the same photo, 57 occurred only in the experimental search and 4,339 failed on location, shape or count.

There are 1,742 photos with no visible name, 3,121 with no scored prediction and 3,816 with no joint hit. Only four of the ten newly named photos have a joint hit. In 89 photos every annotated individual matched without extra predictions. That leaves parts, background regions and unannotated objects open even there.

| Group for this experiment | Photos | Objects | Previous joint hits | Current joint hits |
| --- | ---: | ---: | ---: | ---: |
| Original | 35 | 240 | 42 | 42 |
| Lowest coverage | 26 | 720 | 0 | 1 |
| Fitting | 3,000 | 19,587 | 858 | 867 |
| Tuning | 600 | 3,848 | 178 | 178 |
| Reserved | 1,271 | 8,683 | 392 | 392 |

On separate reviews the original 35 scenes still match 44/441 supplemental regions. The omission survey gained a plate in 98029 for 12/239 and the wing review stayed at 17/58. Of 331 crowds, 74 intersect predictions and two have half their area covered. None of the three explicit group proposals passed the mask test. These counts and all review marks are excluded from the automatic object scores.

## How much could perfect localization fix?

The [count audit](audit_counts.py) holds the predicted labels and their counts fixed within each photograph. For each category, the smaller of the predicted count and the target count bounds the possible number of matches. Summing these limits gives 2,412 matches, or **7.29% recall**, even if every shape could move and deform freely. This is an upper bound. It gives no credit in the measured results.

The encoder misses 30,666 objects even under that assumption. The 7,611 with no class coverage and 19,648 with no deployed prediction of their class in that photo account for most of them. In the latter count, 57 only appeared in the experimental search. Another 3,407 require additional copies of a class the encoder already proposed in that photo, including 2,796 people. The remaining 932 misses could in principle be addressed through placement, visibility or assignment. The encoder also makes 338 surplus predictions that cannot match an object with those class counts.

| Shorter side of target box, scaled to a 160 pixel long edge | Objects | Joint matches | Recall |
| --- | ---: | ---: | ---: |
| Under 8 | 12,066 | 104 | 0.86% |
| 8 to under 16 | 7,044 | 186 | 2.64% |
| 16 to under 32 | 6,553 | 372 | 5.68% |
| 32 to under 64 | 4,769 | 487 | 10.21% |
| 64 and over | 2,646 | 331 | 12.51% |

This describes a size association. Object classes and clutter vary across bins, so these numbers alone cannot predict the effect of higher resolution. To reproduce counts.csv from the saved errors.jsonl, run the command below with the audit directory as the argument. Include the optional references for size.csv when the COCO inventory is available.

```sh
python3 -B -m shared_vocab.audit_counts /workspace/selection/atlas --references cache/coverage/all.json
```

## Where glasses go missing

As a diagnostic only, supply each known glass box to the same tapered outline, allowing its width and height to fit the box. Check it in isolation against the visible mask. Compare this with the best one-to-one assignment of outlines among up to 16 peaks per photo from the new search, also in isolation and before classification. The new search binds width to height. The gap includes scale and aspect errors as well as missed centers.

| Group | Glasses | Shorter than 14 pixels | Supplied box, joint | Search peaks, joint |
| --- | ---: | ---: | ---: | ---: |
| Fitting | 162 | 53 | 122 | 15 |
| Tuning | 19 | 9 | 17 | 0 |
| Reserved | 87 | 33 | 79 | 4 |
| Original | 2 | 0 | 2 | 0 |
| All | 270 | 95 | 220 | 19 |

The deployed encoder combines old and new rules. It gets 15/270 glasses, up from six. In 94379 all three proposed glasses pass. In 91463 just one box passes in a dense row and all three masks fail. In 94000 a short stem breaks the mask fit. In 90802 a glass passes and the bottle beside it is missing. In 90569 the new search proposed a correct glass that the previous encoder already knew.

### What was learned

Three agents examined 3,600 whole photographs for bottles, stemmed glasses and upright cups. They marked 344 examples directly from the images. Their survey is incomplete. With the original and priority photos set aside, the survey used a shuffled inventory with seed 826550 and every sixth survey image reserved for tuning. The [fitting marks](../run/shared_vocab/goblet_marks.json) comprise 146 bottles, 44 stemmed glasses and 105 cups. The remaining 49 marks were for tuning. Only pixels enter inference. The code reads neither file names nor reference labels to decide what to emit.

A linear classifier over oriented edges found qualifying boxes among its highest peaks for 1/106 bottles, 0/19 glasses and 7/87 cups on tuning photos. Contour width profiles found 3, 1 and 1 respectively. The [paired search](goblet_shape.py) treats the direction and strength of two opposing edges as a single observation. It quantizes each cell into ten possible symbols, measures their joint frequencies at 70 opposing locations in a 14 by 10 grid and sums the evidence at 12 heights from 14 to 132 pixels. It measures signed changes inside and outside the proposed outline and applies 120 small threshold trees with up to six leaves. The [fit](measure_goblet.py) used 24,494 examples including 531 positives after perturbing the surveyed locations. Its [stored values](../run/shared_vocab/goblet_votes.json) take 49,341 bytes. Scores rank evidence and have no probability interpretation.

For the following trial each cell counts correct boxes over proposed boxes, before merging with the existing encoder. Thresholds of 2, 1.2 and 1.25 were chosen before looking at the reserved results. The choice of which rule to keep used those results.

| Trial | Fitting | Tuning | Reserved |
| --- | ---: | ---: | ---: |
| Bottle | 4/6 | 0/1 | 0/2 |
| Stemmed glass | 13/19 | 0/0 | 1/1 |
| Cup | 7/11 | 0/1 | 0/3 |

There were no trial predictions in the original or priority groups. Only the stemmed rule was retained. It adds 18 glasses and 18 attached bowls after duplicate removal. A bowl is an estimate from the upper portion of the outline. Its attachment does not independently establish that the bowl was correctly localized.

## What supports a plate or table

The [plate search](plate_shape.py) fits ellipses to contours and samples 48 directions across the rim. It uses grayscale edges, texture and brightness. Its bright-rim requirement can miss dark dishes. Two agents checked the initial 18 detections independently. They agreed on 13 plates and three errors. A road marking, a rectangular baking sheet with pizza and a can lid were mistaken for plates. The two disputed cases in 97589 and 90707 may be shallow bowls.

After inspecting those failures, including one on a reserved photo, the code requires a sustained rim across two thirds of the sampled directions and tests for interior variation or a weak second outer ring. This removed the three agreed errors. The remaining 15 predictions include both disputes. These checks cannot measure recall or provide an independent estimate of the revised rule's precision. Plates lie outside the 80 scored object categories.

Three or more settings allow a search for an enclosing table. Their median projected aspect ratio constrains the table tilt. At least 30 of 96 directions must support its edge. The single success in 98029 gives little evidence about transfer. The [insertion code](tableware_shape.py) places plates above the table and preserves the parent indices of other objects.

## Robustness and reproduction

Across 27 triggered photos, replaying the search after horizontal reflection recovered 4/20 raw glasses, 13/15 plates and the one table. A Gaussian blur with sigma 0.55 recovered 4, 10 and 1. Increasing intensity by 10% recovered 8, 8 and 0. These are same-role box agreements at 0.50 after mapping back, before duplicate removal. They measure instability even when the detections are wrong. All 240 controls were silent across flat images, stripes, grids, rings, noise and shuffled photographs.

The three searches together took about 48 seconds for 4,932 cached frames with three CPU workers. They process unpadded grayscale at 160 pixels on the longer side. Fresh inference in three modes reproduced the incremental update on all 87 photos in the union of triggered, priority and original photos. The normal image encoder reproduced all tableware geometry in 12 examples. Seven entire latents were identical. Other differences included wall, plant and canopy labels. The normal path and the audit path can quantize differently.

### Try an edit without a photograph

This hand-written scene tests the parent link. Moving the glass carries its bowl. The plate and table stay fixed. The five automatic edit tests moved individual plates in 98029 and 90679 and glasses in 94379, 91463 and 90802. The decoded flat shapes show the geometry of these edits.

```python
from shared_vocab.library import Library
lib = Library()
z = {"vocabulary": "20dab11d4985b375", "instances": [], "structure": {"pieces": [
    {"form": "wood", "role": "dining_table", "outline": [16,150,230,150,230,208,16,208]},
    {"form": "metal", "role": "wine_glass",
     "outline": [42,58,86,58,92,88,84,110,67,124,67,152,85,162,43,162,61,152,61,124,44,110,36,88]},
    {"form": "panel", "role": "glass_bowl", "parent": 1,
     "outline": [42,58,86,58,92,88,84,110,67,124,61,124,44,110,36,88]},
    {"form": "paper", "role": "plate",
     "outline": [122,178,136,164,170,158,204,164,218,178,204,192,170,198,136,192]}
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "wine glass", move=[20, 0]))
```

From the latent_programs directory, the first command runs the focused tests. Refitting requires the original local survey photographs. The last command verifies that the fit reproduced the recorded values byte for byte.

```sh
python3 -B -m unittest shared_vocab.test_tableware_shape
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B -m shared_vocab.measure_goblet /tmp/goblet.json --workers 2
cmp /tmp/goblet.json run/shared_vocab/goblet_votes.json
```
