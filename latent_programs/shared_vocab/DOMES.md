# Umbrellas and building facades

[Full audit](../run/shared_vocab/repeat.json) · [Previous audit](MOTORCAR.md) · [Scoring protocol](COVERAGE.md)

The strongest improvement was on two photographs with no previous object prediction. In 96762 the encoder now separates the pink umbrella from the facade behind it. It still misses the person and the cars. In 94210 it found one of eleven umbrellas. Six new detections passed both localization tests across the collection. Seven failed at least one. The umbrella rule transferred poorly.

## What counts as correct

Each prediction needs the right object class. Box and visible mask have separate one-to-one assignments with intersection over union of at least 0.50. A joint match requires the same prediction and target in both. The audit counts 33,078 non-crowd instances in 4,932 photographs. There are 2,731 object predictions. The final column scores replay of the quantized JSON.

| Test | Earlier hits | Hits | Recall | Precision | JSON hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,741 | 1,747 | 5.28% | 63.97% | 1,737 |
| Visible mask | 1,577 | 1,585 | 4.79% | 58.04% | 1,576 |
| Both | 1,464 | 1,470 | 4.44% | 53.83% | 1,460 |

Precision previously measured 53.86%. There were no lost joint matches. The 31,608 misses include 7,611 instances of 38 categories with zero predictions across the whole audit. Another 19,638 misses had no candidate of the right category in their photo, 57 appeared only in the experimental search and 4,302 had an incorrect location, mask or count. There were 1,261 unmatched predictions.

Of 4,932 photographs, 1,752 have no visible name of any kind, 3,128 have no scored object prediction and 3,822 have no correct joint match. All three counts matter. Of five newly named photos, three have a confirmed joint match and two have false umbrellas. Only 89 photos match every annotated individual without an extra prediction. Even those can have unrecognized background or parts.

The original 35 stay at 42/240. The previous queue's first 26 improve from zero to 2/735. Supplemental reviews stay at 44/441 in the original scenes, rise from 10 to 11/239 in the omission survey and stay at 17/58 in the wing review. Of 331 crowds, 74 intersect a prediction and two have at least half their area covered. Overlap alone cannot establish a correctly understood group. None of these reviews count toward automatic object scores.

## Where the failures start

The [diagnostic](audit_dome.py) measures how often any fitted outline's box could reach the target before selection. As a separate intervention, it places a single level arch in each known box, removes other layers and scores that arch against the isolated object. Only this intervention sees the supplied location. It can fail on poles, folded fabric, oblique views and occlusion.

| Umbrellas | Targets | Raw box hits | With width at least 24 | Known box, joint | Automatic joint, all rules |
| --- | ---: | ---: | ---: | ---: | ---: |
| All photos | 416 | 56 | 43 | 293 | 11 |
| Priority 26 | 67 | 6 | 3 | 47 | 2 |
| Original 35 | 0 | 0 | 0 | 0 | 0 |

At 160 pixels on the long side, 229 umbrellas are narrower than the 24-pixel selection threshold. This includes 51 of the 67 in the priority set. On the 26 photos, raising the long side from 160 to 256 to 384 gave 6, 8 and 11 raw box hits respectively, while the new rule alone gave 2, 1 and 1 joint hits in isolation. Original source files were used when locally available. Enlarging the remaining frames adds no source detail. The larger scales produced more candidates without improving final recognition.

## Evidence and transfer

Three agents surveyed 1,200 RGB photographs apiece and marked 191 possible canopies in 96 photographs. The [offline measurements](../run/shared_vocab/dome_marks.json) hold the 126 marks from the 3,000-photo fitting split. The 600-photo tuning split had 65 marks. Normalized rows store left, top, right, bottom and optional rim slope. The two development groups exclude the original 35 and the previous priority 26. The remaining 1,271 photographs were reserved for evaluating these rules after selection. Earlier research used these photographs, so this is a development audit. For this partition, sort the remaining photo keys, shuffle with Python Random(945075), take the first 3,600 for the survey, and assign offsets 0, 6, 12 and so on to tuning.

A first approach searched for oriented edges and trained threshold votes with 72,539 examples including 1,662 positives. Many positives were synthetic perturbations of surveyed shapes. Among the 300 highest scoring tuning proposals there were zero correct boxes. That classifier was discarded. Developer inspection of automatic proposals and their errors informed the new geometric checks. No photo identifiers, labels or reference outlines enter the runtime.

The [canopy search](dome_shape.py) sweeps intensity and three symmetric color contrasts. It samples the upper edge and underside in 20 columns per connected outline. It estimates the slope from paired columns and uses a median rim height so that a thin shaft can extend below it. A rounded or pointed crown must persist across contrast levels. A separate check compares changes across the edges with texture nearby. The thresholds and shape families are programmed. The fit values rank evidence and are uncalibrated.

The [facade search](facade_shape.py) seeks repeated rectangular openings along two rows with similar pitch and perspective. It verifies that a quieter band separates them. It emits just the supported patch as a building binding. A pole in 92675 looked like a third vertical frame, so individual windows remain unclaimed. Both searches [insert](exterior_shape.py) their measured regions in the same editable scene and retain existing parent links.

| Evaluation group | New umbrella predictions | Joint hits | New facade patches | Visually plausible patches |
| --- | ---: | ---: | ---: | ---: |
| Fitting | 5 | 2 | 8 | 8 |
| Tuning | 1 | 1 | 0 | 0 |
| Priority | 2 | 2 | 1 | 1 |
| Original 35 | 0 | 0 | 0 | 0 |
| Reserved for this test | 5 | 1 | 2 | 1 |

Two agents independently inspected all proposed regions. They agreed on 8/13 real canopies and 10/11 facade patches. Two real canopies passed the mask test alone. The false umbrellas were a cap, a yellow patch behind a laptop, a small tabletop object, steam and a bird wing. A wooden railing fooled the facade search. Buildings are outside the scored 80 classes. These checks cannot establish facade recall. The reserved sample is too small to estimate dependable precision.

All 240 controls were silent, including flat frames, bands, grids, rings, noise and shuffled photographs. The two rules took about 43 seconds for the full scan with three CPU workers and cached input arrays. Fresh three-mode inference agreed with the incremental update on all 81 photos in the union of changed, original and priority photos. Of 12 example photos the normal encoder reproduced five entire audit latents exactly. The building and umbrella roles agreed on all 12, with a one-coordinate-unit difference in 95559. The remaining differences include existing canopy labels in 94978 and 100827. The native image path and fixed audit path can quantize differently.

## Try an edit without an image

This hand-written two-piece scene uses a level umbrella and a wall patch. Moving the umbrella changes only the second transform. The same operation was tested on automatically inferred pieces in 96762, 94210 and 10743. Separate edits to the building in 92675 and 95266 left the umbrella and bus fixed respectively. The flat forms make these geometry checks visible. They do not reproduce the photographs.

```python
from shared_vocab.library import Library
lib = Library()
z = {"vocabulary": "20dab11d4985b375", "instances": [], "structure": {"pieces": [
    {"form": "plaster", "role": "building", "outline": [20,40,140,40,140,112,20,112]},
    {"form": "fabric", "role": "umbrella", "outline": [144,140,160,124,192,116,224,124,240,140]}
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "umbrella", move=[-56, 0]))
```

Run the following from `latent_programs/` with the local research inputs and audit folders.

```sh
python3 -m unittest shared_vocab.test_exterior_shape
python3 -m shared_vocab.audit_dome /workspace/selection/sprig /workspace/selection/repeat
python3 -m shared_vocab.accuracy /workspace/selection/repeat
```
