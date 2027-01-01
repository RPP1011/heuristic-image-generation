# Screens, books and visible people

[Full measurements](../run/shared_vocab/crossing.json) · [Previous audit](COURT.md) · [Learning a display](CHILD_GRAMMAR.md) · [Evaluation protocol](COVERAGE.md)

## Move a screen without moving the book

Here is a hand-written latent that bypasses image recognition. Run from `latent_programs`. Move the monitor right 24 units and down eight. The front panel should move with it. The book should stay put. Remove the display's parent binding and the same edit should move only the casing.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "tv", "form": "frame",
         "outline": [32,48,168,52,164,140,32,136]},
        {"role": "display", "form": "panel", "parent": 0,
         "outline": [40,56,160,60,156,132,40,128]},
        {"role": "book", "form": "paper",
         "outline": [208,88,228,88,228,164,208,164]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "tv", move=[24, 8]))
```

We checked every expanded transform for the two versions above and for six edits of automatic latents. In 69768 the display followed its monitor. In 87616 moving the display left the case still. A single book shifted within a pile of seven in 91778. A doorway, a monitor shelf and one donut moved independently in 49573, 3823 and 87504. These tests concern geometry. The decoded forms are still coarse.

## What the encoder found

The evaluation compares automatic predictions in the same 4,932 COCO photos, 2,000 with reduced inputs and 2,932 with original RGB available. A joint match requires a class agreement and one prediction paired with the same individual in separate one-to-one assignments for bounding box and visible mask IoU ≥ 0.50. Reviewed regions, corrected latents and crowd labels do not enter the numerator. All automatic and corrected latents compiled separately. The perception code receives pixels and previous image measurements only.

| Structural audit | Predictions | Joint matches | Integer JSON matches |
| --- | ---: | ---: | ---: |
| Earlier default | 3,269 | 1,831 | 1,816 |
| Current default | 3,317 | 1,884 | 1,870 |

The new version recovered 53 individual matches without losing earlier joint matches. Saved JSON gained 54 and lost none relative to the earlier saved version. Comparing the current measured and rounded versions directly, rounding gained 13 and lost 27. Measured recall is 5.70% of 33,078 individuals. Precision is 56.80%. There are 1,433 unmatched predictions. The independent box test gained 52 and lost one in 99658. The mask test gained 56 and lost two, a book in 30455 and a person in 93493. Each lost match was already below threshold on the other test.

| Photos | Count | Targets | Earlier | Current |
| --- | ---: | ---: | ---: | ---: |
| Original | 35 | 240 | 44 | 45 |
| Low coverage | 35 | 749 | 0 | 1 |
| Other development | 3,200 | 21,024 | 1,221 | 1,266 |
| Previously inspected reserve | 1,662 | 11,065 | 566 | 572 |

The priority set uses the first 35 in the previous error queue outside the original and reserve sets. It replaces three resolved cases while preserving the reserve. Both columns use the same split. Only the classroom in 87616 gained an individual match on that queue. All 234 people there still lack a prediction. The reserve gained four screens and two round objects. Prior work saw these data. These are development measurements.

Of 441 independently reviewed regions, measured outline matches rose from 75 to 85 and visible matches from 69 to 79. Saved matches rose from 73 to 83 and 68 to 78 respectively. Of the 362 visible misses, 320 lack the correct role, 31 lack sufficient overlap and 11 have the wrong parent. Among 331 reviewed crowds, six gained overlap. Now 90 have some same-class coverage and five reach half coverage. The group review still has 108 uncertain judgments and 14 mismatches.

## Separate tests

| New pass alone | Prediction change | Joint gains | Saved gains |
| --- | ---: | ---: | ---: |
| Screen verification | +21 | 18 | 18 |
| Room structure | 0 | 0 | 0 |
| Book stacks | +16 | 12 | 12 |
| Conflicting claims | −4 | 12 | 13 |
| Round neighbors | +15 | 10 | 10 |

* **Screens.** [The casing test](workstation_shape.py) checks whether the rim terminates at the corners, then requires structure below or an aligned neighbor. The four-corner [display rule](child_grammar.py) supplies a separately bound child. On 3,270 development photos, removing the corner check raised 15 proposals to 21 with the same 14 hits. Removing paired support left eight hits. The fixed inset also gave 14 hits. The new evidence for device identity comes from surrounding structure. A laptop in 98922 looks like a TV to this rule. In 69768 the recovered display overlaps the reviewed monitor screen at .819. Its exact role differs so it gets no extra supplemental credit.
* **Rooms.** [Junctions and support rails](furnish_shape.py) explain a desk and shelf in 3823, two walls and tiled floor in 49183 and five wall, door and cabinet regions in 49573. Reflection and mild blur preserved all ten additions with anchors fixed. Exposure shifts removed up to two. A row-averaged image originally triggered a false desk. Requiring an observable rail endpoint rejected that control. Other surfaces remain unreviewed. A wall covers an unrecognized toilet in 43979.
* **Books.** [A shared seam search](stacks_shape.py) checks both orientations and separately locates each binding's ends. Putting the spines behind earlier shapes recovered five books. Foreground placement recovered 12. Seven in 91778 survive reflection, 15% dimming and mild blur. At most two of the other five survive any one perturbation. The four firing photos are outside both focus sets.
* **People.** [The layer check](claim_order.py) moves an overlapping foliage estimate and its descendants behind a separately supported person. It retains other foreground ordering. Twelve people match with unchanged geometry. In 100311 and 90572 the earlier canopy covers part of a field or sports court. That incorrect label persists. A second check drops a person if an independently detected small object covers most of its head and lies mostly within its footprint. This removed four unmatched people. It can fail when a real object covers a person's face. The extra joint gain in the combined run is a donut in 16246 exposed by resolving that conflict.
* **Round objects.** [One neighbor pass](ring_neighbors.py) uses the scale of two or more independently measured siblings and tests opposing arcs, radial contrast versus variation around a ring, and agreement across its edge. On development photos the broad search got 12 matches from 24 additions. The stricter rule got eight from ten, also under reflection. Blur and dimming retained five each. Flipping the pixels under unchanged seed geometry gave zero from ten. An erroneous orange on broccoli in 90724 shows the limit of transferring a class by shape.

## Failed controls and replay

Across 1,323 development proposals with a measured head and a person in the photo, widening every body 15% gained 31 isolated matches and lost 43. These comparisons omit assignment and occlusion. In a further 1,299-proposal trial, selecting width, height or lean by multiscale contrast with a penalty gained 16 and lost 29 in isolation. A weak upright versus rotated head score was also unreliable. Five of the ten weakest margins still matched. Neither adjustment is enabled.

A fresh replay in three structural modes agreed on 146 photos including all 80 changes, both focus sets and 44138. The live encoder measures its initial frame intersections on native pixels when available. The large audit starts these intersections on reduced RGB. We tested the live route separately on 11 selected photos. It produced seven identical latents and ten identical sets of matched IDs. In 100311 an additional live person matched. That extra gain is excluded from the audit.

In 87616 the initial native panel was too narrow. [A live retry](panel_retry.py) now requires an otherwise unnamed scene, a second verified panel on reduced RGB and at least .50 polygon IoU with a native panel. This restored the live classroom match. A frame-only control on 177 native images, including 150 sampled with seed 275, rose from six matches among eight proposals to seven among ten. Ignoring other roles also made a cabinet in 88988 look like a screen. The complete live path already names the floor there and skips the retry. This test covers candidate eligibility only.

The evidence archive has scripts, splits, hashes and observed outcomes under `experiments/`. In the research checkout, from `latent_programs`, set `PYTHONPATH=.` with the project dependencies installed, limit BLAS to one thread, and use `python3 -B cache/crossing/scan.py stacks 3` followed by `bash cache/crossing/full.sh`. The audit requires local source photos and the previous measurement caches. The stack scan took 31 seconds with three workers. The three-mode replay ran for about four minutes on a shared four-core CPU. No new training, paid compute or external pretrained model was used. The existing project-fitted head and body detectors remain in use.

There are still 31,194 missed individuals. For 26,271 of them the photo has no proposal of that class. Another 3,865 exceed the detected count. The remaining 1,058 require better positioning or assignment. Coverage is particularly weak on crowded, previously blank scenes.
