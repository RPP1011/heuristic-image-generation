# People, canopies, bowls and signals

[Results](../run/shared_vocab/arcade.json) · [Previous audit](FLIGHT.md) · [Scoring protocol](COVERAGE.md)

In COCO 89012 the encoder adds the adult walking through the corridor. It still misses the child and luggage. In 87891 the new rule finds person silhouettes printed on a storefront. One matches a COCO person annotation. Counting it as a physical pedestrian would misrepresent the street. These are different failures, even though each photograph gained one benchmark match.

## What changed

The [shared final pass](scene_checks.py) runs in both the image encoder and the structure-only audit. It reads measurement arrays, existing scene geometry and candidate head positions. Only ordinary editable pieces reach the decoder. The additions are hand-programmed rules developed using photo examples and error analysis. No stored reference shapes, review labels, photo identifiers, frozen networks or image patches supply detections.

* [Standing figures](company_shape.py) start from unused local peaks of the fine head scan. Compare each peak to the existing heads by diameter, height in the image and horizontal distance. Similar neighbors increase confidence. Only previously accepted heads can vote. Require independent stance support and reject candidates already half covered by an existing person's extent. In the first test just four of 32 proposed people in the reserved photos matched. The stricter rule kept four matches among eleven. Poster silhouettes, tree trunks and railings can still pass.
* [Narrow torsos](torso_fit.py) keep the head, legs, neck endpoints and all vertical coordinates fixed. For tall figures at most 2.15 head diameters wide, dynamic programming follows the left and right sides between existing vertices. Oriented contrast at two scales rewards consistent boundaries. A small outward prior, displacement cost and smoothness cost constrain the path. There is no preferred skin or clothing color. An empty field prevents adjustment. The 311 changed outlines in 258 photos include imperfect fits.
* [Filled bowls](meal_shape.py) use projected ellipses with a second edge, interior variation and boundary support. A preceding cup or plate on the same rim has priority. Without that check, a latte in 90679 acquired a second label that interfered with table visibility. In 21718 the earlier opening search rejected a nearly circular bowl. In 92519 neither of the two distant bowls has a seed in the upper quarter. Placing the far opening by hand and using the same part construction gives 0.908 box and 0.834 mask overlap. This localizes a proposal failure. The manual placement receives zero automatic credit.
* [Canopies](awning_shape.py) use color boundaries, a curved roof and a straight lower edge with either a support or an adjoining arch. In 40497 three touching umbrellas match separately. The search still misses striped and cropped fabric. Early synthetic trials accepted 45 of 75 paired gables. Comparing the residual of a fitted gable to that of a curved roof rejected all 75 and retained 45 of 75 paired arches. Flat tops, isolated unsupported arches, separated unsupported pairs and rounded disks gave zero pairs in 75 tests apiece. The decoder allows twelve vertices per outline. Keeping nine roof samples and three hem samples preserved all five matches across the three affected photographs.
* [Lit signals](beacon_shape.py) require a red aperture and either stacked lens recesses or a row of bright cores with halos. Uneven spacing can indicate vehicle lights, as in 97868. In 98989 three proposals were hidden under an unnamed frame-sized panel. Changing the visibility order recovered two matches. At night the case is an estimate. A small blur removed all six proposals in 98279. There is no evidence for general signal recognition across colors.

## How to read the audit

The joint score requires the same predicted individual to match the same reference in one-to-one assignments for both box and visible mask, at intersection over union of at least 0.50 in each. The integer column reprojects the actual saved scene JSON. The precision denominator is 2,979 predicted individuals. Crowd regions, supplemental marks and human-supplied geometry are separate.

| Test | Earlier hits | Current hits | Recall | Precision | Hits from JSON |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,864 | 1,920 | 5.80% | 64.45% | 1,907 |
| Visible mask | 1,695 | 1,753 | 5.30% | 58.85% | 1,747 |
| Both | 1,576 | 1,632 | 4.93% | 54.78% | 1,622 |

The 4,932 photographs have 33,078 non-crowd instances. There are 31,446 misses and 1,347 unmatched predictions. Rounding loses 23 joint matches and gains 13. The saved JSON has 4.90% recall and 54.45% precision. Only 1,180 photos have a joint match, and 91 match all annotated individuals without extra predictions. In 1,706 photos the encoder names no visible region. Across all classes, objects whose shorter bounding-box side is below eight pixels in the working frame have 1.51% recall, compared with 12.81% at 64 pixels or more.

| Partition | Photos | Targets | Earlier hits | Current hits | Predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 35 | 240 | 42 | 42 | 53 |
| Lowest prior coverage | 35 | 870 | 0 | 11 | 16 |
| Development | 3,200 | 20,796 | 1,002 | 1,041 | 1,920 |
| Reserved for the initial trial | 1,662 | 11,172 | 532 | 538 | 990 |

Five of the 35 lowest-coverage photos gained their first match. The supplemental results remain 44/441 regions, 12/239 omission checks and 17/58 wing checks. Of 331 reviewed crowd regions, 82 have some overlap with a same-class prediction and three reach half coverage. These overlaps can come from individuals. They do not establish group recognition.

The encoder proposes individuals in 43 of the 80 classes. Unrepresented classes account for 7,308 misses. Another 19,492 targets have no automatic prediction of the right class in their own photo. Class counts fall short by another 3,648 individuals. Perfect geometry and assignment could recover at most 998 further matches, for a ceiling of 2,630/33,078 (7.95%) if those counts stay fixed.

## Transfer and controls

The first 35 development photographs and the next 35 lowest-coverage cases in the preceding queue were prioritized. The remaining IDs were shuffled with seed 721005 and divided into 3,200 development and 1,662 reserved photos. The first trial added 122 predictions and gained 58 joint matches while losing one. Only six gains came from the reserved photos, including one torso adjustment. Later changes used observed errors in this partition. Earlier studies also used the collection. Treat these figures as development measurements.

| Rule enabled alone | Added predictions | Joint gains | Gains in reserved photos |
| --- | ---: | ---: | ---: |
| Additional people | 47 | 24 | 4 |
| Torso adjustment | 0 | 11 | 1 |
| Signals | 17 | 10 | 0 |
| Bowls | 8 | 6 | 1 |
| Canopies | 5 | 5 | 0 |

The final pass lost zero previous joint matches. Comparing the same torso vertices with a fixed outward displacement on each side, widths of 0.105, 0.210 and 0.315 head diameters gained 4, 8 and 13 matches and lost 0, 6 and 14 respectively. The measured boundaries gained 11 and lost zero. Only one of these eleven gains was in the reserved partition.

Two agents independently reviewed the original 122 additions without scores. Of the 77 retained proposals both considered 54 clear and rejected 12. Five were at least partial according to both and six were uncertain or disputed. Five rejected people were printed on one storefront. The reviewers also identified a pizza mistaken for a bowl in 41398. These judgments apply to the proposed locations, before simplifying the five canopy hems. They are separate from the benchmark.

## Where the search stops

Of 9,181 annotated people, 991 match. To isolate candidate generation, test the head scan's retained peaks before the final acceptance step. Give each projected person an otherwise empty scene. For each missed target, measure the best overlap it can get. This deliberately optimistic diagnostic can reuse one candidate for multiple targets and has no effect on the one-to-one score.

* Of 8,190 misses, 6,956 have no candidate reaching even 0.10 box overlap in this scan. Another 827 have only weak boxes, 130 reach 0.50 on the box alone and 277 can reach both thresholds if tested alone.
* Of 243 people in the priority photos, none match automatically. Only five have a passing candidate among 17 peaks in isolation. Raising the limit from 14 to 64 peaks per frame gives 21 peaks after filtering and reaches six targets. Lowering the crown threshold from 2.67 to 1.8 adds no further passing targets under the same body filter.
* Removing that filter as well gives 2,225 candidates reaching just 38 missed targets. The same relaxed search on the original 35 gives 2,202 candidates reaching five missed targets. This variant stays disabled. The main limitation is the range of locations, poses and visible extents proposed before acceptance.

## One manual edit

A person can write the same latent without the encoder. Move the signal by 24 coordinate units to the right and eight down. Its lens should follow while the umbrella stays fixed. Removing the parent field should leave the lens in place as well.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"form": "frame", "role": "traffic_light",
         "outline": [60,32,80,32,80,100,60,100]},
        {"form": "paper", "role": "signal_lens", "parent": 0,
         "outline": [64,38,76,38,76,50,64,50]},
        {"form": "fabric", "role": "umbrella",
         "outline": [140,94,152,78,166,72,180,78,192,94]},
    ]},
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "traffic light", move=[24, 8]))
```

## Reproduction and limitations

From `latent_programs`, run `python3 -B -m unittest shared_vocab.test_scene_checks shared_vocab.test_meal_shape shared_vocab.test_beacon_shape shared_vocab.test_awning_shape`. The [audit protocol](COVERAGE.md) describes the required photographs and separate reference annotations. The evidence package includes the split lists, search diagnostics, review sheets, trials and per-image differences. Use the runtime alone to replay a saved scene.

* The final scan used three local CPU workers and took 67 seconds while other tests were running. This excludes precomputing the earlier measurements. The audit frame has a 160-pixel long side, with additional source detail where available. The final pass changed 305 photographs.
* JavaScript checked all 4,932 saved automatic scenes with 10,864 named pieces. This includes parts and background regions. The independent foreground edits on six examples moved only each selected piece and its descendants. The disconnected manual control left the lens fixed.
* The full Observer reproduced six of twelve example latents exactly. For the selected body, head, bowl, rim, interior, umbrella, signal and lens roles, eleven had identical outlines and parent roles. In 87891 some body and head coordinates differ by one unit. Other discrepancies include an extra tree canopy in the corridor in 89012 and differences in unnamed panels. The dataset numbers describe the structure-only audit.
* The client validation detects format and binding errors. It cannot certify a label's meaning or prove that a decoded scene captures everything in the photograph.
