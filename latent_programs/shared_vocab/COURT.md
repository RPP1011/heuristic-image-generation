# People, bowls and kitchen surfaces

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

[Audit record](../run/shared_vocab/court.json) · [Screen completion experiment](CHILD_GRAMMAR.md) · [Previous audit](AVENUE.md) · [Scoring](COVERAGE.md)

## Extend a keyboard without moving the screen

Run from `latent_programs`. This example supplies a laptop by hand, bypasses image detection and uses the experimental rule to fill in a display. Coordinates 3 and 4 belong to the front edge of the keyboard deck. Change their y values and recompute. The screen outline stays fixed. Moving the laptop through the editor carries the screen along. Removing its parent field breaks that link.

```python
import json
from pathlib import Path
import numpy as np
from shared_vocab import child_grammar
from shared_vocab.coverage_study import latent
from shared_vocab.library import Library

lib = Library()
data = json.loads(Path("run/shared_vocab/child_grammar.json").read_bytes())
rules = {int(n): child_grammar.Rule(**v) for n, v in data["rules"].items()}
outline = np.array([[44,36], [188,36], [188,132], [220,184],
                    [12,184], [44,132]], float)

def make(poly):
    parent = ({"form": "metal", "role": "laptop"}, poly, "example")
    rows = child_grammar.attach([parent], None, rules, verify=False)
    return latent(np.array([256, 256]), rows, lib.version)

z = make(outline)
before = lib.expand(z)
after = lib.expand(lib.edit(z, "laptop", move=[24, 8]))
```

The rule learned which four corners to use and how far to inset each. We supplied the allowed operations, order of the input vertices, output type and device categories. The demonstrations came from the earlier detector. On independent reviewed screens the rule tied a simple fixed inset in match count. No completion or anonymous frame proposal receives detection credit. See [the experiment](CHILD_GRAMMAR.md) for the split and failure cases.

Six tests on automatic latents moved the laptop and display in 89238, bowl and rim in 101456, rim alone in 42427, left cabinet in 65358, countertop in 57673 and person and head in 91636. In each test we measured all transforms including the ones expected to remain fixed. The decoder still renders coarse shapes.

## What failed and what changed

* **People.** Previously rejected head peaks sometimes agree with separate upright windows. In 35 low-coverage photos, only five of 165 unclaimed pairings could match an individual using either initial shape in isolation. [The new check](paired_shape.py) compares position and scale, then tests torso support under the head, also in reflection. Holding the head descriptor fixed, it shifts the proposed location 1.4 head diameters in each cardinal direction. The original and reflected mean must beat the best displaced score by 0.75. A strong full-body window can change the extent when scales disagree. Removing the displacement test and penalty gave 19 additions and eight matches. Keeping them gave 13 additions and eight matches, seven after rounding. The check reuses project-fitted gradient detectors described in [the previous audit](AVENUE.md). Its thresholds are hand set. It recovers a person behind a motorcycle in 91636 but fails to explain the pose of a seated rower in 91712.
* **Bowls.** The older closed-contour search needed a width of 31 pixels at the search scale. It had no starting candidates in 101456. [The side-view rule](vessel_shape.py) looks for two arcs, a lower edge supported through the middle and both sides, and consistent wall brightness and color. It adds four bowls with attached rims. Three match and a train detail in 36448 fails. With earlier claims fixed, reflection gave two matches in three proposals, reducing exposure by 15% gave two in two and mild blur gave one in three on development photos.
* **Kitchens.** [The new surface search](interior2_shape.py) uses an already detected oven door for scale. It needs long horizontal steps on both sides, then supporting uprights, seams and rails. Stacked openings can defeat it. It added 13 pieces on three photos. Eight reviewed regions in 57673 and 65358 matched even after layering. Holding the appliance fixed, reflection and reduced exposure kept all eight, mild blur kept seven. Five regions on 83060 lack review targets. One overlaps a microwave. The counter edge must appear in front of the base cabinets.

## Coverage

The audit uses 2,000 reduced RGB inputs and 2,932 photos with native pixels available. A match requires the same prediction and individual in separate one-to-one class assignments for box and visible mask, each at IoU ≥ 0.50. Crowds and supplemental reviews are separate. Reference outlines are evaluation controls only. The previous search and this one compiled automatic and corrected latents separately. No inference rule reads filenames or annotations.

| Encoder | Predictions | Direct matches | Integer JSON matches |
| --- | ---: | ---: | ---: |
| Previous default | 3,252 | 1,820 | 1,806 |
| Current default | 3,269 | 1,831 | 1,816 |

Direct recall is 5.54% of 33,078 individuals and precision is 56.01%. No previous joint matches were lost in either comparison. One small person in 101435 missed after rounding. There were 13 additional box matches and 11 additional mask matches. The main obstacle remains missing proposals. For 6,880 targets the class is never predicted and for 19,441 more it is absent in that photo.

| Split | Photos | Targets | Earlier | Current |
| --- | ---: | ---: | ---: | ---: |
| Original | 35 | 240 | 44 | 44 |
| Low coverage | 35 | 760 | 0 | 3 |
| Other development | 3,200 | 21,013 | 1,210 | 1,218 |
| Previously inspected reserve | 1,662 | 11,065 | 566 | 566 |

The refreshed priority queue differs from the earlier 35. Both columns use the same refreshed selection. The gains there are 91636, 101456 and 42427. The four additions on the reserve produced zero extra matches. Earlier work saw the reserve and we inspected errors during development. Transfer to unseen photographs is unproven.

Across 441 supplementary targets, outline matches rose from 67 to 75 and visible matches from 61 to 69. Saved outlines rose from 65 to 73 and saved visible matches from 60 to 68. A matching role was absent for 330 regions. Of 331 crowd groups, 89 have some same-class overlap and five reach half coverage. Four groups gained area. No crowd receives individual credit.

## Replay and costs

Run `python3 -B -m unittest shared_vocab.test_child_grammar shared_vocab.test_paired_shape shared_vocab.test_vessel_shape shared_vocab.test_interior2_shape`. The evidence archive contains the split, per-image assignments, individual controls, examples, failure plates, measurement scripts and hashes. The full study requires the original local photos and earlier measurement caches. The runtime can process a new image without those files.

With earlier measurements cached, scanning 4,932 images took about 23 seconds for people, 20 for bowls and one for kitchens using three, three and one local CPU workers respectively. The combined scoring and replay took about 150 seconds. No new fitted model, external vision model or paid compute was used.

A fresh run of all three structural audit modes on 86 photos agreed with the stored records, including all 20 changes, both 35-photo groups and 44138. Live encoding starts the room pass from native pixels where available, while the audit starts that pass from a reduced RGB image. We separately ran the live encoder on 11 selected examples. Eight latents were identical, nine agreed on the selected person, bowl and kitchen geometry, and all 11 agreed on the IDs of the matched individuals. These examples cannot establish live accuracy across all 4,932 photos.

In 101456, the native room pass identified eight protrusions on patterned wallpaper and called it a canopy. The reduced pass had no canopy candidate. Both found the same bowl and rim, but the spurious surface covered them in the live latent. The ordering check now keeps a completely enclosed, measured bowl and rim in front of such a canopy. It leaves a partially overlapping canopy or other foreground object alone. The false canopy label persists. The live bowl recovered its joint match and the audit records stayed byte-identical. See the two live latents under `occlusion-before/` and `observer/101456/` in the evidence archive. In 90344 and 97423 small coordinate changes remain.
