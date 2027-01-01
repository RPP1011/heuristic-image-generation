# Independent figures, appliance doors and aircraft

The [seventh audit](../run/shared_vocab/stance.json) tests where new names come from and what moves when an object is edited. Perception runs on the full photograph. The reference polygons, anonymous review marks and COCO identities are used only for scoring and diagnostics. These are repeated development measurements on a local inventory. The rules have seen failures from this inventory during development.

## How much of the inventory is recognized?

| Measure | [Previous](CONTEXT.md) | Current |
| --- | ---: | ---: |
| Photos without a visible name among 4,932 | 3,086 | 3,038 |
| Photos with a COCO object proposal | 885 | 946 |
| COCO object proposals | 1,240 | 1,313 |
| One-to-one box matches among 33,078 objects | 692 | 748 |
| Visible mask matches among 33,078 | 599 | 651 |
| Photos with any box match | 537 | 586 |
| Photos with every non-crowd box matched | 32 | 51 |
| Original 35 with any box match | 25 | 26 |
| Box matches among their 240 objects | 29 | 32 |
| Mask matches among their 240 objects | 25 | 28 |
| Supplemental matches requiring the requested parent | 23 of 441 | 25 of 441 |

The [inventory protocol](COVERAGE.md) matches same-class predictions at intersection over union of at least 0.5. Box precision is 57.0% and recall is 2.26%. Mask precision is 49.6% and recall is 1.97%. Replaying the integer latent changes the totals to 749 box matches and 649 masks. The separate corrected replay measures what the representation can express. Its labels receive no detection credit.

No previously matched object lost its match. Of 48 newly named photos, 37 gained a box match and 33 a mask match. All 331 crowd groups remain unresolved. A polygon for an individual cannot consume a supplemental group mark. Among [239 additional regions in 24 busy photos](OUTLINES.md), 4 pass, 198 lack the requested role, 1 misses the outline and 36 await group review. The four matches are a person and head in 33172 and a washer and its door in 88759.

## What changed?

* **People.** If neither the initial search nor a pair succeeds, a single candidate can now qualify on its own. The search tests distinct peaks for orientation, an open chin, consistent shoulders and flank support across scales, then requires leg evidence or plausible truncation at the frame edge. An accepted figure cannot start another round of proposals. Of 45 added figures, 28 match a box and 24 a mask. A clock in 99443 and a cake decoration in 12464 still pass. In 65979 the rule locates only one diner.
* **Aircraft.** The detector follows a long central body and transverse contours. All 24 new airplane proposals match boxes and masks in 19 photos, including six airplanes in 99066. There are 205 airplane targets in total. In an anonymous review of those 19 photos and five controls, the initial fit matched six of 58 wings and fins. Following each tip inward toward the fuselage raised this to seven wings and ten fins. The marks guided that change. The new outlines still miss a wing in 22797 and include part of an engine in 80518. Blur introduces three false aircraft.
* **Appliances.** The repeated knobs and surrounding frame can locate an oven independently of a window. All 12 proposed ovens match, including four additions, among 204 targets. In 1573 the panel and door now have the required parent. Three windows in 55398 and 57673 overlap their marks but attach to doors. Their reviewed parent is the oven, so they remain strict failures. A rim, inner ellipse, cabinet and seam suggest a front-loading machine in 88759 and 79415. The rule cannot distinguish a dryer reliably. These machines are outside the COCO class inventory.
* **Backgrounds.** The existing sky test matches 234 of 250 marks in a selected 270-photo review. A broader rule confused ceilings and furniture with sky and was left out. There is no exhaustive background score.

A separate head survey used full frames without prediction overlays. The 90 photos include 51 probable cases, 20 near misses and 19 random controls. Head centers and widths are approximate. The encoder matched one of 209 centers before this pass and 32 afterward, including 31 of the 45 new predictions. The isolated candidate search matched 38 of 53 proposals before suppression and interaction with other rules. Reflection gave 26 of 37, increased brightness 34 of 47, blur 21 of 29 and inversion upside down zero of one. A separate experiment estimating a body template from agreement across rules improved the first 100 ranked candidates but gave 91 matches among 250 with or without the template. It is excluded from inference.

## Edit a door independently

This small control uses the same parent indices and role names as the measured scene. Moving the upper door should move its glass too. Detaching the window by removing its parent should keep it fixed.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "oven", "form": "metal", "outline": [23,100,73,100,73,169,23,169]},
    {"role": "oven_door", "form": "frame", "parent": 0,
     "outline": [25,105,71,105,71,137,25,137]},
    {"role": "oven_window", "form": "navy", "parent": 1,
     "outline": [27,112,69,112,69,130,27,130]},
    {"role": "oven_door", "form": "frame", "parent": 0,
     "outline": [25,137,71,137,71,169,25,169]},
    {"role": "oven_window", "form": "navy", "parent": 3,
     "outline": [27,144,69,144,69,162,27,162]},
]}}
moved = lib.edit(z, "upper oven door", move=[20,0])
before, after = lib.expand(z), lib.expand(moved)
```

Five automatic edit checks compare every transform. The upper oven door moves with its window in 55398. The panel moves with four knobs in 1573. Both wings move with the airplane in 11525. The center person keeps their head while two neighbors stay fixed in 33172. The door carries its glass while the cabinet stays fixed in 88759. The decoded shapes are schematic.

## Reproduction

Follow the [local inventory instructions](COVERAGE.md#reproduce-the-audit) and retain the preceding run for comparison. This pass reused unchanged measurements, rechecked the integrated search in three modes on 160 frames and repeated the check on the 13 frames affected by the aircraft refinement. The JavaScript compiler processed 5,259 automatic and 33,850 evaluation bindings separately.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.compare_audits "$previous" "$out" "$out/comparison.json"
python3 -B -m shared_vocab.audit_profiles "$out" --stance
python3 -B -m shared_vocab.review_parts "$out/automatic.zip" "$out/additional.json" --sample omissions24
python3 -B -m shared_vocab.review_parts "$out/automatic.zip" "$out/aircraft.json" --sample wing_review
python3 -B -m shared_vocab.audit_sky "$out"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```
