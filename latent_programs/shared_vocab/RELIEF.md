# Water, boats, forks, bottles and cars

[Measurements](../run/shared_vocab/relief.json) · [Previous run](FELLOWS.md) · [Audit protocol](COVERAGE.md)

Move the boat in 43133 and the hull should follow. The water and the separately inferred rider keep their coordinates. A second person is still missing. The automatic shape is a coarse estimate of the boat, and the small waves and reflected boat remain unrepresented.

## Full inventory

Use one-to-one assignments of same-class predictions to 33,078 individual objects across 4,932 local COCO photographs. A hit needs intersection over union of at least 0.50. Joint hits require the same prediction and object to match in both the box and visible-mask assignments. Precision uses all 2,010 automatic individual-object predictions. Changes were measured on repeatedly inspected development data. Generalization to unseen photographs remains unknown.

| Test | Previous hits | Current hits | Recall | Precision | Saved integer geometry |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,239 | 1,255 | 3.79% | 62.44% | 1,248 |
| Visible mask | 1,102 | 1,117 | 3.38% | 55.57% | 1,113 |
| Both | 1,016 | 1,031 | 3.12% | 51.29% | 1,028 |

All previously matched individual objects retained their matches. Rounding this run's outlines loses 12 joint hits and gains nine others. The new rules contribute seven bottles, three cars, three forks and two boats to the joint count. A third boat passes the box test alone. The encoder now predicts 34 of 80 categories. The other 46 contain 9,844 objects.

Of 24 previously unnamed photos with new labels, seven have a joint match. Sixteen others have a water region that passes an independent coarse boundary check. The remaining water region in 3920 covers too little of the scene. The 2,681 unnamed photos still contain 15,802 objects. Only 803 photos contain any joint match. In 65 photos all individual annotations match without additional individual predictions. This leaves the rest of each scene, including groups, untested by that count.

In the original 35 photos, 40 boxes, 37 masks and 36 joint matches pass out of 240 objects. Water and the attached hull in 43133 raise the supplemental review from 30 to 32 of 441. Their footprint overlaps are 1.000 and 0.6526. The separate 24-photo audit remains at 6 of 239. The 331 crowds still have only three group proposals, one box match and no group mask matches. Review marks and supplied references never receive detection credit.

## Finding a surface before its occupants

Initial horizontal edge counts selected railway tracks, runways, grass and shelves. The [water search](ripple_shape.py) measures the frequency of changes from a crest to a trough, the contrast across and along ridges and how rapidly nearby columns stop agreeing. It uses no color. In each of ten height bands it measures both the average and the variation across nine cells.

I estimated upper and lower edges in tenths of frame height on 360 unmarked photographs. The samples comprise 192 strong initial responses, two batches of 56 weaker or alternative responses, and 56 controls. The [fit](measure_ripple.py) uses [245 photographs](../run/shared_vocab/ripple_fit.json) from the development and reserved sets, excluding the original 35. Of those, 77 have a water mark. The shared [80 integer threshold votes](../run/shared_vocab/ripple_votes.json) occupy 3,709 bytes as JSON. The remaining [115 checks](../run/shared_vocab/ripple_check.json) influenced the programmed rule choices. The fit uses no COCO targets.

In 43133 the central boat interrupts the texture. A search based on votes alone assigned no interval. A second check measures patch support across the width, allowing strong patches on both sides to bridge a gap. It selects a contiguous interval at least three bands high. The latent carries one named quadrilateral representing the water behind any foreground objects. This approximation misses curved and oblique shores.

Three agents separately [marked 60 photos](../run/shared_vocab/ripple_review.json) from images with rulers and no prediction overlays. These included all 33 positive predictions, 14 near misses and 13 other controls. Of 44 marked surfaces, the rule proposed 33 and 28 passed the [footprint test](audit_ripple.py). The integer result is also 28. Outside the fit 14 of 22 marked surfaces passed. The sample is enriched for positive detections. Reviewers differ about the limits of breaking surf and diagonally sloping shores. In 100081 the estimated water extends into the sand. The existing sky estimate also covers some of the beach.

* Requiring transverse variation and checking long parallel segments removed a false surface on railway tracks in 100063.
* Turning all 4,932 images by 90 degrees yielded a single detection on a barred enclosure in 68570. The dominant spacing varies across the image. Column by column, 92% show stable repetition at some lag of four to sixteen pixels. Rejecting regions with that property over at least three quarters of the columns eliminated the response without changing any of the original, reflected, blurred or brighter results.
* The [boat rule](hull_shape.py) measures a continuous low span against water at both ends. It checks for clearance above, support across six sections, and the vertical extent of the body. The taper and upturned ends are programmed approximations. Two separate kayaks in 92335 cannot safely be resolved by this rule. In 45994 the detected boat ends too early beside the dock. In 91712 the water search already fails before the rowers can be separated.

## Isolating the occlusion error

With the new boat drawn after the rider in 43133, the rider lost both matches. Holding every polygon fixed and moving just the outer shell behind the rider restored the rider's box alone. Moving the entire vessel behind the person restored the mask too. The boat mask improved from 0.5248 to 0.5731 and the rider mask returned to 0.5404. The other two boat results were unchanged. A person in the water behind a boat could need a different depth order.

## Related structural searches

The first four columns count isolated predictions over all 4,932 photos with each transformation. The final column counts joint matches after integrating the original geometry.

| New search | Original | Reflected | Mild blur | 10% brighter | New joint hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Bottle pairs](neck_shape.py) | 7 | 7 | 5 | 6 | 7 |
| [Cars in profile](motor_shape.py) | 3 | 3 | 1 | 3 | 3 |
| [Forks](utensil_shape.py) | 3 | 3 | 1 | 3 | 3 |
| Water | 33 | 33 | 1 | 29 | Outside COCO |
| Boats | 3 | 3 | 0 | 2 | 2 |

The first bottle search needed a four-pixel neck. Many entire bottles in the original 35 are smaller. The new rule checks neighboring necks and shoulders against a common base or bounded label bands. Shoulders alone also matched posts and people. In 2964 three bottles pass and a fourth remains missing. The crowded shelves in 94984 and 95185 remain unresolved.

Only 21 of 623 cars in previously unnamed photos had even a loosely aligned starting proposal from the earlier road contact search. Paired tire rings support a sloping axle, with both road contacts and glazing checked independently. Looser limits introduced feet, trains and a bus. With the adopted settings a brightness increase still replaces one car with a bus. Overall only six of 1,264 cars pass.

The fork starts at its narrow neck. Four aligned tines and a measured handle can be separate children. Two handles intersect the frame. Of 193 annotated forks only three pass. These searches favor resolvable structures and miss small, obscured or atypical objects. Blur is particularly damaging to water and fork detection.

## Direct edit control

This manually written latent bypasses image inference. The boat and hull move 16 units right and eight down while the water stays fixed. Delete the hull's parent field and rerun the edit. Now only the outer boat moves.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "water", "form": "panel", "outline": [0,56,256,56,256,224,0,224]},
    {"role": "boat", "form": "wood",
     "outline": [32,92,96,100,192,92,172,132,68,132]},
    {"role": "hull", "form": "bark", "parent": 1,
     "outline": [45,108,183,108,172,132,68,132]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "boat", move=[16,8]))
```

The automatic edit controls move the boat in 43133, the water in 93773, the middle bottle and neck in 2964, one wheel in 97131 and the fork with all five attached parts in 68300. All unrelated transforms retain their coordinates. These are tests of the programmed hierarchy. The decoder remains schematic. In 18 selected examples the full observer exactly reproduced 12 structural latents and 16 role sets. It added a canopy in 97131 and a wall in 100063.

## Reproduction and costs

Use the [local audit procedure](COVERAGE.md#reproduce-the-audit) with the same image caches. Each added search ran on the full inventory. The integrated run reused unaffected records and re-encoded 51 photos, including earlier bottle and car fits. All 117 sampled records matched fresh inference in three modes. JavaScript validated 7,346 automatic bindings and 33,850 reference bindings separately. One water search over the inventory took about 22 seconds on one CPU worker. All computation was local. No frozen model or paid service was used.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_ripple /tmp/ripple_votes.json
cmp /tmp/ripple_votes.json run/shared_vocab/ripple_votes.json
python3 -B -m shared_vocab.audit_ripple "$out"
python3 -B -m shared_vocab.accuracy "$out" > "$out/accuracy.json"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```
