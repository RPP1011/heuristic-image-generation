# Standing figures and small objects

[Measurements](../run/shared_vocab/march.json) · [Previous run](HINGE.md) · [Audit protocol](COVERAGE.md)

## What the encoder finds

The automatic structural encoder now matches 1,200 of 33,078 individual objects in the same 4,932 development photographs. A correct prediction must match the same object in two independent one-to-one assignments. Both use the same class and at least 0.50 intersection over union. The first compares boxes and the second compares visible masks. Every score below uses only predicted objects. Reviewed regions, oracle latents and group members give no individual credit.

| Test | Earlier matches | Current matches | Recall | Precision across 2,249 predictions | Hits after integer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,321 | 1,438 | 4.35% | 63.94% | 1,430 |
| Visible mask | 1,186 | 1,293 | 3.91% | 57.49% | 1,289 |
| Both | 1,100 | 1,200 | 3.63% | 53.36% | 1,195 |

Integer replay measures what reaches the decoder after rounding to the 256-unit scene. It loses 15 matched instances and gains 10. Only 908 photographs have any joint hit. On 73 photographs every annotated individual matches with no extra individual predictions. These photos can still have missing parts or unnamed background areas. The audit found 2,565 photos with no visible name at all, containing 14,797 annotated objects. This is 71 fewer blank photos than before.

The original 35 photographs still have 49 predictions, 42 box matches, 39 mask matches and 38 joint matches out of 240 objects. The 441 supplemental regions still have 39 direct matches, 368 missing roles, 21 unmatched outlines and 13 parent mismatches. Three proposals for 331 crowd groups yield one passing box and zero passing masks. The independent 24-photo omissions audit stays at seven matches in 239 regions.

The largest bottleneck is proposing the right kind of object. Of 31,878 misses, 7,855 belong to the 39 categories with zero predictions anywhere. Another 20,333 lack a prediction of the correct class in that photograph, 3,633 fail placement or count, and 57 have only experimental proposals. All splits have been used for diagnosis and rule design. Generalization to new images remains unmeasured.

## What changes in the latent

Each suitcase is a single parent with a handle and two rails. These remain editable, as do individual heads on measured bodies. Here is a shorter control with only the handle attached. The fixture bypasses perception. Moving the suitcase shifts the handle with it. Remove the handle's parent field and repeat the edit to leave the handle fixed.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "sky", "form": "panel", "outline": [0,0,256,0,256,90,0,90]},
    {"role": "suitcase", "form": "navy", "outline": [80,130,162,130,162,221,80,221]},
    {"role": "suitcase_handle", "form": "metal", "parent": 1,
     "outline": [104,82,138,82,138,89,104,89]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "suitcase", move=[16,8]))
```

Five tests move a person in 97023, one head in 99348, a suitcase in 91234, a doughnut in 100435 and a bottle in 94984. Each compares group transforms before and after the edit, including every stationary sibling. The rendered output is coarse shape geometry. No source patches, pixel masks or photographic textures are stored in these scene descriptions.

## How the rules were developed

### People

A strong upright edge often belongs to a post or doorway. The initial scan proposes up to 15 possible footprints per 160-pixel grayscale frame, sharing the pedestrian search with the existing rules. At a minimum vote of 4.35 this yields 12,513 candidate windows. The second test looks for a head at the right scale, lateral boundaries changing shape along the torso and legs, and the end of those boundaries near the feet.

Two rounds of visual review produced 920 decisions in 531 development and reserved images, excluding the original 35. There are 179 positives and 741 negatives. Ambiguous candidates were skipped. Each offline mark gives a photo identifier, approximate footprint, height and binary decision. Only the fitting script reads these marks. Neither identifiers nor reference annotations are features.

The scoring function has nine initial measurements, 374 pooled outline comparisons and 1,350 directional comparisons between left and right. A regularized linear fit and 192 weighted threshold checks share a 30,357-byte JSON table. These are fitted coefficients on handcrafted measurements. The detector uses neither a pretrained network nor a lookup of the training photos. A score of 1.55 admits a candidate. For large candidates with two uninterrupted vertical sides, the local head evidence must also support a person.

A dynamic program follows each side through nine levels. Its costs favor supported edges while penalizing sudden changes in position and width. A drop in edge contrast estimates the foot position. Two sustained opposing inner edges can split the legs. Otherwise the torso and legs share one polygon with at most six points per side. A separate head follows its parent.

A head-only duplicate check left two outlines competing for the same person in 93620 and 101088. The box and mask assignments picked different predictions. The final check compares the full extents of overlapping families when at least one is a new standing outline. It keeps the taller family when box overlap reaches 0.45 and the head offsets are below 75% of the narrower body's width and 25% of the shorter body's height. This removed four repeated claims, restored both lost matches, and added another in 25896. Aligned people at different depths remain a risk.

For the isolated rule there were 410 candidates on 325 photographs before merging. Repeating the entire scan with 10% increased intensity, horizontal reflection and slight blur recovered 385, 272 and 235 original centers respectively. The one-to-one control allows an error of 35% of the estimated head width and a width ratio of 0.6 to 1.5. Repeatability does not establish correctness. The rule still mistakes an elephant and its reflection in 94502 for a person.

After merging, the standing rule supplies 176 predictions on 146 photos. Of its 89 joint hits, two replace earlier matches and 87 are new. Among 108 predictions outside the pool available for fitting, 55 match. This subset still informed development. In the entire inventory 809 of 9,181 people pass both tests.

### Head locations

Three reviewers each saw 16 unmarked photographs with coordinate rulers. The 48 photos were selected from promising proposals and include two deliberately included examples, 97023 and 99348. Reviewers recorded 230 estimated centers and widths. The same center and scale tolerances as the perturbation check yield 50 matches out of 89 predictions, up from 29 out of 35. Head recall increased from 12.6% to 21.7% while precision fell from 82.9% to 56.2%. Fifteen of 34 multi-head photos have at least two correct centers, up from eight. Outside the new fit photographs the count rose from 21 to 35 of 171. These marks are approximate, especially for distant crowds. A passing person mask says nothing definitive about head localization or facial identity.

### Objects

* A suitcase needs parallel rails, visible background between the rails, a grip, and a wider shell. A repeated rail pitch suggests a fence or slatted panel. All five predictions match out of 245 targets. Reflection and brightness changes retain all five. Blur retains three. The rule misses open cases and luggage without a raised handle, including the original two cases.
* A doughnut needs an opening, a surrounding ridge, an outer descent, and a separate nearby ring at similar scale. The polygon preserves an opening, and the front ring owns the overlap. Seven of 316 objects pass, three in 16246 and four in 100435. These seven persist under all three controls. All 13 in 61488 are still missed.
* Two narrow necks widening separately above one ledge support a bottle pair in 94984. Both masks and one box pass. This photograph contains 47 annotated objects. The rule fires in just this photo under all four conditions. Its transfer to a different kitchen has yet to be shown.

All 1,100 earlier joint matches survived. Only 37 of the 71 newly named photographs gained a correct individual detection. The other 34 need further review.

## Reproduction and limits

Run from `latent_programs/` with the local image cache for fitting. The packaged runtime includes the table for use without the training data.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_march /tmp/standing.json
cmp /tmp/standing.json run/shared_vocab/march_votes.json
python3 -B -m unittest shared_vocab.test_march_shape shared_vocab.test_shelf_shape shared_vocab.test_baggage_shape shared_vocab.test_ring_shape
python3 -B -m shared_vocab.accuracy /path/to/extracted/evidence
```

The audit reuses unchanged earlier measurements. We swept the four new proposal routes across all 4,932 photographs, ran integrated inference on 339 potentially affected frames and repeated the four changes from the overlap test. The final replay samples active and inactive frames plus the original 35, low-coverage scenes, the head review and specific regression cases. The evidence bundle includes the full error ledger, one record per photo, with reference identities used for scoring only.

The full observer can also introduce contextual pieces. In 18 inspected examples the complete latent is identical in 11. The observer adds a canopy in 91234 and 94350 and a wall in 100435. Four more differ without changing role sets. The main scores here describe the automatic structural audit path. Full observer quality and photorealism are separate questions.
