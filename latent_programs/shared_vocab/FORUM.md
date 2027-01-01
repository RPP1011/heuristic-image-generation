# People, fruit, playing surfaces and lights

[Results](../run/shared_vocab/forum.json) · [Previous audit](ARCADE.md) · [Scoring protocol](COVERAGE.md)

## Move one person without moving the fruit

A head stores the index of the body it belongs to. The person and orange have independent root transforms. The following scene is written by hand and bypasses perception. Moving the person 24 units right and 8 down must move the head by the same amount and leave the fruit in place. Removing the parent field must leave the head behind. Coordinates are integers on the 256-unit scene grid.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"form": "fabric", "role": "person", "outline": [52,80,80,80,82,160,50,160]},
        {"form": "skin", "role": "person_head", "parent": 0, "outline": [57,60,75,60,75,80,57,80]},
        {"form": "gold", "role": "orange", "outline": [140,100,156,88,172,100,156,114]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "person", move=[24, 8]))
```

The six measured edits cover a grass band, one of four lamps, a fruit in a pile, a fruit in a cart, a pedestrian and a child. Both people move with their attached heads. The other edits affect a single piece each. These checks compare expanded transforms. Moving a visible outline can expose something behind it. The tests establish edit behavior only.

## What the detector gets right

The [structural audit](coverage_study.py) uses one-to-one assignments. A joint hit requires the same prediction to match the same non-crowd instance by category, bounding box and visible mask. Both intersections over union must reach 0.50. The automatic scenes contain 3,068 scored predictions across 4,932 photos. Each of the 33,078 target objects counts once. Parts, crowds, manual edits and corrected reference scenes are separate.

| Measurement | Previous | Current | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Box | 1,920 | 1,974 | 5.97% | 64.34% |
| Visible mask | 1,753 | 1,804 | 5.45% | 58.80% |
| Both on one object | 1,632 | 1,680 | 5.08% | 54.76% |
| Both after integer JSON replay | 1,622 | 1,668 | 5.04% | 54.37% |

The update changes 92 photos. It adds 29 joint person matches from 63 proposals and 19 joint orange matches from 26 proposals. No previous joint match disappears at either precision. Converting the new run to integers loses 25 matches and gains 13. Of 4,932 images, 1,196 have a joint match, 91 match every annotated individual with no extra scored predictions and 1,691 lack any visible name. COCO excludes many parts and backgrounds, so even a perfect result on one row cannot certify a complete scene.

| Photo group | Photos | Targets | Previous joint | Current joint |
| --- | ---: | ---: | ---: | ---: |
| Original | 35 | 240 | 42 | 42 |
| Lowest coverage in the previous queue, excluding originals | 35 | 837 | 0 | 9 |
| Other development photos | 3,200 | 20,875 | 1,058 | 1,091 |
| Reserved this round | 1,662 | 11,126 | 532 | 538 |

The priority gains come from seven fruit in 29154 and one person each in 88720 and 95123. Thirty-two of these 35 photos still have no joint hit. The 4,862 remaining IDs were shuffled with seed 444102. Earlier work used this collection. After the first trial we inspected failures, revised the light and occlusion checks, and withheld an experimental cup rule. Treat all results as development measurements. The reserved partition gained six matches among 19 new predictions. The citrus detector fired in five development images and no reserved images. It needs independent transfer evidence.

The [count audit](audit_counts.py) separates the 31,398 misses by the first obstacle. Predictions cover 43 of 80 classes. Classes absent across the entire inventory account for 7,308 misses. Another 19,379 objects have no prediction of their class in their image. Insufficient counts explain 3,680, and placement or assignment accounts for 1,031. Holding predicted names and counts fixed, perfectly positioning every possible match would reach only 2,711 objects (8.20%). There are 1,388 unmatched predictions including duplicates and unannotated objects.

## Which measurements changed

* [People](figure_shape.py) reuse the existing multiscale search, retaining up to 14 local peaks per image down to a score of 1.95. The earlier pass still uses 3.65. The second pass checks paired flanks and edge directions in head units. For the body vote, it holds two crown scores at 4.4 and 4.55, measuring torso evidence, height and lateral shift under the same condition. The actual crown and relative scores remain separate features. True unmodified measurements determine the final outline. Existing heads can support a neighbor. New siblings cannot recursively confirm each other. An occlusion check rejects a new person if both trunk and head would be more than half covered. This removed four predictions with no loss of joint matches.
* [Citrus](herd2_shape.py) requires repeated curved boundaries, agreement in surface shading and local scale, and warm color support. The color prior limits generality. An angular check rejected all 15 synthetic square groups and retained 13 of 15 simulated spherical groups. On the five successful photos reflection kept 19 gains. A 10% brightness increase or mild blur left 13. In the cart, some vegetables still get incorrect canopy labels.
* [Surfaces and lights](habitat_shape.py) tests long contacts between contrasting materials, interruptions or returning seams, and texture on both sides. In 54163 that recovers three playing surfaces. In 90311 it confuses a tennis court with a baseball field. The fixture rule needs aligned narrow housings with individual brightness lobes underneath. In 55398 it measures the wall and four lights. Their attachments to wall versus ceiling remain unknown, so the lights are separate roots. The two rules use 29 photos in total. The eight new supplemental matches are confined to two images.

In the original 441-region review, 52 now match, 354 lack a role, 22 fail localization and 13 have an incorrect parent. Other omission checks remain at 12/239 and 17/58. Among 331 separately reviewed crowds, 83 have some same-class area and three reach half coverage. The remaining ambiguity includes 108 uncertain reviews and 14 mismatches. No crowd was converted into individual hits.

## How the body checks are fitted

The [fitting script](measure_figure.py) reads 2,380 development photos, independent head checks and rough torso marks. Manual head checks have priority. Ambiguous marks and near misses are skipped. A distant unmarked region has weight 0.105 because it may contain an overlooked person. The sample contains 31,055 weighted examples including 572 positives. The [trainer](measure_near.py) fits 120 trees of at most six leaves on 355 measurements. The inference artifact is [27.2 KiB of thresholds and votes](../run/shared_vocab/figure_votes.json). This is locally supervised heuristic learning. The thresholds for accepting and grouping proposals were programmed. No photos, review boxes, filenames, external networks or COCO targets are consulted by the voting code.

Run these commands from `latent_programs` with the local image shards and scikit-learn to reproduce the fitted checks. The fitting roster only selects training examples. It has no role in inference.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m shared_vocab.measure_figure /tmp/figure_votes.json --jobs 2
cmp /tmp/figure_votes.json run/shared_vocab/figure_votes.json
python3 -m unittest shared_vocab.test_figure_shape shared_vocab.test_herd2_shape shared_vocab.test_habitat_shape shared_vocab.test_crate_shape
```

Both live and audit paths use [the same extra rules](scene_checks.py). Live encoding includes additional earlier proposals and a different coordinate conversion. In 12 examples seven entire JSON records agree and ten agree on the selected roles, outlines and parent roles. In 95123 some person vertices differ by a unit. In 100311 the live encoder adds a person. The scores here describe the structural audit. A full live-path score remains unmeasured.

## Independent visual review

Two agents independently reviewed 105 shuffled candidate regions before seeing scores. Of 54 initial joint hits, 33 were clear to both reviewers, nine were partial, nine were uncertain and three were rejected. The three rejected matches are a person on a TV in 87518 and reflections in 46950 and 98641. The latent lacks the links needed to distinguish depictions and reflections from physical people. The reviewers also accepted an umpire in 88210 whose outline fails the joint test. No vote alters the score.

The [cup experiment](cutlery_shape.py) gained six matches from 12 proposals. Both reviewers rejected six, including bathroom fixtures. It remains outside the default pass.

## What went wrong with the dense displays

A separate [packing experiment](crate_shape.py) uses local spacing to estimate apparent size. Each peak needs radial troughs, compatible neighbors and repeated curved flanks. Before checking edge directions, it found 14 and 101 candidates in fruit displays, plus 13 on the cheek of an elephant. In the latter image, wrinkles produced strong repeated bright ridges. Doubling gradient angles makes both sides of a ridge point along the same axis. The magnitude of their weighted average is 0 for evenly distributed directions and 1 for parallel edges. Average this quantity over the proposed fruits and reject a group above 0.5.

Another scan of all 4,932 images kept exactly the two displays and rejected the elephant. Scores were 0.27, 0.20 and 0.66 respectively. Horizontal reflection preserved the revised counts. A 10% brightness increase lost the first display and reduced the second from 101 to 90. This rule has seen all three examples during diagnosis. It stays experimental and receives no credit.

In 87450, the 96-piece budget allows 94 orange pieces beside two earlier pieces. Moving `piece_5` by [0, -52] changes only its transform, leaving the other 95 fixed. The single individual reference for the pile cannot verify the visible fruit one by one. In 97890 the 14 pieces give one additional joint match. More testing is needed on distinct materials, lighting and real fruit outside these two photos.
