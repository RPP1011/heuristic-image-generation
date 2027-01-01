# Standing groups, sports balls, spoons and room details

[Results](../run/shared_vocab/commons.json) · [Previous audit](MARKET.md) · [Scoring protocol](COVERAGE.md)

## Move one player without moving the ball

This manual example bypasses the encoder. The head references the first piece. Moving the person 24 units right and eight down should move the head by the same amount, leaving the ball fixed. Removing the parent binding should leave the head behind. The coordinates are on a 256-unit grid and translations use multiples of four.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"form": "fabric", "role": "person", "outline": [32,80,68,80,64,150,36,150]},
        {"form": "skin", "role": "person_head", "parent": 0, "outline": [40,60,60,60,64,72,56,82,44,82,36,72]},
        {"form": "paper", "role": "sports_ball", "outline": [150,68,160,68,166,74,166,84,160,90,150,90,144,84,144,74]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "person", move=[24, 8]))
```

Six edits of inferred scenes check the transforms of a player, one member of a pair, a ball, a spoon, a curtain and a shelf. Other pieces stay fixed. The shelf is independent of the books above it. The encoder has yet to infer a support relation between them. The edits test bindings and geometry. The decoder still draws simple flat shapes.

## Detection accuracy

We recomputed one-to-one assignments on all 4,932 local photos against 33,078 non-crowd COCO objects. A joint hit requires one automatic detection of the correct class to match the same individual with at least 0.50 IoU for both its bounding box and its visible mask. There are 3,150 scored detections. Corrected scenes, exploratory proposals, manual annotations, extra room details and crowd overlap receive no credit.

| Test | Previous hits | New hits | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Box | 2,006 | 2,044 | 6.18% | 64.89% |
| Visible mask | 1,838 | 1,876 | 5.67% | 59.56% |
| Both on one object | 1,712 | 1,749 | 5.29% | 55.52% |
| Both after integer JSON replay | 1,700 | 1,736 | 5.25% | 55.11% |

There were 37 new joint matches and no lost matches. Integer replay gained 36 against the previous replay. Within this run, rounding lost 26 matches and gained 13. At least one object matched in 1,230 photos. All individual targets matched in 102 photos, of which 96 had no extra scored predictions. Even these may lack unannotated parts or backgrounds. There were 1,672 photos without a visible name.

People accounted for 1,050 of 9,181 targets in that class. In the 1,466 photos containing multiple people, 945 had zero correct people, 307 had one and 214 had multiple. Only 47 matched all people. Head pieces are editable geometry. The count of heads does not measure face recognition. Across the other 79 classes, 699 of 23,897 objects matched.

## What changed

| Added to previous measurements | New predictions | Joint gains | Joint losses |
| --- | ---: | ---: | ---: |
| Upright people including play context | 41 | 26 | 0 |
| Sports balls | 7 | 7 | 0 |
| Spoons | 4 | 4 | 0 |
| Room details | 0 scored | 0 | 0 |
| Balls and spoons in the earlier layer order | 11 | 8 | 0 |
| Balls and spoons above coarse surfaces | 11 | 11 | 0 |
| Combined | 52 | 37 | 0 |

* [Upright groups](stroll_shape.py) use a shared linear gradient template, followed by local head, flank and stance checks. The search scans up to 13 scales and examines up to six distinct windows beyond earlier claims. It rejects very large candidates. Compatible nearby silhouettes or a small ball near a strong candidate provide context. The people-only comparison retains the ball measurement for context. In 69196 two of 13 people match. In 88507 two snowy trees pass and the skier fails. In 94194 small shapes on a table pass and both real people fail. A rider and a reflection in 30668 produce extra proposals.
* [Sports balls](ball_shape.py) require a small isolated disc, a consistent rim measured along 24 rays, a lit hemisphere and a yellow-green surface. This narrow detector matches seven of 180 balls. It misses all 13 instances in 90169. In 95533 the coarse figure obscures the ball unless its measured disc is drawn last. The person still fails.
* [Spoons](ladle_shape.py) use a width profile through the broad end, neck and handle. The initial search gave nine candidates. After inspecting errors we required evidence of a closed end and rejected thin points and irregular shafts. Four of 248 spoons match, all on development photos. No spoon survives on the reserved set. The spoon near a mouth in 90516 and all nine spoons in 101456 are missed.
* [Room details](fixture_shape.py) use paired picture frames, repeated tilted slats, shelf edges with upright spines and profiles through measured window openings. The 21 new pieces span 12 photos. Of 441 supplemental regions, 64 now match their reviewed footprint and parent, up from 52. The 12 gains are two picture frames, three curtains, two sets of blinds, one window divider, a sill, a bookcase and two shelves in five original photos. There are 341 absent roles, 23 failed localizations and 13 parent mismatches. Unreviewed details have unknown precision.

## Outline versus visibility

Before changing [layer order](visible_shapes.py), we replayed the same measured geometry and counted the pixels left visible by later pieces. A near-identical anonymous panel hid 447 of 475 picture-frame pixels in 3823. Coarse panels through the same window hid parts of four dividers. Moving only unattached panels behind a matching frame or divider changed five scenes. The frame now exposes 475 pixels. Four dividers went from 114, 16, 103 and 7 visible pixels to 198, 142, 173 and 148, respectively, before rounding. These recovered pixels do not add COCO matches. In 64463 a named bed still hides the entire sill. Its depth remains unresolved.

We also reran the same one-to-one supplemental assignment using each piece's remaining visible pixels after subtracting later layers. These counts require the requested parent and are separate from COCO. The outline score alone overstates what is visible.

| Version | Measured outline | Visible area | Integer outline | Integer visible area |
| --- | ---: | ---: | ---: | ---: |
| Previous | 52 | 48 | 51 | 48 |
| New details before layer fix | 64 | 56 | 62 | 55 |
| New details after layer fix | 64 | 58 | 62 | 57 |

Every column has 441 target regions. Whole surfaces often have overlapping parts, so a visible fragment may fail to match a review of the full extent.

The separate review of 331 crowd regions has 209 clear groups, 108 uncertain groups and 14 mismatches. Automatic predictions overlap 84 groups and cover half the region in four. This is an overlap diagnostic only.

## Training, splits and limitations

The first 35 photos stay at 42 of 240. The next 35 are the lowest-coverage photos in the previous queue outside the original set. They went from zero to four matches among 799 targets, all in two photos. The remaining sorted IDs were shuffled with Python seed 802341. The first 3,200 gained 22 matches. The remaining 1,662 gained 11 to reach 558 of 11,065. The original historical splits are also preserved.

The whole-body template is the previous local experiment with 1,080 weights and a bias. It used 3,534 augmented positive windows from earlier manual body marks among 20,974 training samples after negative mining. Inference consumes image arrays and previously inferred geometry. Photo IDs select files and evaluation groups. No source annotations, stored masks, filenames or external pretrained models enter the detection rules.

Of the 331 photos used for the earlier body fit, one is now in the priority set, 221 are in development and 109 are in the reserved set. The new standing rule gains ten of 12 proposals on these photos and 16 of 29 elsewhere. Excluding just that overlap leaves 1,553 reserved photos where the full system went from 457 to 463 of 9,912. Earlier experiments have used this collection and we examined errors while revising rules. All numbers here are development measurements.

A separate proposal-ranking experiment used visual reviews of candidate windows and five folds grouped by photograph. Among the top 130 development proposals, combining that ranking with the earlier score improved individual candidate matches from 30 to 36. The gain was small and many rejected shapes still ranked highly. We left that ranking out of the encoder.

There are 31,329 missed individuals and 1,401 unmatched predictions. Of the misses, 6,880 belong to 35 classes without any proposal across the inventory, 19,681 have no proposal of the right class in that photo, 3,733 exceed the count proposed there, and 1,035 remain after those limits. Perfect placement with the same classes and counts could match at most 2,784 objects.

## Reproduction

From `latent_programs/`, run the controls and package the runtime.

```sh
python3 -m unittest shared_vocab.test_{coverage,scene_checks,panel_order,ball_shape,fixture_shape,ladle_shape,stroll_shape,visible_shapes}
python3 -m shared_vocab.release runtime.zip
```

The audit reuses earlier measurements and runs the new image passes over all photos. The first 2,000 frames are reduced. Another 2,932 also have native images. A fresh body search took about 255 seconds on three local CPU workers and reproduced the cached proposals exactly. The scripts in the evidence archive require the historical checkout and local measurement caches. The separate runtime supports inference and editing without those datasets. No paid services were used.

Fresh integrated inference matched the cached scenes in three modes for all 109 checked photos, covering every changed case, both priority sets and 44138. The JavaScript compiler accepted all 4,932 automatic scenes. We compiled 4,932 corrected scenes separately as controls. In 13 selected live encoder checks all selected outlines, parent geometry and scored object identities agreed with the audit after integer replay. Twelve complete latents were identical. In 92339 the other pieces differed. The full-dataset result measures the structural audit pipeline. The 13 live checks cannot establish the live encoder's accuracy across all images.
