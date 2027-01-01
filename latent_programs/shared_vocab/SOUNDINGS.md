# Learning where edges belong

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

[Results and control counts](../run/shared_vocab/soundings.json) · [Previous region search](LAGOON.md) · [Per-label rules](LABEL_RULES.md)

## Move the umbrella or just the panel

From `latent_programs`, this manually written scene bypasses the encoder. A movement of the umbrella must propagate to the panel while the bottle stays fixed. Removing the parent field detaches the panel. Editing the panel directly leaves its parent fixed.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "umbrella", "form": "fabric",
         "outline": [20,100,44,68,80,56,120,60,156,80,176,108]},
        {"role": "umbrella_panel", "form": "fabric", "parent": 0,
         "outline": [72,60,80,56,104,60,136,104,52,100]},
        {"role": "bottle", "form": "hide",
         "outline": [192,128,208,128,208,148,220,164,220,216,180,216,180,164,192,148]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "umbrella", move=[24, 8]))
```

The outline is an ordered list of x and y coordinates on the shared 256-unit canvas. The existing material tokens control appearance. A panel that uses the same material as the canopy may blend into it. Its transform can still be inspected. Six edits of automatic scenes test those transforms before and after expansion, including a bottle and its cap, individual panes, and a cat head with eyes and ears. No grid, image patch or vote is saved in the latent.

## Inspect a detector

```sh
python3 -B -m shared_vocab encode photo.jpg automatic --evidence
python3 -B -m shared_vocab.branch_probe photo.jpg baseline --search pooled --balance .25 --limit 1
python3 -B -m shared_vocab.branch_probe photo.jpg experiment --search layout --balance .25 --limit 1
python3 -B -m shared_vocab.branch_probe photo.jpg candidates --search layout --role person --limit 4
```

The last three commands are experiments. The saved decisions trace each path through the 24 trees for the selected label. Each test includes the primitive name, observation, threshold and comparison. The decision paths do not participate in rendering. Labels without a fitted program appear under `unsupported` when requested explicitly.

Both searches pool the earlier [contour](region_primitives.py) and [interrupted edge](bridge_regions.py) proposals. Both use 76 shared measurements. The [layout variant](edge_layout.py) divides each candidate into a four by four grid and measures four unsigned edge directions and relative strength per cell. Integrals of bounded gradient magnitude support all candidates without storing image-specific templates. The added 80 fields make this variant more expensive. The scanner is grayscale. Some independent structural rules in the default encoder also use relative channel contrasts.

## Training and evaluation

The two runs used the same 1,800,238 proposals in 3,200 photos, negatives, hard-negative mining procedure, 24 trees per role, depth limit 10 and seed. The first round chooses random negatives. The second includes the strongest false activations against the automatic training targets, which can differ across banks. Each target is an earlier automatic Cove outline extended to include its children. Its two best candidate boxes with IoU at least 0.50 supply weak positives. A class needs three distinct source photos. Both [pooled](../run/shared_vocab/pooled_rules.json) and [layout](../run/shared_vocab/layout_rules.json) reached 41 benchmark classes. The other 39 lack a fitted program in these two banks. The automatic teacher can overlook an object, assign a false label or count a real object as a negative. These rules learn from those imperfections.

No COCO boxes, masks, review annotations or filenames supplied features or training targets. Both variants evaluated the same 970,822 regions in 1,732 photos outside that fit, using the earlier Harbor split. The project has seen these photos in other experiments. This is a development comparison. The 35 lowest-coverage photos in the separate structural audit are refreshed, so those groups need not coincide.

With the candidate minimum fixed at 0.02, keep at most four spatially distinct guesses per label, then sort by votes divided by the fourth root of its positive training count. The top guess per image has 1,732 opportunities. A match needs the same class, a box and a visible mask with intersection over union of at least 0.50 for the same instance, assigned one to one. Several distinct comparisons follow.

| Input to the trees | Top one | Top one after JSON | Top four, 6,928 guesses |
| --- | ---: | ---: | ---: |
| 76 measurements | 112 | 112 | 169 |
| 76 plus 80 local measurements | 150 | 149 | 208 |
| Same fitted trees with permuted cells | 92 | 92 | 139 |

The permutation uses the same fixed shuffle for every candidate, moving all five fields of a cell together. The rest of the input is unchanged. The result supports sensitivity to arrangement. The two fitted systems share 69 correct top targets at measurement precision. 81 were found only with the grid and 43 only without it. No confidence on a fresh corpus is implied. Without count adjustment the top-one totals were 100 and 124. The new method gains 22 person matches with adjustment, but loses two aircraft and two kites in aggregate. At 150 successes in 1,732 attempts the experimental grid is still far too noisy to label by default. The NumPy runtime reproduced the winning role, location, scores within tolerance, and integer matches on all 1,732 comparison photographs in each arm.

For example, the grid finds a bowl in 3093 and the person in 45374. It calls the pizza in 100199 a dining table and mistakes the airplane in 92153 for a train. The bowl and zebra examples also show how a passing 0.50 match can have an imprecise outline.

For an independent refit use [fit_layout.fit](https://github.com/RPP1011/heuristic-image-generation/blob/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab/fit_layout.py) on one tuple per distinct training image. Supply the grayscale search frame, the earlier automatic latent dictionary and its measurement dictionary in the same coordinate frame. The last two are the `latent.json` and `rules.json` entries of the earlier automatic archive. Provide the requested object names as the second argument. The return value contains both serializable banks. Fitting needs scikit-learn. Applying a saved detector uses the local image primitives and NumPy. The study files include the parallel training driver, role counts, fast evaluation path and the full replay check.

## Where does perception break?

For each target, ask whether any raw rectangle would match both box and visible mask. Next test whether an eligible program exists, casts sufficient votes, survives spatial suppression and ranks among the first guesses. Recompute the best possible one-to-one assignment at every stage. This diagnostic uses rectangles before any outline refinement or rounding, with reference geometry available only to the scorer.

| Surviving targets | Original 35, pooled | Original 35, grid | Low coverage 35, pooled | Low coverage 35, grid |
| --- | ---: | ---: | ---: | ---: |
| Targets | 240 | 240 | 674 | 674 |
| Candidate geometry | 92 | 92 | 184 | 184 |
| Fitted label | 77 | 77 | 144 | 144 |
| Vote threshold | 28 | 30 | 60 | 65 |
| Four per label | 16 | 14 | 8 | 12 |
| Top four overall | 4 | 6 | 2 | 4 |
| First overall | 2 | 5 | 0 | 1 |

On the low-coverage set, no current rectangle fits 490 objects. Even with suitable geometry, 40 further matches lack a fitted label and 79 fall below the voting threshold. Of the 65 remaining, only 12 survive the four-per-role filter. These losses justify testing both better region construction and better suppression. The automatic scene encoder has other independent rules and can return many more objects.

## What changed in automatic scenes?

* [Capped rows](neck_row_shape.py) measure aligned closures, the widening into each body, boundaries and a shared lower edge. Continuity below the shoulder rejects train windows. An overlapping vertical repeat of the whole row is evidence of surface texture. Three bottles and their separate caps in 56647 survive reflection, dimming and blur. Each bottle passes the joint test. We still lack a second natural positive group. The bar in 91911 remains unresolved.
* [Canopies](canopy_ribs_shape.py) use chromatic flanks, an arch, a tilted hem and five cuts across the central panel. The accepted taper must span at least four sampling intervals. One umbrella in 36547 passes both tests. Another in 72906 passes only by mask. Both survive reflection, dimming and blur. The patterned umbrellas in 95612 remain missed.
* [Competing parts](part_conflicts.py) reject a person hidden inside a detailed foreground shape only when its apparent head also coincides with a repeated cabin aperture or an animal head supported by paired ears and eyes. This removes two false people. Overlap with a seat, bed or boat provides no such evidence.
* [Glazing](dim_room_shape.py) removes later anonymous panels that hide the same measured window panes. It checks containment, repeated edges and intervening objects. In 12 photos, 35 of 36 existing panes now own over half their area after integer replay, up from eight. The lower pane in 64463 still owns only 8%. This tests pixel ownership, not the identity or correct outline of each window. The hangar in 96630 is ambiguous.

The first broad scan confused wallpaper in 45374 with three bottles and a vertical drink can in 91852 with part of an umbrella. Those two reserved examples informed the overlapping-repeat and minimum-taper safeguards. Their outcomes are development evidence. The original unfiltered proposals remain in the study files. A separate signed continuation test rejected synthetic crossings but failed when contrast reversed, so it is excluded.

## Full audit

The structural rules changed 17 records, gained four joint matches and lost none. All four gains came from the low-coverage 35. The original 35 retain 47 of 240. Across 4,932 photographs the default encoder now labels 3,358 photos, with 11,922 named pieces across 189 roles. There are 3,392 individual benchmark predictions, 1,974 joint matches out of 33,078 targets (5.97% recall, 58.20% precision), and 1,960 after rounding to the editable JSON. 1,574 photos still lack named pieces. Of 31,104 missed targets, 6,488 belong to categories with no detections anywhere and 19,589 belong to categories never proposed in the corresponding photograph. Counts alone limit recall.

Only 89 of 441 supplemental regions have a visible match, 88 after rounding. An outline without visibility matches 96. All 331 crowd records remain separate. Only five groups have at least half their area covered, with 108 uncertain reviews and 14 mismatches. Manual review outcomes never add automatic detections.

The full scorer reuses earlier automatic records before the new pass and rechecks every changed scene, both focus sets and 44138 directly from the images. All 82 unique cases agree in three benchmark modes. JavaScript validates the automatic latents for all 4,932 photos. Separately, the live observer reproduced nine of twelve example latents exactly, eleven sets of named geometry and all twelve sets of matched targets. In 92840 outlines shift slightly and anonymous panels differ. Scenes 91852 and 95612 have differences outside the named pieces. The live and benchmark paths remain distinct.
