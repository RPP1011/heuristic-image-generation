# Partial bodies and nested parts

[Measurements](../run/shared_vocab/hinge.json) · [Previous run](SWELL.md) · [Audit protocol](COVERAGE.md)

A freight car can move within a train. Its cargo door follows it while the other doors stay fixed. The same parent index controls a head on a torso and the handle on a knife. The tests below check which geometry moves. A successful edit gives no detection credit.

## Accuracy across 4,932 photographs

Every individual prediction competes for a single same-class reference. Each overlap must reach 0.50. A joint match requires the same prediction and the same reference to be paired in both the box and visible-mask assignments. There are 33,078 non-crowd targets and 2,062 individual predictions. These are development numbers for the automatic structural encoder. We used these photographs repeatedly for design, error analysis and rule selection. Accuracy on new data is unknown.

| Test | Previous hits | Current hits | Recall | Precision | Hits after integer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,291 | 1,321 | 3.99% | 64.06% | 1,314 |
| Visible mask | 1,153 | 1,186 | 3.59% | 57.52% | 1,182 |
| Both | 1,067 | 1,100 | 3.33% | 53.35% | 1,097 |

The 33 new joint hits cover 11 people, 10 knives, nine carrots, two chairs and a clock. All previous joint hits survived. One seated rider in 93430 gained a passing box and lost a passing mask. The edited geometry goes below the knees without capturing the pose. Integer serialization drops 12 joint hits and gains nine. It is the relevant replay for inspecting what reaches the decoder.

Five previously unnamed photographs now have at least one joint hit. In total 2,636 photos still have no visible name and contain 15,560 annotated objects. Only 849 photos have a joint hit, and 73 have every annotated individual correct with no additional individual predictions. Other visible objects and parts may still be missing in those 73. Of 31,978 missed targets, 8,416 belong to the 41 classes with no predictions anywhere. Another 20,277 lack a same-class candidate in that image, 3,219 fail localization or count and 66 have only an experimental proposal. Across 331 crowd groups the three group proposals yield one box and zero mask matches.

On the original 35 photographs, 49 predictions yield 42 box, 39 mask and 38 joint matches out of 240 objects, unchanged. The separate 441-region review improves from 32 to 39 direct matches. Four new matches are chair spindles in 23163 and three are freight cars in 36768. The door in 36768 overlaps its review region by 0.9091. The review expects a direct child of the train. The encoder places it on the freight car, so this counts as a parent mismatch. There are 368 missing roles, 21 unmatched outlines and 13 parent mismatches. Another audit on 24 photographs has seven matches out of 239. No manual region, crowd member or reference latent supplies an automatic label.

## Reading and editing the latent

This hand-written control bypasses the image encoder. The freight car and cargo door move by 16 units right and eight down. Deleting the door's parent field and repeating the edit leaves the door stationary. The train stays fixed in both versions.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "train", "form": "metal", "outline": [18,60,230,88,230,154,18,196]},
    {"role": "freight_car", "form": "navy", "parent": 0,
     "outline": [50,66,145,79,145,170,50,189]},
    {"role": "cargo_door", "form": "metal", "parent": 1,
     "outline": [84,86,112,90,112,158,84,164]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "freight car", move=[16,8]))
```

We checked every transform on five inferred scenes. In 36768 the center car moves with its door and the neighboring cars stay fixed. In 23163 one inner spindle moves while four others stay put. In 88272 the handle follows the knife. In 92059 moving the right carrot leaves five others and the knife in place. In 65616 moving one person moves that head alone among the two detected heads. The decoded scenes show coarse shapes. The chair still lacks the cat behind its spindles, and the pizza, plate and fork in 88272 remain missing.

## Diagnosing person errors

The previous run produced 1,565 people with 711 joint matches. Of the 854 failed predictions, 51 had no attached head and 292 head centers fell outside all individual person masks. For the remaining 511, we checked the best overlapping person containing the head center. The measured outline ended more than half a head width too high in 228 cases and too low in 164. This review uses annotations after inference. Selecting the best of several fixed body lengths and widths with access to these references lifted the isolated count from 374 to 489 among 709 ten-vertex torsos without legs. That is a diagnostic of recoverable shape errors only.

For [body continuation](hem_shape.py), we marked the lowest visible point below 243 head centers in 185 development photographs. Thirty were uncertain. The [fit](measure_hem.py) uses 213 measurements, each in units of the measured head width. It learns 120 weighted integer comparisons of band structure, opposing edges, gradients and horizontal differences at quarter-width intervals. The 5,246-byte parameter file reproduces byte for byte from the marks. These are the only new learned weights. The other rules and the checks below are programmed.

Four folds separated by photograph gave a mean absolute endpoint error of 0.83 widths, compared with 1.35 for a fixed 3.35 and 0.93 for a fixed 4.8, clipped to the frame. On the 30 examples shorter than three widths, error rose to 1.93 against 1.15 for the shorter fixed rule. Unrestricted extension gained 23 and lost 27 isolated joint matches across 198 changes. We discarded it.

The retained rule moves only the bottom two vertices of a ten-vertex torso ending near 3.35 widths. It preserves separately measured legs, requires continued vertical support and checks other heads before extending to at most 5.125 widths. It does not infer the leg pose. On a separate set of 60 candidates in 56 photographs, three reviewers used rulers without seeing the proposed endpoints. The sample favors 40 high-scoring examples and includes 20 other randomly drawn candidates. It is disjoint from the endpoint fit. Reviewers recognized 44 people. Of 23 extensions, 17 moved closer to the marked end and one farther. Five lacked a clearly identified person. Median absolute error on the 18 measurable extensions fell from 1.90 to 0.73 widths. The partial body over the zebra in 91719 shows why extension cannot establish identity.

[Competing outlines](overlap_shape.py) suppress five spurious people where a measured dial coincides with the head, the whole small figure is in a bowl, or the short torso sits on a wheel axle. Merely overlapping a display, another person or a wheel is insufficient. Removing one such conflict restores visible clock coverage in 65329. In total the current run matches 722 of 9,181 people with 1,560 predictions.

## Perturbations and limits

Each isolated search was evaluated across the full inventory. Perturbations use a 160-pixel long edge, horizontal reflection, a 3 by 3 Gaussian with standard deviation 0.65, or a 10 percent intensity gain. Counts can hide substitutions. The body row holds earlier head, torso and leg proposals fixed, mirroring their coordinates under reflection. It measures the continuation stage alone, before resolving conflicts.

| Proposed geometry | Original | Reflected | Blurred | Brighter |
| --- | ---: | ---: | ---: | ---: |
| Freight cars | 5 | 5 | 3 | 4 |
| Cargo doors | 3 | 3 | 2 | 3 |
| Chairs with converging uprights | 3 | 2 | 2 | 3 |
| Knives | 10 | 10 | 9 | 10 |
| Carrots | 9 | 9 | 8 | 10 |
| Body extensions | 62 | 64 | 61 | 64 |

[Freight parts](freight_shape.py) use measured gaps and supported openings. Removing an opening removes its door. Two partial car estimates in 93236 and 100918 lack independent review. [Chair backs](seat_profile.py) fit inclined supports under a common rail. The slender ones are named spindles. The more complete backrest in 23163 replaces overlapping slats, yet the visible chair mask still fails. Across the inventory only 12 of 1,473 chairs pass both tests.

[Knives](blade_shape.py) follow either a hanging rack or a supported handle and tapered blade. Ten of 448 match across four photos. Only two handles are separately editable. [Carrots](root_shape.py) require neighboring tapered shapes with surface relief. Flat painted sectors, parallel strips and missing members are negative controls. The nine hits out of 456 occur in only two photos, 92059 and 26611. All nine pass, yet the arrangement covers only two of 93 carrot photos. Blur loses all three instances in 26611 and introduces additional proposals elsewhere in the first scene.

## Photograph borders and the full observer

In the default [observer](https://github.com/RPP1011/heuristic-image-generation/blob/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab/observe.py), a nearly constant outer margin can cause the silhouette matcher to mistake a whole photograph for one large object. In 95185, the earlier observer accepted a red panda head at 0.8852 and never ran the chair search. The same photo sent directly through the structural path had a chair. We now check for a nearly rectangular foreground reaching the margins, occupying at least three corners and containing edges distributed across at least eight of the sixteen interior tiles. The scene stays in its original coordinates.

Of 4,932 photographs checked, 159 had a plain border and a nonempty foreground. We compared the old and new paths on the 76 that pass the new check. The old path returned names in 60, including 31 red panda labels, 15 TVs and seven ovens. The new path returns names in 21, with zero red pandas and 55 unnamed photographs. This mostly replaces false guesses with abstentions. In 59868 the oven, window and door now appear. In 95185 the chair and nine spindle estimates appear, though both chairs in the photograph share overlapping lines. A cat in 50794 has individually located facial parts but the body includes much of the background. The tray beside a train-shaped cake in 12681 receives a false chair outline, and the child in 32513 remains missing. The preliminary rule also rejected one real catalog head. Requiring corner support preserves the original path on all 196 catalog views.

The fixed structural audit bypasses the catalog decision. The observer can also use different source resolution for scene surfaces. Across the 18 illustrated examples, nine observer latents equal the audited latent byte for byte after canonical serialization, and 13 agree on the set of named structural roles. The observer adds canopy in five, plus plant and branch in one of those. No extra credit is given to the catalog or to rerouting in the structural benchmark.

## Reproduce the checks

Use the image caches and audit procedure described in [COVERAGE.md](COVERAGE.md#reproduce-the-audit). From `latent_programs/`, the following checks reproduce the body parameters and the accuracy report. The packaged unit tests run without training data and skip local photographs when absent.

```sh
python3 -B -m shared_vocab.measure_hem /tmp/body-votes.json
cmp /tmp/body-votes.json run/shared_vocab/hem_votes.json
python3 -B -m unittest shared_vocab.test_framed shared_vocab.test_hem_shape shared_vocab.test_root_shape shared_vocab.test_freight_shape shared_vocab.test_blade_shape shared_vocab.test_seat_profile
python3 -B -m shared_vocab.accuracy "$AUDIT"
```

The integrated run re-encoded 90 potentially affected photographs and reused the previous records for unchanged scenes. A fresh independent pass on 179 photographs reproduced all three modes of the structural audit for every one. The JavaScript compiler accepted all 7,807 automatic bindings and, separately, the 33,850 supplied reference bindings. All inference, fitting and scoring ran on local CPUs without a frozen model or paid service.
