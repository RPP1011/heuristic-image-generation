# Follow a selection through the scene

The frame-only selector looks for long lines terminating near common corners. The [reviewed example](../run/shared_vocab/44138_guide.json) adds names, depth, physical outlines and attachments for one workstation. Two different inputs are supported, the [original 640 × 480 JPEG](https://images.cocodataset.org/train2017/000000044138.jpg) and the existing 160-square padded export. The automatic pass receives neither the guide nor an image ID.

From `latent_programs/`, use fresh output directories.

```sh
python3 -B -m shared_vocab select photo.jpg detected
python3 -B -m shared_vocab select photo.jpg reviewed --guide run/shared_vocab/44138_guide.json
python3 -B -m shared_vocab locate reviewed/latent.json --photo photo.jpg --overlay all.png
python3 -B -m shared_vocab locate reviewed/latent.json laptop --photo photo.jpg --overlay laptop.png
python3 -B -m shared_vocab pixel reviewed/latent.json 83 128
python3 -B -m shared_vocab edit reviewed/latent.json "laptop lid" raised --move -8 -8
python3 -B -m shared_vocab edit reviewed/latent.json laptop moved --move 32 0
```

## Selection rules

The [frame detector](frames.py) groups near-horizontal and near-vertical segments into convex quadrilaterals. Each edge must have at least 57% line support, with 77% average support and evidence for corner endpoints. Overlapping candidates compete so a window within a display is unlikely to displace the outer frame. The search allows perspective skew, caps proposals and ignores surface color once the line segments have been extracted. It can miss partial frames, rotated objects and frames with weak edges. The `select` command runs it directly. The former structural `encode` command tried the room rules below on photographic input with no catalog match. A named result or at least three frames supported by a multi-panel layout can replace the base geometry. Optional surface fits stay out of the object overview when physical outlines exist.

On COCO 44138, both image sizes produced five automatic frames (362 compact JSON bytes). These align with three monitors, the laptop screen and the wall picture. The smaller image's mean intersection over union against the five reviewed outlines is 0.905, using the visible screen including its content. The larger image scores 0.898. The detector sometimes chooses the inner edge or includes a bezel. This example was used to tune the detector. The scores measure agreement on one scene and cannot establish transfer.

The reviewed program has 10 top-level selections and 14 attached parts (2,287 compact JSON bytes). It uses polygons in the original image frame and rounds them to integer scene coordinates. Its roles and geometry are manually supplied. The input check prevents applying these annotations to a different photograph. The plant, person, most cables and room are still unresolved. Some obscured supports and desk edges are estimates.

* Each `structure.pieces` entry defines an outline, a geometric form and optional role, earlier parent index and translation. A role gives a name. Form chooses a fixed preview material. There are no source colors or crops in this code.
* A child follows its parent's transform. Selecting a parent returns its descendants. Moving the laptop translates six pieces. Moving just the lid translates the lid, screen and on-screen picture. Its keyboard and trackpad remain fixed. A parent does not clip a child after an edit.
* Later pieces are closer to the camera. Each source pixel belongs to the nearest projected annotation, with earlier shapes recorded separately. The span lists in `source.json` refer to the unedited input. They estimate membership inside outlines, unlike the local agreement tests in the separate [surface study](SURFACES.md).

## How several fields affect one pixel

The [pixel inspector](pixel.py) traces actual visibility writes and material values on a 256-square output. It does not need the photo or source index. Each of four subpixel samples chooses the nearest opaque surface. Earlier layers are listed as hidden. The visible owner supplies the material, while ancestor transforms determine where the surface projects. The renderer can also evaluate marks, illumination, patterns and cast shadows. Terms add before clipping. Coverage fractions follow geometry. There is no independent mixture weight for a hidden object.

For example, at (83, 128) on the reviewed screen, two samples come from the screen detail and two from the larger screen. Their mean is RGB (127.5, 151.5, 164.5). The encoder summarizes the entire 4 × 4 block with token (12, 14, 16, 71, 8). At that point the codebook adds 32.28 to each channel of the quantized block base. The final rounded color is (131, 147, 164). Coverage weights explain the direct render. The codec couples neighboring pixels, so the fractions cannot be read as independent contributions to the final compressed RGB.

Run `python3 -B -m unittest shared_vocab.test_frames` for the synthetic gradient, nested frame, parent movement, occlusion and pixel accounting checks.

## Whole room and recursive display contents

Use the expanded [room guide](../run/shared_vocab/44138_room.json) for the same photograph. The earlier guide above is kept for the frame comparison and the original pixel example. The room guide replaces the laptop's old world-space rectangle with a local view and adds walls, curtains, chair, plant and the visible portions of the seated person. The geometry and parentage are author decisions. Roles with partial evidence such as the wristband have `uncertain` in the guide and source index. The frame detector alone produces five unnamed panels.

```sh
python3 -B -m shared_vocab select photo.jpg room --guide run/shared_vocab/44138_room.json
python3 -B -m shared_vocab locate room/latent.json person --photo photo.jpg --overlay person.png
python3 -B -m shared_vocab locate room/latent.json watch --photo photo.jpg --overlay band.png
python3 -B -m shared_vocab edit room/latent.json forearm raised --move 0 -12
python3 -B -m shared_vocab edit room/latent.json piece_59.4 inset --move 24 0
python3 -B -m shared_vocab pixel room/latent.json 70 129
python3 -B -m shared_vocab pixel room/latent.json 210 158
python3 -B -m tabby.large room/scene.json large.png --size 768
```

* The room has 60 physical outlines. The watch is attached to the forearm and the forearm to the seated person. Only the visible band has been drawn. The watch face and obscured anatomy cannot be resolved. The remote remains separate. Moving the forearm changes the forearm, hand and watch transforms. Their original evidence stays fixed.
* Wall, window and floor planes assign even ambiguous background pixels to a region. Their union with the objects fills the frame by construction. Use `coverage_without_room_planes` to see what is left outside the object outlines. Neither number measures automatic detection. This manually constructed example is excluded from the automated surface study.
* A screen references a named definition in `structure.views`. Each definition contains boxes in local 0–256 coordinates. Each box has a fixed preview material, an optional role and either a child view or an optional polygon in box coordinates. The [compiler](../../docs/generator/views.mjs) clips to all enclosing boxes, projects through the four screen corners and inserts surfaces in depth order. Later physical objects can occlude the projected details. There is a single visibility pass. No screenshot or intermediate rendered display is stored.
* In this example 51 entries in nine definitions expand into 128 occurrences. The browser controls, sidebar and illustrations are reused. The display artwork and page layout are schematic. No text was read from the image. The projected child footprints are marked unverified, restricted to their host and add no measured area. Each occurrence has a distinct ID and a path to its shared definition. The inspector keeps the original projections after an edit.
* `piece_59.4` addresses the fourth element on the laptop screen. A local move writes an offset in its enclosing view, moves its descendants and keeps other occurrences unchanged. A change to `structure.views.crystal[0].form` reaches three occurrences including two thumbnails. Moving the lid carries the screen and all 50 embedded descendants without changing the keyboard. The [tests](../../tests/views.test.mjs) exercise shared updates, clipping, nested moves and malformed graphs. The compiler rejects cycles, unused views, more than six nesting levels and more than 256 expanded elements.

The code only needs the compact latent and shared runtime for replay. The large source index is for inspection. CLI addresses use one-based occurrence numbers while JSON array paths are zero-based. Use `names` to find the addresses for a particular file.

## Automatic room segmentation

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

The [room rules](room_rules.py) take RGB and measured quadrilaterals. They use no guide, filename, COCO annotation, external segmenter or whole-image classifier. The initial rules were developed while inspecting 44138. The independent shape tests below were also developed on other photographs. The thresholds, grouping logic, role names and preview materials are programmed. The coordinates and attachments are inferred. A label is a hypothesis about the visible geometry.

```sh
python3 -B -m shared_vocab encode photo.jpg automatic --evidence
python3 -B -m shared_vocab locate automatic/latent.json --photo photo.jpg --overlay room.png
python3 -B -m shared_vocab locate automatic/latent.json watch --photo photo.jpg --overlay band.png
python3 -B -m shared_vocab edit automatic/latent.json forearm moved --move 8 -8
python3 -B -m shared_vocab select photo.jpg only-rules --rules
python3 -B -m unittest shared_vocab.test_rules
```

The last selection runs the room rules alone. Omitting `--rules` on `select` gives the frame-only control. Reviewed geometry requires a separate `--guide` invocation. The default `encode` path also checks catalog prototypes. The two paths agree on the full-resolution example.

1. Locate quadrilaterals and exclude their interiors from material proposals. Group at least four long, almost vertical folds per side around a lighter opening. Seek broad smooth upper regions extending around a frame or alongside paired curtains. Split only at a sustained near-vertical discontinuity.
2. Seek green lobes and connected darker regions outside frames. Check the number of separated tips and the area relative to the convex hull. A pair of parallel edges descending from the canopy supports a trunk. Without it, record a tentative foliage region.
3. Look for chairs and people independently on the luminance image. Each search receives only image data and unlabeled contours. Their geometry, including children and gaps, is described below.
4. For a partially visible figure, test elongated warm components for contact with a larger dark garment and a smaller aligned hand at opposite ends. Require evidence of either a lap between knee and sleeve or a transverse wristband. This older path still uses color and no longer requires a seat.
5. At the inferred wrist, require a narrow bright strip spanning the joint, at least 45 degrees from the arm axis, within reach of both hand and forearm. Emit an uncertain `wristband` attached to the forearm. The word “watch” can retrieve it. There is no test for a dial, hands or time. Moving the forearm carries the hand and band. The chair and other body parts remain fixed.
6. Compress contours to at most 12 vertices. Their visible projected footprints, including inferred gaps, go into the evidence index. Whole-image ranking uses their extent and the boxes of accepted catalog detections. Its values are not probabilities. The decoder sees only the quantized pieces and the shared palette.

### Where the earlier selection failed

The old global classifier suggested a laptop. This reduced the region overlap requirement from 0.955 to 0.72 and admitted a candidate on the middle monitor. The appearance check then withheld it. The generic region pass also filtered out components smaller than 1.2% of the image, including the wrist detail. Closed frames survived as five unnamed panels. The new path tests small parts relative to their parent and computes whole-frame labels after placement.

The [replay](https://github.com/RPP1011/heuristic-image-generation/blob/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab/rule_study.py) sends identical selectors through the actual JavaScript resolver on three inputs. The frame-only scene resolves zero of the eight names below. Both the rule scene and the separate reviewed scene resolve all eight, with the watch caveat above. All three reject the full sentence “Where is the watch?” and the absent object “bottle”. The resolver accepts names and IDs. Sentence understanding remains a separate gap.

| Selector | IoU with reviewed outlines | IoU with COCO |
|---|---:|---:|
| chair | 0.834 | 0.844 |
| person | 0.687 | 0.628 |
| foliage | 0.633 | 0.610 |
| left curtain | 0.864 | — |
| right curtain | 0.760 | — |
| left wall | 0.778 | — |
| right wall | 0.806 | — |
| watch | 0.554 | — |

IoU is the intersection divided by the union of the visible source masks, including descendants, before latent rounding. COCO labels the seat as couch and the plant as potted plant. Neither reference is a blind test. The [updated workstation record](../run/shared_vocab/44138_independent.json) includes controls. Mirroring or darkening retained the roles. Hiding the strip or moving its highlight removed the band while preserving the person. Shuffling pixels retained no named parts. In grayscale, the chair and armrest survive. Foliage and the partial person disappear. The small example still merges the walls. The full-resolution compact latent uses 1,904 bytes and omits much of the desk, the second hand and the contents of five unnamed frames.

### Independent chair and person searches

The following is the baseline. See [the follow-up study](GENERALIZATION.md) for the current directional search and the expanded evaluation.

In the [previous run](../run/shared_vocab/44138_rules.json) on the other 35 development photos, only three walls and a tentative canopy were named. The canopy was a false positive on bananas. Of 70 material passes, three sleeve contacts survived and none led to an aligned hand. Since the previous seat search ran only after an aligned hand, the encoder never tried to find a chair. The new searches run even in a scene with no hand, no visible face and no rectangular frame.

* [Silhouettes](silhouettes.py) come from a sweep of contrast thresholds, both polarities and several opening radii. A profile must persist across variants. A side-view chair needs a narrow sloping back, widening seat and recessed lower support. Other paths trace converging slats, a short arch above regular openings that terminate at a common occluding edge, or a smooth panel with a double seam. The slatted version keeps separate physical bars. Filling a rectangle across the gaps would claim the background as evidence.
* A full figure can come from a persistent cross-section profile with a narrower top, wider middle and tapering stance. [Articulated figures](figures.py) compare a crown, neck, shoulders and limbs to edge directions over several scales. A closed head contour needs additional body evidence. Large cropped portraits have a separate test for both shoulder contours. The lower limbs are emitted individually only when supporting edges survive. All measurements are hand-programmed. There is no pretrained segmentation, classifier, image ID, caption or reference mask in either search.
* The shape paths operate on a 160-pixel long side, except for the padded panel at 640. They remain sensitive to shading, resolution, occlusion and pose. The separate material tests for a partial arm, wrist and foliage still use RGB. New shape detections carry `uncertain` in the evidence index. The JSON latent keeps only forms, integer outlines, roles and attachment indices. Moving a person carries its head and legs. A separate chair stays fixed.
* The [tests](test_structural.py) remove the person and chair independently, mirror and reverse contrast in synthetic controls, and check identical color and grayscale outlines for selected real photographs. Grayscale legacy letterboxing is recognized only for matching, symmetric opposite bars. The workstation control also disables just the chair search and retains the partial person.

### Localization on small photographs

The [per-image report](../run/shared_vocab/structural35.json) orders the initial 31 blank outputs first. The other four photos already had a label. Only these 35 pass through the full observer for this study. The remaining groups use the rules-only selector to isolate perception from catalog matching. All photos use the existing 160-square exports, excluding padding. The encoder never receives reference objects. COCO categories 1 and 62 are evaluated on all non-crowd instances, including small objects. The 44138 couch comparison above is separate.

A hit requires a one-to-one match of the same type at intersection over union of at least 0.5. The table counts photos with at least one matched instance. The box and mask columns use independent assignments. Each prediction includes visible footprints of attached parts at source resolution before latent rounding. A good extent can conceal poor segmentation. For example, the slats in 23163 have box IoU 0.887 and mask IoU 0.311. The two people proposed in 38808 pass different tests. Per-proposal best overlaps in the report are diagnostics. Only one-to-one counts enter totals.

| Group | Photos | Person box hits / positive photos | Chair box hits / positive photos | Any box hit | Any mask hit |
|---|---:|---:|---:|---:|---:|
| Initially no labels | 31 | 4 / 9 | 3 / 6 | 7 | 5 |
| Other development photos | 4 | 2 / 2 | 0 / 1 | 2 | 1 |
| Additional error analysis | 100 | 3 / 53 | 0 / 8 | 3 | 4 |
| Reserved transfer check | 222 | 7 / 102 | 0 / 24 | 7 | 6 |
| Extended check | 1,142 | 29 / 567 | 0 / 126 | 29 | 26 |

On the original 35, 24 still have no named object. Six of seven person proposals and three of three chair proposals pass the box criterion. Across all instances those are six of 45 people and three of ten chairs. The person lying across the boat, the child in profile and the occluded kitchen chair illustrate remaining misses. Of the photos above 2.5% aggregate annotated area for a class, six of ten person photos and three of four chair photos have a box hit.

The extra 100 were inspected during iteration. The first trial localized neither class there. Fences and signs showed why a regular series of holes alone was inadequate. The 222 were reserved until after those changes. Seven of 26 person predictions and zero of nine chair predictions passed the box criterion. These results do not justify treating the hypotheses as reliable labels for automatic concept acquisition. The split is local to this experiment and may overlap prior project work.

The extended check used other cached images after excluding the original 358. A separate trial used 500 of those additional photos to explore visible chair legs under a seat. The trial proposed six false chairs on the remaining 1,142, including shelves and cage bars. It was discarded. The table shows the retained rules applied to those same 1,142 frames without retuning. Of 137 person proposals, 31 matched a box and 28 matched a mask. All 16 chair proposals missed. Keep the 222-photo group as the primary transfer check.

### Where the next empty results fail

Seven of the remaining 24 blank outputs have reference people or chairs. The other 17 need other subject families. On each of the seven, the study repeated the exact selector after inserting one reference box with its role into a copy of the latent. All seven failed on the automatic version and resolved in the diagnostic copy. That isolates an upstream perception failure for these simple names. The diagnostic gives the resolver the answer and contributes no points to localization. Its boxes never enter the saved scene, inference or training.

| Photo | Missing evidence | Last observed stage |
|---|---|---|
| 63648 | Child in profile | 92 contours, no full body profile. No upper body survived the pose checks. |
| 55398 | Two people behind a counter | Four closed head candidates, no supported upper body. |
| 11638 | Legs visible at the edge from above | No supported torso. A head-first search cannot explain these legs alone. |
| 1573 | Chair behind the white appliance | 107 contours, no side profile, slats or double seam. |
| 36768 | Distant figures | One closed head candidate, no supported upper body. |
| 11398 | Part of a chair behind cats | 103 contours, no side profile, slats or double seam. |
| 67178 | Small street figures | Two open neck and two closed head candidates, no supported upper body. |

To reproduce the full records from the existing cache, install `orjson` for the COCO comparison. The command with `--extended` expects the original 2,000-frame inventory. Omit it to run only the 35, 100 and 222 groups. The full JPEG is linked above.

```sh
python3 -B -m shared_vocab.rule_study cache/workstation/44138.jpg /tmp/rules.json \
  --small cache/inverse_frames/44138-frame.rgb.png --coco cache/knowledge/annotations.zip
python3 -B -m shared_vocab.structural_study cache/knowledge/annotations.zip /tmp/structural.json --extended
python3 -B -m unittest shared_vocab.test_structural
```
