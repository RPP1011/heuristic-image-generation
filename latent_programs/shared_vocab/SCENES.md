# Scene structure and reconstruction

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

A test of a latent should include an intervention. Move one screen. Its frame and contents should move together. Replace its picture. The estimated frame geometry should survive. A low reconstruction error alone cannot establish either property.

## Two outputs for the same photograph

From `latent_programs/` with the dependencies in [README](README.md), use new destinations.

```sh
python3 -B -m shared_vocab encode photo.jpg structure
python3 -B -m shared_vocab encode photo.jpg detailed --detail
python3 -B -m shared_vocab render structure/latent.json edited
```

**Base geometry.** The encoder proposes catalog instances and fits a small geometry vocabulary. [The compiler](../../docs/generator/environment.mjs) checks the allowed fields when a latent carries `structure`. Scene coordinates are multiples of four out of 256. There can be up to four rectangular panels, one horizontal split, two runs of up to eight repeated edges, and 16 catalog references. A panel stores a center and dimensions. A run stores one origin, direction, length, spacing and count. Palette and rim width are shared decoder constants. A subject stores its name, variant, pose and optional part. Named joint edits remain possible. The base layout excludes RGB samples, per-instance tint, unrestricted parameters and fitted lights. [Room selection](SELECTION.md#automatic-room-segmentation) can also emit up to 96 attached pieces with 3–12 vertices each on a one-unit grid. Moves use steps of four. A manually authored example bypassing both encoders is

```json
{
  "vocabulary": "20dab11d4985b375",
  "instances": [],
  "structure": {
    "split": 156,
    "panels": [{"position": [72,96], "size": [64,36]}],
    "repeats": [{"axis": "horizontal", "origin": [128,52], "length": 88, "spacing": 28, "count": 4}]
  }
}
```

Set count to three or move the panel center. The other primitive stays put. This grammar is a deliberate information bottleneck. Its success does not establish an object ontology. Shared weights still store highly specific appearance and geometry for many single-view subjects. Referencing such a subject can retrieve a familiar picture. Only the geometry-only path has these limits. The rich scene editor and text planner can also write appearance. The final codec tokens and expanded scene each store image information. Neither is the structural latent.

**Detailed RGB path.** The `--detail` comparison retains an editable surface reconstruction. A root plane and up to 64 child regions have RGB intercepts and optional slopes. The fitter splits on a large connected residual along the dominant color direction, simplifies a contour, and refits both sides. It excludes detected subjects with a dilation guard before filtering or fitting. Interpolation is only used for proposing geometry in holes. A plane continues behind a child. A panel with evidence on four sides has a rim and can have nested surfaces. Apply `shift: [82,0]` to the panel region in the bedroom example, COCO 49573. This moves the lit rectangle and its rim. The stand remains where it was. These shapes and colors encode substantial image-specific information. Do not count them as discovered objects.

Both paths take the entire observed frame, remove only known exporter padding, and use one scene visibility pass before shading. To inspect a nonsquare photograph in its original aspect, `frame` on the detailed path records the observed viewport [left, top, width, height]. Areas outside it are extrapolated. When a weak shape-and-color proposal cannot beat the median RGB on the same projected area, it remains in `decisions.json` as unverified. The diagnostic `--proposals` flag forces it back. This conservative check can also reject real objects with the wrong pose or material.

## Trace a name to the photograph

Each accepted subject, panel, repeat and split has one row in `entities.json`. Each row gives its slot ID, path into the latent, current renderer groups, name and aliases. `source.json` adds the evidence for that row when the input was a photograph. The picture and the source map can be discarded for rendering. A prompt or manual scene has no source observation. Unverified suggestions in `decisions.json` have no entity unless explicitly included with `--proposals`, which marks their evidence unverified.

For example, after encoding a photograph with two monitors, inspect the overlay before assigning roles. The commands below assume the right screen is `panel_1`. Omit the selector after `locate` to list every row. Use new output paths.

```sh
python3 -B -m shared_vocab locate structure/latent.json --photo photo.jpg --overlay evidence.png
python3 -B -m shared_vocab roles
python3 -B -m shared_vocab edit structure/latent.json panel_1 named --role monitor_screen
python3 -B -m shared_vocab locate named/latent.json "right monitor"
python3 -B -m shared_vocab edit named/latent.json "right monitor" moved --move -24 -16
python3 -B -m shared_vocab locate moved/latent.json panel_1
```

* **Naming.** The encoder proposes catalog matches, assigns generic geometry names and can infer roles from specific part relationships. Human or programmatic annotations draw from a [closed role list](../../docs/generator/entities.mjs). A panel or run can carry a `role`, and a split can carry `splitRole`. The role is a categorical value in the latent. Aliases are shared. Clear an annotation with `--role unknown`. All annotation values leave the rendered scene unchanged. Ambiguous names report the matching slot IDs. Names use current positions, so left and right can switch after a move. Slot IDs survive moves and renaming within an ordered list. They do not establish correspondence between photographs or across reordering.
* **Coordinates.** Read `size` as input width and height after EXIF rotation. Coordinates are continuous pixel edges from the top left. Boxes use left, top, right, bottom. Segments use the two endpoints. `content_box` accounts for the legacy exporter's padding. `scene_viewport` gives the resized image's left, top, width and height in scene units. Both axis scales use the actual rounded dimensions. The overlay checks the photo's RGB digest before drawing. The CLI checks the latent digest to detect stale links after direct file edits.
* **Evidence.** The [RGB encoder](https://github.com/RPP1011/heuristic-image-generation/blob/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab/observe.py) saves the accepted match box before quantization. A `matched_part` indicates that only that catalog part was matched. A whole pose may have been inferred from it. The [geometry detector](structure.py) records a rectangle, the common extent of each measured parallel edge, or a contrast boundary with the bands that voted for it. A boundary can cut across unrelated objects. These sections indicate local measurements. They are approximate, can include background, and provide no pixel segmentation or guarantee of correct classification. The detailed path maps catalog matches only. Its fitted color regions have no entity labels.
* **Edits.** `edit` carries the original evidence forward, updates the names and groups and leaves the source coordinates fixed. For example, `edit named/latent.json shelves more --count 4` on a reviewed three-edge run creates four rendered edges. Only three were observed. Source evidence belongs to the run as a whole. The `render` command reads only the latent and produces no source claims.

### Reviewed examples

We inspected the existing 36-photo sample below and [assigned roles](../run/shared_vocab/role_review.json) after encoding. Neither the review file nor image IDs are available to the detector. The [study](https://github.com/RPP1011/heuristic-image-generation/blob/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab/name_study.py) checks the unannotated latent against the saved run before applying any names. Run `python3 -B -m shared_vocab.name_study previous-structure new-review` with the original input cache and the earlier `structure_study` output. Include the familiar control by keeping `pandas.png` in the earlier directory.

[All 50 measured entities](../run/shared_vocab/name_summary.json) had a source section, with 20 panels, 24 boundaries and six runs. Six photos had none. We gave 31 entities one of 22 roles, including three gaps, and kept 19 generic. COCO 44138 illustrates the distinction. The right screen maps to [126.25, 64.375, 148.75, 80.625] in the 160-square input. The left rectangle covers part of a laptop display. In COCO 63958 the detector framed a gap between the zebra's legs. This is annotation coverage. No new object recognition has been demonstrated.

All 36 expanded scenes, direct images, tokens and decoded images were unchanged by naming. [Three named edits](../run/shared_vocab/name_edits.json) moved a monitor, moved a television and changed a shelf count. We compared the old and new visible samples from the target's renderer groups. No direct pixels changed outside their union. No decoded pixels changed outside the 4×4 cells intersecting that union. All input measurements stayed fixed. In a separate familiar red panda pair, one match came from the head alone. The overlay marks that smaller region.

## Historical photo audit

[Sampling code](room_study.py) uses seed 601 to draw 18 indoor-tagged images and 18 from the remainder of the frozen COCO study. The indoor pool uses common furniture, appliance or bathroom tags. Some draws are close-ups, animals or people. Tags select the pool only. No filenames, captions, ground-truth masks or categories enter the encoders. The 160-square cached exports have limited detail. We inspected this sample during development, so these are exploratory checks. A separate familiar panda reconstruction is excluded from both groups.

* [Strict results](../run/shared_vocab/structure_summary.json) and [per-photo geometry](../run/shared_vocab/structure_audit.json). The median indoor latent occupied 121.5 compact JSON bytes, versus 13,826.5 for detailed reconstruction. Shared dictionary storage is additional. Eight indoor frames contained 11 inferred panels. Twelve had a contrast split and four had repeated edges. Three had no structure at all. No confirmed named subject survived in either group of 18. Ten unverified proposals were withheld across the 36 photographs, including a spurious plant in a kitchen. No category recognition improvement has been demonstrated.
* [Perturbation test](structure_audit.py). Run the geometry detector on the same frame mirrored and separately RGB-inverted. Match panels one to one if every center coordinate and dimension agrees within four scene units after reversing the transform. Mirroring matched 11 of 11 indoor panels and 9 of 9 others. Inversion matched 10 of 11 and 5 of 9, respectively, with 13 and 8 proposals. Rotating the mirrored outputs to the next image within each group matched zero. Only eight of 15 nonempty indoor structures were exactly invariant under inversion. A synthetic test changes panel texture four times and checks the entire structural code. A panel can be a screen, an oven door, a window or an accidental rectangle. The detector cannot distinguish these.
* [Panel translations](../run/shared_vocab/panel_edits.json) on the **detailed** path. Shift by 24 or 36 units in a clear direction. All 20 panel interiors were identical at the translated location and no remote pixels changed in the unquantized signal. Removing parent bindings gave mean interior absolute error 15.68. Eighteen panels had children. This tests the mechanics of attachment, with no claim the complete physical device was identified.
* [Blocked surface fit](../run/shared_vocab/scene_metrics.json). Hold out every fifth 16-unit block on a staggered grid before fitting, fixing the full-frame subject decisions. Refit even the border median using visible samples. Compare the direct 128-square render expanded to the 256-unit frame on omitted RGB values only. This tests surface interpolation. The panel detector needs a fully visible neighborhood, so the block experiment predominantly tests generic planes and contours. Pixel accuracy here gives no credit for recognition.

| Frames | Border median | Plane | 12 regions | 64 regions |
|---|---:|---:|---:|---:|
| Indoor | 47.78 | 40.16 | 20.21 | 16.94 |
| Other | 46.60 | 43.04 | 22.43 | 19.30 |

## Text planning

The browser and Python call the same [discrete planner](../../docs/generator/refinement.mjs). It looks up noun and bridge features in the [frozen relation model](../relations/README.md) trained on 30,040 links in 12,419 images. Learned posterior means propose displacement and log size ratio. Programmed constraints handle marked directions, front and back order, explicit size words, facing, named head turns and support contact. The planner samples silhouettes before shading. Search accepts only improvements in the joint score while trying horizontal, vertical and size changes at decreasing step sizes. A support edit repositions its occupants. The trace in `plan.json` records features, proposals, accepted updates and depth order. Pose indices refer to mention order. Final instances use back-to-front order. This is a discrete search experiment without a diffusion network.

`--planner single` stops after the proposal. `iterative` searches every linked scene. The default `adaptive` searches explicit constraints, settings with inferred subjects, larger groups or a weakly specified pair whose rear subject would be more than half hidden. `baseline` runs the earlier grid and support code. Prompts naming only a setting such as “an office” can draw an observed combination of subjects selected by seed. [Setting statistics](settings.py) use captions and co-occurring tags on the frozen training IDs only. Median tones of four horizontal bands inform a simple floor and wall. These are weak priors. The generated rooms often look like isolated items against a wall. Shadows follow stored footprints when an instance moves. No learned room topology is implied.

[Layout results](../run/shared_vocab/layout.json) use 342 novel-pair links. Both endpoints were in the vocabulary for 280 and all modes resolved exactly the original two mentions for 261. The default policy was chosen after inspecting these results. This is a development comparison. Errors use horizontal distance and signed vertical displacement divided by mean span, and log span ratio. Visibility uses projected IDs at two samples per axis on a 64-square view. The unmodified learned mean has lower distance error but does not ensure visibility or prompt constraints.

| Planner | Horizontal MAE | Vertical MAE | Log size MAE | Rear subject below half visible |
|---|---:|---:|---:|---:|
| Baseline | .652 | .406 | .748 | 0 |
| Single | .358 | .373 | .598 | 26 |
| Iterative | .516 | .373 | .598 | 0 |
| Adaptive | .415 | .373 | .597 | 0 |

The adaptive path ran search on 99 of 261 examples. Always searching reduced the internal objective in 236 cases but forced excessive separation. A support outline can be the back of a bed instead of its mattress. Pose and lighting remain limited by fixed assets. The exported relationship and setting tables cost 94,771 and 3,411 bytes respectively.

## Reproduction

The study commands require the existing local data cache and full checkout. No GPU jobs or new downloads are needed. Use an empty directory for each run. Source terms are in [SOURCES](../vocab_photos/SOURCES.md) and [credits](../../docs/CREDITS.txt).

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m shared_vocab.export_prior
python3 -B -m shared_vocab.settings
node shared_vocab/layout_study.mjs /tmp/layout.json
python3 -B -m shared_vocab.room_study /tmp/scene-check/full --workers 3
python3 -B -m shared_vocab.panel_edits /tmp/scene-check/full
python3 -B -m shared_vocab.structure_study /tmp/scene-check/structure --workers 3
python3 -B -m shared_vocab.structure_audit /tmp/scene-check
python3 -B -m unittest shared_vocab.test_shared shared_vocab.test_environment
node --test ../tests/scene-inference.test.mjs ../tests/shared-vocabulary.test.mjs
```
