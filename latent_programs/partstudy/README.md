# Can we acquire new subjects as editable parts?

**The shapes are editable, but they fail the transfer test.** One procedure fit 131 components across 80 words. It gave *cow*, *fork* and *shoe* exactly the same geometry. The procedure can automate a rough geometric summary. It cannot reliably extract the parts needed to draw a new object.

[Protocol](PROTOCOL.md) · [Fitted programs](../run/partstudy/library.json) · [All 80 renders](../run/partstudy/gallery.png) · [Edit checks](../run/partstudy/edits.json) · [COCO scores](../run/partstudy/coco.json) · [LVIS scores](../run/partstudy/lvis.json)

## Where shape disappears

![Six prespecified examples and four observed failures from training supports to the fitted ellipse union](../run/partstudy/stages.png)

The first four columns show the central foreground estimate and three nearby estimates for the same word. The weighted average uses the central estimate and up to six neighbors aligned by horizontal reflection. The target is that average at a 0.45 threshold. The last two columns show the first fitted ellipse and the union of all ellipses. The first six words are in the original order. The last four are specific failures chosen after inspecting the [gallery](../run/partstudy/gallery.png).

The estimates already miss details such as the tines of a fork. The central example also dominates the target. Their mean intersection over union (IoU) is 96.6%. The fitting step removes more information. On these **training targets**, the first ellipse achieves 85.2% overlap and the full set achieves 87.7%. The gain disappears on other photos. The [post-fit diagnosis](../run/partstudy/diagnosis.json) finds 73 distinct programs for 80 names.

## What went into the fit

[Recurrence](../recurrence/README.md) already inferred foreground regions from photos, speech and pointing. We used 3,052 of those estimates across 2,524 training photos. The 64 original words have varying numbers of examples. Each of the other 16 has eight. The collection of examples for a given word is supplied. This experiment tests part fitting and prediction from those collections. It does not test automatic naming or locating an object from scratch.

The [fitter](fit.py) centers each estimate and removes absolute size. It searches 289 fixed ellipse shapes and orientations at every pixel center on a 48 × 48 grid. It can add up to eight components. The selected parts, orientations and relative locations are inferred. The primitive family, stopping rule, normalization and grouping algorithm are programmed. No evaluation polygons enter the fit. The programs and controls were committed before scoring.

## Transfer to other photos

Mean silhouette IoU with equal weight for each word is shown below. The test inputs are names only. The evaluator uses the annotated extent to normalize each target. The same splits were used in [Profiles](../profiles/README.md), so this is a development comparison.

| Panel | Words scored | Instances | Fitted parts | Exchanged word | First ellipse | One shared shape | Raw mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO | 64 | 18,640 | 46.76% | 44.99% | 46.98% | 46.96% | 48.41% |
| LVIS | 62 | 58,067 | 44.34% | 42.90% | 44.59% | 44.74% | 45.71% |
| LVIS eight-photo subset | 9 | 5,300 | 46.31% | 42.13% | 46.33% | 46.80% | 45.22% |

Exchanging names hurt on both panels, so there is some association between a word and shape. One common silhouette performed at least as well as the fitted parts on average. Relative to the raw word mean, the full programs lost 1.65 percentage points on COCO (paired 95% interval −2.18 to −1.12) and 1.37 points on LVIS (−1.94 to −0.79). Both predeclared criteria failed.

COCO had no matching categories for the 16 additional words. LVIS covered camera, guitar, hat, helmet, lamp, phone, plate, racket and shoe. On these nine, the full fit beat the raw mean by 1.09 points (+0.14 to +2.40), but could not establish a gain over either the first ellipse or one shared shape. The other seven remain unevaluated for this subset.

## What an edit proves

![First six words before and after moving the second component](../run/partstudy/edits.png)

The [preview](preview.mjs) expands the numbers in the library into the browser's scene format. The colors identify component order. The shared renderer draws each scene. Of 80 programs, 35 selected one component, 39 selected two and six selected three. All 45 second-component shifts visibly changed the image. All changes stayed in the union of the component's old and new footprints. The median extra silhouette area provided by components after the first was only 6.1% among these 45 programs. Moving a component locally does not establish that it is an identifiable part across views.

The browser's supported subjects remain unchanged. A more informative next test would measure whether repeated parts can be matched in separate observations **before** averaging their outlines, and whether one visible part predicts the location of another when it is hidden.

## Reproduce

Run from `latent_programs/`. The checked-in library suffices for the gallery and the edit checks with Node 20+, Python and Pillow. The Python analysis uses the [research dependencies](../contours/requirements.txt). The fit and diagnosis need the [training supports](../recurrence/README.md) in `cache/recurrence/support`. Scoring reads the original COCO and LVIS annotation archives in `cache/knowledge`, checking their digests and excluding the training photos. The code does not fetch the data.

```sh
python3 -m partstudy.test_parts
python3 -m partstudy.fit
node partstudy/preview.mjs > run/partstudy/edits.json
python3 -m partstudy.score
python3 -m partstudy.diagnose
```

The local fit took about 5.4 seconds on CPU using cached supports with one OpenBLAS thread. This excludes preparation of the earlier supports and benchmark scoring. No paid compute was used for this pilot.
