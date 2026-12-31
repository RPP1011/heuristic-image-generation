# Does the noun control the edit?

The editor accepts a photograph and one instruction with a source color, a named object and a target color. It has no input program, crop or target mask. The earlier [hue and position editor](../regions/photo.py) can already select an isolated color region. This experiment asks if an object name helps resolve ambiguous selections.

**Main finding.** The strongest overlap on 56 individual photos came from color contrast alone. Adding a silhouette comparison to connected color regions changed the output on six photos. It helped on one chair and hurt on five others. Two requests with different nouns often produce exactly the same image.

[All single-photo results](../run/photoedit.json) · [All paired results](../run/photoedit_pairs.json) · [Two counterfactual examples](examples.json) · [Model inventory](../run/model_size.json)

## Use it

Start with the [original region bank](../regions/README.md#fit-and-replay). Run from `latent_programs/` with NumPy, SciPy and Pillow. The editor reuses the 80-class generator's files. It has no neural components, external judges, new fitted weights or additional Runpod charges. The separate expanded-vocabulary and pose branches are not used here.

```python
from PIL import Image
from photoedit.model import PhotoEditor

model = PhotoEditor()
out, trace = model.edit(Image.open("photo.jpg"), "Turn the red bus blue.")
print(trace)
Image.fromarray(out).save("edited.png")
```

The [grammar](language.py) accepts exact class names, seven source hues and targets in the [palette](../regions/palette.py). Unsupported instructions return a copy with status `unsupported`. Inputs are interpreted in their stored pixel orientation. The caller should orient photos before editing.

The [source representation](model.py) retains native RGB and the 4 × 4 cell grid. The edit changes quantized base RGB in cells touching the selection. A [shading rule](../regions/material.py) keeps the detail ID and contrast index. The pre-clipping RGB difference cancels the shared detail pattern. The decoder interpolates the shifts with coverage weights and applies them through a native-resolution soft mask to the original RGB. This preserves the source residual and all out-of-selection pixels. An incorrect selection can still change the background. The texture codebook is loaded and used for encoding but is unnecessary to compute the final color difference. This edit provides no evidence of learned object understanding by the codebook.

## Single photographs

[Source selection](photos.py) uses COCO 2017 validation photos with license IDs 4, 7, 9 or 10. Require a single non-crowd instance as the sole annotation of that category, and exactly one distinct qualifying color immediately before the singular category name in human captions. Keep all 56 matches, even ambiguous descriptions such as “blue dog.” The captions supply the source words. A fixed color substitution gives the target. No real edited reference is available. Masks enter scoring after all candidate edits. This is a development split and some photos may have appeared in other development checks.

| Selector | Mean mask IoU | Object changed | Background changed | No change inside | More change outside than inside |
|---|---:|---:|---:|---:|---:|
| Earlier editor, hue alone | .054 | 5.8% | 0.02% | 49 | 2 |
| All matching pixels | .331 | 49.2% | 7.80% | 0 | 26 |
| One connected region | .312 | 37.4% | 1.76% | 10 | 13 |
| Shape match | .324 | 38.1% | 1.60% | 11 | 12 |
| Color contrast | .373 | 42.4% | 1.74% | 4 | 9 |
| Relative shape match | .300 | 35.5% | 1.68% | 11 | 13 |

Count a pixel if any channel changes by at least 20 on a 0–255 scale. Compare that set with the full object mask using intersection over union (IoU). The two percentages use the object and its complement as respective denominators. Average each image equally. White lettering, windows and other parts may legitimately stay unchanged. These measures cannot assess photorealism or overall instruction adherence.

The earlier editor receives the source and target colors with the noun replaced by “region.” It declined 48 ambiguous or unsupported cases, counted as unchanged. It also uses a different tint decoder. The [contrast selector](saliency.py) discounts common border colors and ranks components by contrast, area, position and border contact. It ignores the noun. Its mean IoU difference over all matching pixels was +.0414, with a paired 8,000-draw photo bootstrap interval of +.0029 to +.0833.

The [silhouette selector](shape.py) groups nearby pixels and considers up to 32 candidate components. It compares each with the noun's training silhouettes in both orientations using overlap and aspect ratio. The connected-region control omits only the shape term. The shape gain was +.0119, interval −.0070 to +.0448, with identical RGB on 50 photos. After seeing those results we added a relative score. It multiplies the score by the squared ratio of the noun's best match to the average best match across all 80 nouns, adding 0.1 to both. This lowered mean IoU on single photos. The intervals are exploratory and omit model selection uncertainty.

## Change just the noun

[Pair construction](pairs.py) uses all 323 pairs from those same photos sharing a source color and differing in category. Exclude either category appearing in the other photo's annotations. Place each photo in a separate 256-pixel square with neutral padding, sorted by ID. The two commands differ only in the noun. The editor receives one composite RGB image per command, with no side hint. These are artificial comparisons with repeated photographs. They are neither independent samples nor a multi-reference benchmark.

| Method | Different RGB outputs | Both edits localized and moved toward target |
|---|---:|---:|
| Shape match | 93 / 323 | 20 / 323 |
| Relative shape match | 156 / 323 | 33 / 323 |

For each command, require more changed pixels inside its object than outside. Also require at least 10% of that object's pixels to change and reduce Euclidean RGB distance to the target swatch by at least 20. Both commands must pass. A noun-blind method yields identical outputs by construction and cannot meet both majority conditions. The four counts per command in the JSON are object area, changed inside, changed outside and changed inside moving closer by the threshold.

The [figure](figure.py) shows one success and one failure selected after scoring. Both use the same hydrant. In the failed sign edit, the hydrant scores 0.238 versus 0.221 for the sign region. The word “sign” does affect the score. It fails to change the winning region. Large distractors, partly colored objects and background pixels connected to an object remain unsolved.

## Reproduce the diagnostics

The measured environment used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0. Materialize the original bank using its own pinned environment first. Source photos and preview pages remain local. The source digest, license and URL are included per photo in the results. See [COCO terms](../regions/DATA.md). Annotations are from [COCO](https://cocodataset.org/) under CC BY 4.0. The derived labels and composites are for development only.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s photoedit
python -m photoedit.photos
python -m photoedit.evaluate
python -m photoedit.pairs
python -m photoedit.figure
python -m photoedit.viewer
```

Open `cache/photoedit/viewer.html` to inspect each edit and the selected region. The figure needs DejaVu Sans. None of these results are official benchmark scores.
