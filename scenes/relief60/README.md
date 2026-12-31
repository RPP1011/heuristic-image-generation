# Relief · Experiment 60

**How much of an object can we draw without opening a photograph?** This experiment turns 3,585 training regions in 820 groups into editable outlines, nested tone shapes and signed strokes. A prompt selects objects, transforms their geometry and composites them into a scene. Grain is sampled from two fitted scales. The runtime has no raster bank and no neural networks.

The new stroke renderer, **Etch**, retrieved the intended caption on 58 of 192 broad outputs, compared with 49 using tone shapes alone, 74 using the original photo regions and 189 in the previous SANA-Sprint run. The 9-image gain is exploratory. These programs still trace individual examples. Removing a runtime dependency on photos does not establish originality.

[Inspect broad prompts](fresh.zip) · [Inspect two-object prompts](focus.zip) · [Inspect vocabulary prompts](natural.zip) · [Full-size examples](examples.zip) · [Reproduce the experiment](reproduce.md)

Unzip any inspector and open **viewer.html** offline. Select a prompt, seed and object. Move the sliders to see which features come from the tonal regions and which come from the line strokes. The top row shows 192 px previews of the actual 1024 px renders. The interactive canvas below shows the simplified geometry before lighting and placement.

![Eight controlled prompts with five renderers](focus.jpg)

## Try it without cloning the repository

1. Download [kit.zip](kit.zip) and unzip it. It contains the Python runtime, attribution and four editable programs.
2. To plan new prompts, put [vectors.zip](vectors.zip) in that directory. Add [strokes.zip](strokes.zip) for Etch. Leave both archives compressed.
3. Run these commands inside the kit with Python 3.10.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --layer 0 --tone blue --out edited.png
python draw.py "A red lifesaver to the left of a gray chair" --method etch --seed 759089071 --out ring.png
python draw.py --replay ring.json --layer 0 --ink 0 --out no-lines.png
python draw.py --case 36 --method relief --warp 0.6 --out shovel.png
```

The first command after installation only needs the kit. Each render writes a PNG and a JSON file containing the selected polygons, palette, material parameters, seed, object layout and credits. Etch programs include their strokes. Replay works without the fitted ZIPs. In a full checkout, run `source env.sh` in `scenes/relief60` first.

## What is learned?

The [compiler](compile.py) fits one or more closed outline paths for each masked object. It fits five sets of internal contours at progressively brighter levels, six palette colors and two measures of local contrast. The median object has 517 vertices across its outline and tone paths. The [stroke fitter](etch.py) records up to 96 bright or dark paths per object. A path has points, width and signed contrast. These are inspectable drawing instructions with deterministic fitting rules.

The phrase matcher still uses supplied names. People and props use independent slots. All five variants share placements, object IDs, transformations, background generation and color requests.

| Variant | What is drawn |
|---|---|
| Raster | First training photo region at its source aspect ratio. This is the control. |
| Clay | Simplified shape with one mean color, synthetic relief lighting and sampled grain. |
| Print | Clay with the six-color tonal map. |
| Relief | Print warped toward a second outline, with the aspect ratio also interpolated. |
| Etch | Print plus bright and dark interior strokes. Added after inspecting the first results. |

[Relief](relief.py) uses both partners' residual magnitudes to synthesize local fluctuations at new random phases. Relief also estimates a bounded displacement from two signed-distance maps. It applies that displacement to the outline and internal markings together. The stroke variant omits this deformation. A fixed program allows local edits even when replanning from changed text would change other objects.

## What worked?

We rendered 2,400 new PNGs at 1024 × 1024 across 240 prompts, two seeds and five methods. We reused [experiment 59](../contrast59/README.md)'s prompts, seeds and 480 Sprint measurements. Treat this as development evidence. No new blind test or human preference study was run.

| Method | Broad retrieval /192 | Aesthetic | Alignment | Seed distance | All classes /80 | Both sides /192 |
|---|---:|---:|---:|---:|---:|---:|
| Raster | 74 | 5.38 | .243 | .157 | 68 | 29 |
| Clay | 24 | 5.41 | .216 | .082 | 10 | 4 |
| Print | 49 | 5.28 | .232 | .118 | 37 | 12 |
| Relief | 48 | 5.31 | .232 | .116 | 33 | 9 |
| Etch | 58 | 5.28 | .238 | .125 | 45 | 16 |
| Sprint, archived | 189 | 6.51 | .317 | .084 | 76 | 101 |

* **Silhouette and color alone lose much of the signal.** Adding tonal regions to Clay improved broad retrieval by 13.0 percentage points, with a paired 95% interval of 6.8 to 19.8. Clay had the highest heuristic aesthetic score despite the poorest recognition. That limits the usefulness of the aesthetic proxy for choosing a method.
* **Stroke detail helps on some prompts.** Etch gained 4.7 points over Print on broad captions [−0.5, 9.9]. The gain came entirely from the COCO half. Both matched 24/96 PartiPrompts renders. On the controlled captions Etch gained 7.8 points [2.6, 13.0]. Etch still trailed Raster by 8.3 points on broad captions [2.6, 14.1].
* **Geometry alone is insufficient.** Etch got both requested objects recognized on their intended sides in just 16 of 192 controlled outputs. The separate vocabulary test gave 38/96 exact caption retrievals for Etch, 45 for Raster and 88 for Sprint. Six broad outputs per heuristic method had no recognized foreground.

Retrieval is the requested prompt ranking first among all prompts in its set under OpenCLIP. The broad set has 48 PartiPrompts and 48 COCO validation captions. The aesthetic predictor uses LAION weights. Seed distance is one minus image cosine similarity and includes irrelevant variation. All classes requires Faster R-CNN detections at 0.5 for every targeted class on eligible COCO cases. Both sides requires first place for the correct noun in each of two spatial crops against 54 labels. These are external proxies. None enters the generation process. [Raw summary and paired intervals](results.json) · [Broad examples](fresh.jpg) · [Vocabulary examples](natural.jpg)

## How much of the first example remains?

We measured 25,235 interior tiles in the first object of 96 controlled renders before recoloring and placement. Scores below average over layers. For comparison with the first source, 1.0 means identical silhouette overlap or perfectly aligned detail direction.

| Method | Mask IoU | Detail cosine | Grain disabled | Near-matching tiles |
|---|---:|---:|---:|---:|
| Clay | .992 | .000 | .012 | 0.4% |
| Print | .992 | .205 | .375 | 2.7% |
| Relief | .918 | .093 | .169 | 2.5% |
| Etch | .992 | .424 | .551 | 2.8% |

Etch preserves substantial source structure even though the program stores no pixel grid. The high overlap also shows why low tile-match rates can be misleading. Displacing an object reduces the aligned similarity measure. The audit does not test for all forms of copying. [Per-layer records](ink_audit.json)

## Runtime

On a Threadripper PRO 5955WX host, interleaved median planning-through-PNG times were 166 ms for Raster, 164 ms for Clay, 167 ms for Print, 172 ms for Relief and 170 ms for Etch. The [timing sample](latency.json) includes the first seed of every fourth broad prompt. All 120 outputs reproduced their benchmark hashes. CPU generation used no GPU. Etch's main broad run recorded peak process RSS of 156 MB. Vectors take 6.60 MB and strokes add 7.46 MB. The earlier Sprint measurement used a different CPU host and an RTX A4500. This experiment does not support a matched hardware speed claim.

## Limitations and attribution

The bank uses annotated LVIS and COCO instances and hand-selected drawing operations. It does not infer a general three-dimensional shape model or independently discover a visual grammar. The evidence points to the importance of internal object structure. The next useful test is whether internal paths can be transferred between different instances without losing recognition.

Adapted COCO and LVIS annotations under CC BY 4.0. The source photographs are CC BY or CC BY-SA 2.0 as identified in [base credits](../motif/sources.json) and [additional credits](../graft58/extra_sources.json). Traced and composited adaptations use CC BY-SA 2.0. Keep the supplied credits with shared outputs.
