# Contour · What makes a drawing recognizable?

**Changing the silhouette was insufficient.** On 96 broad prompts with two seeds each, Contour matched 64 images to the correct caption. The unwarped control also matched 64. SANA-Sprint matched 186. The new method remains an experimental control, with no demonstrated advantage over Vista.

[Reproduction and scoring](REPRODUCE.md) · [CPU kit](kit.zip?raw=true) · [Full-size examples](examples.zip?raw=true) · [Broad gallery](fresh.zip?raw=true) · [Pair gallery](natural.zip?raw=true) · [Raw logs](logs.zip?raw=true)

Extract either gallery and open `viewer.html` offline. Choose a prompt, swap seeds, toggle the placement overlay and inspect drawing IDs, class votes and silhouette weights. Scores use the full 1024×1024 renders. Gallery previews are 208 pixels wide.

![Every twelfth broad prompt, seed A, including failures](fresh.jpg)

## Paired comparison

The benchmark uses 48 previously unused PartiPrompts, 48 COCO validation captions and a separate set of 48 COCO validation captions naming two subjects. Every method received the same prompts and seeds. There were 1,728 images in total. The reference used the pinned 1.6B SANA-Sprint checkpoint at one step on the same machine. Training overlap for Sprint is unknown.

| Method | Broad /192 | All named /74 | Pair /96 | Both /96 | Close /96 | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vista | 59 | 49 | 47 | 27 | 2 | 5.353 | 0.096 |
| Intact | 64 | 46 | 49 | 27 | 2 | 5.377 | 0.098 |
| Voted | 64 | 49 | 44 | 29 | 2 | 5.344 | 0.094 |
| Contour | 64 | 46 | 45 | 27 | 1 | 5.344 | 0.094 |
| Accent | 60 | 44 | 44 | 27 | 1 | 5.347 | 0.095 |
| SANA-Sprint | 186 | 70 | 94 | 84 | 45 | 6.549 | 0.081 |

**Broad** and **Pair** count images that OpenCLIP matched to the correct caption first within the corresponding test. **All named** requires all eligible named COCO classes in the annotated subset of the broad test. **Both** requires both target classes on the pair test. **Close** also checks spacing and size ratio against the validation photograph, allowing horizontal reflection. Faster R-CNN uses a 0.5 confidence threshold. The aesthetic estimate and cosine distance between seed embeddings use the broad set. Neither aesthetic scores nor detector results replace human judgments.

Contour's change in broad matching versus Vista was +2.6 percentage points, with a paired 95% bootstrap interval of −3.1 to +8.3 points. Against Sprint the gap was −63.5 points [−72.9, −53.6]. The difference versus Vista on the pair test was −2.1 points [−11.5, +7.3]. See [estimates and intervals](results.json) and [geometry checks](compare.json).

## Where the rendering pipeline fails

[Grouping the broad results by the layers actually drawn](coverage.json) shows three distinct problems.

| Foreground program | Images | Vista matches | Contour matches | Sprint matches |
|---|---:|---:|---:|---:|
| At least one learned silhouette | 88 | 41 | 46 | 84 |
| Other foreground layers only | 60 | 16 | 16 | 58 |
| Background only | 44 | 2 | 2 | 44 |

These groups differ in difficulty and subject matter. Some prompts describe settings, so the last group does not always imply a missing object. But case 14 asks for a red hydrant on grass, and the plan contains no foreground layer even though the drawing bank contains fire hydrants. Conversely, natural case 6 generates a separate fruit for “orange checkered chair.” Better outlines cannot repair either parsing error. Even perfect performance on the background-only group would leave a gap of 80 broad matches to Sprint.

![Every sixth pair prompt with seed A](natural.jpg)

## Does the object survive outside the scene?

Of 144 requested non-person targets across both seeds, 136 had exactly one matching drawing layer. For these 136, the renderer kept the object's position, scale limit and color instructions and removed the rest of the scene. The stand-alone image uses a uniform gray canvas. It also drops shadows and paper finish.

| Method | Detected alone | Detected in scene | Lost in scene | Gained in scene | Distinct pigment sources |
|---|---:|---:|---:|---:|---:|
| Vista | 41 | 61 | 6 | 26 | 109 |
| Intact | 45 | 65 | 6 | 26 | 109 |
| Voted | 44 | 68 | 9 | 33 | 83 |
| Contour | 38 | 69 | 5 | 36 | 83 |
| Accent | 38 | 62 | 4 | 28 | 83 |

With Contour, the detector found 33 targets in both conditions and missed 62 in both. The scene improved net recognition by 22.8 points [14.3, 31.2]. The change in scene recognition versus Vista was +5.9 points [−4.3, +15.9]. The detector can use surrounding objects and setting cues. These results caution against optimizing for isolated drawings alone. [Isolation report](diagnosis.json)

**Does the background alone fool the detector?** A follow-up [removal test](control.json) erased the target and its shadow while retaining the remaining scene. Only one of 136 scenes still triggered the target class. Of the 36 targets found only in full scenes, 35 had a detected box overlapping the actual layer box at IoU ≥ 0.5, and all 36 detections disappeared when that layer was removed. The surrounding scene appears to help the detector recognize a drawing that is present. These checks do not separate the effects of related objects, background, surface finish and shadows.

![Every ninth eligible seed A target and corresponding Contour scene](isolation.jpg)

## What the inventory can express

To separate the inventory from the planner, a post-hoc audit rendered every common-class drawing centered at 64% of the canvas. A second render used only its dark silhouette. OpenCLIP ranked the 79 class names. It identified 825 of 1,617 complete drawings and 367 of 1,617 silhouettes. These are class-name tests with no captions, scene context or viewpoint selection.

| Surface | All drawings | Top five by old quality | Top five by shape | Top five by combined score |
|---|---:|---:|---:|---:|
| Complete drawing | 50.9% | 49.6% | 62.3% | 62.3% |
| Flat silhouette | 22.2% | 23.0% | 31.9% | 31.9% |

Each column averages recognition rates equally over classes. The last three columns test fixed rankings within each class, omitting caption evidence, pair compatibility and random sampling. Adding the shape term to the old quality score changed complete-drawing accuracy by 12.7 points [6.3, 19.0]. The generator never uses these evaluator outputs. [Class-level audit](audit.json) · [Individual records](plate_scores.json)

Of the 1,617 matched examples, 506 were correctly classified only with surface detail and 48 only with the flat silhouette. The practical signal is that class-specific shape can help choose a source, while internal appearance carries substantial information. This closed-set advantage did not translate into a clear win on full prompts. A follow-up should hold source selection fixed while learning how to vary internal markings and parts, and test on new prompts that require attributes and interactions.

## Diversity and cost

All 288 PNG hashes per method were unique. At 32×32, each CPU variant had five near-duplicate pairs, compared with zero for Sprint. The closest CPU pair was the two seeds of broad prompt 17. Contour produced 138 distinct fused masks on its 138 eligible broad layers. Its pigment source repeated across both seeds in 20 of 68 matched isolation cases versus 8 for Vista. Seed variation can include errors in subject identity. Novel outlines and different output hashes do not establish novelty relative to training art. [Duplicate checks](repeat.json)

| Method | Median ms | p95 ms | Peak host GB | Peak GPU GB | USD per 1,000 |
|---|---:|---:|---:|---:|---:|
| Vista | 355 | 474 | 0.41 | 0.00 | 0.0291 |
| Intact | 347 | 428 | 0.41 | 0.00 | 0.0279 |
| Voted | 365 | 466 | 0.44 | 0.00 | 0.0287 |
| Contour | 357 | 447 | 0.44 | 0.00 | 0.0287 |
| Accent | 367 | 467 | 0.44 | 0.00 | 0.0294 |
| SANA-Sprint | 609 | 692 | 6.56 | 10.92 | 0.0515 |

The [timing sample](compare.json) covers the same 24 broad prompts at seed A, including PNG writes. The CPU methods used one worker on an EPYC 7352 host with a 7.65-core quota. Sprint used that host's RTX 4000 Ada. Memory figures are process peak RSS and peak PyTorch allocation. Costs project mean latency at the whole pod rate of $0.28 per hour, excluding setup, training, evaluation, storage and idle time. CPU runs had a warmup and the reference sample includes its first image. Shared host load varied. These are indicative timings for this specific run.

## Try the renderer

[Download kit.zip](kit.zip?raw=true) for six self-contained programs and the renderer. Extract it in an empty directory and run the commands there. [examples.zip](examples.zip?raw=true) adds the original 1024×1024 PNGs. The six examples use seed A for natural cases 1, 6, 16 and 40 and broad cases 0 and 14. They illustrate the controls and include visible failures.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-06.json --out original.png
python draw.py --replay natural-06.json --layer 0 --pull 0 --detail 1 --out changed.png
```

The first layer is the dog. Pull controls the spatial warp toward the composite outline, leaving the chosen aspect ratio in place. Detail changes internal contrast and edge shading. Each PNG gets a JSON program with credits, source IDs, palette, silhouette recipe, placement, seed and embedded drawing instructions. Keep that JSON with the image.

For new prompts, place [prior.zip](prior.zip?raw=true), [fields.zip](../vista65/fields.zip?raw=true), [poses.zip](../gesture64/poses.zip?raw=true), [vectors.zip](../relief60/vectors.zip?raw=true), [strokes.zip](../relief60/strokes.zip?raw=true) and [parts.zip](../parts61/parts.zip?raw=true) beside the extracted scripts. Leave these six archives compressed. Alternatively, use the repository checkout from `scenes/contour67` and run `source env.sh`.

```bash
python draw.py "A cat near a dog" --seed 27 --out pets.png
python draw.py --case 1 --method vista --out baseline.png
python draw.py --case 1 --method contour --out contours.png
```

## What the model learns

The renderer starts with the [Vista](../vista65/README.md) scene program. The previous [layout trial](../constellation66/README.md) improved some geometric measurements but hurt object detection. Here the five CPU methods keep the class list, words, nominal centers and extents, tone instructions, background and pose programs fixed. The visible width and height can change. None of the methods uses neural weights, neural rankings or SANA-Sprint outputs.

1. **Vista** selects an ordered drawing pair and deforms the second drawing toward the first with a smooth displacement field.
2. **Intact** keeps the same pair, skips that deformation and uses the second drawing's aspect ratio. It retains the pigment, relief and grain operations.
3. **Voted** adds class evidence to the original pair score. For each of 1,617 existing drawings, the learner searches 49,225 COCO training silhouettes from 79 non-person classes. It compares occupancy, signed distance and aspect ratio in both horizontal orientations. It counts class matches among the closest 64 and compares distances to the nearest eight examples inside and outside the class. The class-normalized score affects both drawings, with a larger weight on the pigment source. The original warp stays in place.
4. **Contour** uses the Voted drawing pair. It fuses eight nearby same-class silhouettes using seeded Dirichlet weights, blends their signed distance fields, thresholds to a weighted area and deforms the pigment source toward the resulting outline. The compact bank stores 8,871 silhouettes. The remaining object vocabulary keeps its earlier rendering path.
5. **Accent** adds luminance contrast at two scales and a narrow dark rim to the Contour layers.

The [training script](fit.py), [pair selection](contour.py) and [drawing operations](contour_ops.py) expose these decisions. The renderer inherits the older hand-written grammar, learned layout statistics, procedural articulated figures and traced drawing inventory. A distinct outline alone cannot supply missing parts, viewpoints or interactions.

COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations of the traced artwork retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. The galleries and portable examples include source credits. SANA-Sprint generated the separate reference column.
