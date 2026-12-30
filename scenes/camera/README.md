# Learning the frame from captions

**The model learned to change subject size. It struggled to move the subject left or right.** On fresh natural captions the learned camera reduced the average error in subject span from 27.5% to 16.8% of the frame for objects detected across all three primary systems. Across the full prompt set it retrieved only two more captions than the previous renderer. SANA-Sprint remains well ahead.

![Close and wide bicycle, left and right cat, and a natural caption](scenes.jpg)

The first seed of each group's first pair and the first natural caption are shown above. The camera pulls back from the bicycle, but the shape is still distorted. The cat stays on the same side. The parser inserts a bed, and the geometry then limits how far the cat can move. In the last row the two pieces never form the requested contact. The image illustrates why a global change in framing cannot fix all of the composition errors.

## Try the model

From this directory run `python build.py` and open **camera_study.html** offline. **Close** and **Wide** use the same seed. The **How the caption changes the frame** panel shows every matching word or phrase and its three fitted contributions. The controls adjust zoom, horizontal and vertical offsets, parts and poses. Under **Comparisons**, inspect all five systems, both seeds, source credits and the recorded programs. The smaller **camera_studio.html** omits the reference images and evaluation records.

[Reproduce the study](reproduce.md) · [Prompts](prompts.json) · [Metrics and pair measurements](report.json) · [Natural caption audit](natural.json) · [Regression check](validation.json)

## What is learned?

[Training](learn.py) joins COCO train2017 captions to the largest non-crowd instance of each mentioned category. A short alias list handles terms such as “people” and “bike”. This is approximate supervision. In a crowd, the largest instance may be different from the intended one. The sample includes 704,771 caption-category observations from 114,497 training images across 80 categories.

For a box of width *w* and height *h* in an image of dimensions *W × H*, span is the larger of *w/W* and *h/H*. The model fits a class average for log span and the normalized horizontal and vertical center. A ridge regression estimates residuals using 12,421 binary words and two-word phrases. The [checkpoint](framing.json) contains means, an intercept, counts and coefficients. No neural model supplies features or renders pixels.

The [camera](camera.js) selects the largest foreground box after discounting inferred objects, then applies a shared scale and translation to boxes, joints and contact coordinates. It keeps the group inside the canvas with a margin. This is an image-plane transform. It cannot infer a new viewpoint, change perspective or reposition one object independently. Backgrounds use the previous vector renderer. [Part shapes and surfaces](../structure) remain example-based.

### Regression check with the correct category supplied

After excluding the 32 natural test images, 29,470 labeled observations across 4,816 COCO validation images remained. Average absolute error is expressed in fractions of the relevant frame dimension. This check bypasses parsing, grouping and rendering.

| Predictor | Span | Horizontal center | Vertical center |
|---|---:|---:|---:|
| Class means | .2122 | .1345 | .1096 |
| Class means plus caption | .1780 | .1355 | .1052 |

## End-to-end results

All five methods used the same [96 new captions](prompts.py), two seeds and 1024 × 1024 resolution. The four non-neural methods used matching subjects, source selections, initial boxes, links and environment plans on all 192 inputs. **Class mean** uses only the category. **Caption scale** adds the caption's size prediction and retains the class center. **Camera** adds the predicted center. **Fixed** uses the previous layout. SANA-Sprint 1.6B ran separately at one step. Its weights and all neural judges were isolated from generation.

The table counts images whose caption ranked first among all 96 using OpenCLIP ViT-B/32. Each group has 64 images. The controlled pairs differ only in framing language and share matched seeds. The natural group samples distinct validation images and excludes training caption matches and previously used prompts. The broader group includes landscape, material, style, unusual subjects, actions, geometry, writing and relations. Results for the eight families are in the report.

| Method | Framing | Natural | Broader | Total /192 |
|---|---:|---:|---:|---:|
| Fixed | 19 | 19 | 19 | 57 |
| Class mean | 18 | 20 | 16 | 54 |
| Caption scale | 21 | 20 | 21 | 62 |
| Camera | 19 | 20 | 20 | 59 |
| SANA-Sprint | 41 | 62 | 64 | 167 |

All three 95% paired bootstrap intervals for camera minus fixed retrieval include zero. The LAION aesthetic predictor increased by 0.42, 0.11 and 0.20 respectively, with the natural-caption interval crossing zero. These are automated proxies. No human preferences were collected. The [optional blinded comparison](blind.py) can collect separate judgments on image quality and prompt adherence. Intervals resample 16 subject pairs, 32 independent captions or eight families 10,000 times. Two seeds for a prompt stay together. The intervals are exploratory and unadjusted for multiple comparisons.

### Did the requested change appear in the pixels?

Each test uses eight subject pairs and two matched seeds. A success requires Faster R-CNN to detect the named subject with confidence at least 0.5 in **both** renders. The close-up must have a span at least 0.10 greater than the wide view, or the right-hand subject must move at least 0.10 frame widths to the right. Missed detections count as failures. The planner columns apply the same displacement tests to the intended boxes without running the detector.

| Method | Planned zoom /16 | Rendered zoom /16 | Planned side /16 | Rendered side /16 |
|---|---:|---:|---:|---:|
| Fixed | 0 | 0 | 0 | 0 |
| Class mean | 0 | 0 | 0 | 0 |
| Caption scale | 16 | 7 | 0 | 0 |
| Camera | 16 | 8 | 0 | 0 |
| SANA-Sprint | — | 15 | — | 7 |
| Explicit rules, exploratory | 16 | 8 | 14 | 7 |

The full camera produced a detectable requested subject in 38 of 64 controlled images, versus 64 for SANA-Sprint. The detector can miss stylized or small subjects. The model's “distance” coefficient reduces log span by 0.202, while “left” adds just 0.009 to horizontal center, in the wrong direction. Neither “left side” nor “right side” cleared the training frequency threshold.

**Secondary probe.** After inspecting those coefficients, I added [explicit framing instructions](direct.js) as an optional mode. It recognizes common close-up, wide-view and edge phrases. It sets target span to .875 or .29 and horizontal center to .25 or .75 when requested. These are hand-written rules evaluated on familiar wording. Their 64 diagnostic draws stay separate from the primary 960 outputs. Matching the reference on one small test gives no evidence of overall parity.

### Natural caption audit

The independent [box check](natural.py) found 35 named categories with corresponding validation boxes across 27 natural captions. With two seeds there are 70 opportunities. The camera detected 55, the fixed layout 51 and SANA-Sprint 67. A loose joint match requires both span error and Euclidean center error below .20. Camera achieved 13/70, caption scale 14/70, fixed 4/70 and SANA-Sprint 23/70.

On the 47 common detections, camera's mean span error was .168, fixed .275 and SANA-Sprint .199. Center error was .302, .314 and .278 respectively. Weighting each of the 22 matched captions equally, the estimated change in span error for camera versus fixed was −.108 (95% interval −.172 to −.043). The corresponding center error interval included zero. The comparison with SANA-Sprint on span was inconclusive. Captions rarely specify exact geometry, and other plausible arrangements can differ from the source photograph.

## Diversity and source reuse

All 192 camera PNGs were distinct, versus 178 fixed and 192 reference outputs. Uniqueness can reflect tiny changes. Mean OpenCLIP cosine distances between seeds for camera were .079, .081 and .063 across the three groups, compared with .064, .075 and .082 for the reference. The planner produced backgrounds alone in 2 natural and 24 broader draws.

The [external nearest-neighbor audit](similarity.py) compared every output to the same 1,276 hash-verified training photographs behind the foreground libraries. Median nearest cosine was .724 for camera and .767 for SANA-Sprint. Maximum values were .804 and .908. For 18 camera draws, the closest image appeared in that draw's source list. The gallery represents this generator's source bank. It cannot audit SANA's training corpus. Similar semantics can raise the score, and whole-image embeddings can miss copied parts. These distances do not prove novelty.

COCO foreground photo adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain the exported source records with the images. The original photos use [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The reference and annotations retain their own terms.

## Runtime and resource use

On a single RunPod host with an AMD EPYC 7453 CPU and an NVIDIA RTX A4000, each system replayed all 192 prompts and seeds sequentially. All 384 PNG hashes matched their original runs. Times run from a warm prompt to PNG bytes in Python, including browser transfer and excluding disk writes, setup and evaluation. The browser also returns a program. Devices and PNG encoders differ.

| Method | Median ms | p95 ms | Host memory | Peak CUDA allocation |
|---|---:|---:|---:|---:|
| Camera in headless Chromium | 121 | 156 | 1.60 GB | None |
| One-step SANA-Sprint | 695 | 709 | 6.44 GB | 10.92 GB |

Memory comes from the main runs. Browser RSS sums processes, which can count shared pages more than once. Reference RSS is a process high-water mark. At the observed $0.17 host-hour rate, mean latency implies about $0.006 and $0.033 per thousand images at steady utilization, before loading, storage and evaluation.

## Next test

Camera framing controls the scale of a group. It does little for the relationships inside it. A more useful test would model support and contact between individual objects, allow a floor or blanket to be a surface, and check whether the named objects touch in the rendered pixels. The natural-caption results also leave a large gap in subject recognition.
