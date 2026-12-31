# Stream · Experiment 62

**A smooth deformation preserved more recognizable objects than the earlier area-transfer method. Simply keeping the donor drawing was at least as competitive.** The largest failures start in the scene plan. The generator often ignores actions and style, assigns a word to the wrong object, or leaves a subject out. SANA-Sprint still leads by a wide margin.

[Try the editable kit](kit.zip) · [Inspect shape changes](studio.zip) · [All broad results](fresh.zip) · [All controlled results](focus.zip) · [Raw estimates and paired intervals](results.json)

![Every twelfth broad prompt, seed A, with SANA-Sprint at right](fresh.jpg)

## New head-to-head comparison

We generated 3,840 images at 1024 × 1024 on one host, using nine CPU variants and a fresh one-step SANA-Sprint run. Each method saw 48 PartiPrompts, 48 COCO validation captions and a separate set of 96 controlled prompts, all at two seeds. We excluded earlier test examples. These sets are now development data. The comparisons use machine proxies with no human preference ratings.

| Method | Caption /192 | Detect /78 | Aesthetic | Diversity | Nearest | Focus caption /192 | Both objects /192 | Local color /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact | 74 | 42 | 5.103 | 0.120 | 0.726 | 70 | 34 | 76 |
| Donor | 75 | 47 | 5.105 | 0.128 | 0.719 | 72 | 33 | 75 |
| Whole | 60 | 29 | 5.058 | 0.124 | 0.719 | 50 | 10 | 76 |
| Fixed | 66 | 38 | 5.041 | 0.124 | 0.717 | 56 | 17 | 76 |
| Stream | 71 | 44 | 5.093 | 0.127 | 0.718 | 63 | 26 | 76 |
| Quality | 70 | 38 | 5.095 | 0.124 | 0.714 | 65 | 28 | 86 |
| Selected | 74 | 41 | 5.089 | 0.096 | 0.717 | 70 | 39 | 51 |
| Guided | 70 | 42 | 5.085 | 0.095 | 0.718 | 69 | 32 | 52 |
| Stage | 71 | 41 | 5.111 | 0.093 | 0.715 | 61 | 25 | 52 |
| SANA-Sprint | 185 | 68 | 6.546 | 0.085 | 0.756 | 167 | 105 | 0 |

Caption counts images where OpenCLIP ranked the requested text first among 96 candidates. Detect counts images where Faster R-CNN found every eligible requested class. The aesthetic score, seed distance and median nearest training photo cosine are broad-set measures. The last three columns refer to the controlled set. Both objects must rank first on their respective crops. Local color counts edits that turn the left object from red to blue while changing very few pixels on the right.

SANA-Sprint changed the requested color on 96 of 96 pairs. It also redrew the surrounding scene, so none passed the strict locality test. Guided changed the color on 94 and passed locality on 52. Editing a fixed drawing program is a separate operation from regenerating a prompt with one word changed.

* **Broad alignment.** Guided scored 37/96 on PartiPrompts and 33/96 on COCO. SANA-Sprint scored 94/96 and 91/96. The paired difference was −59.9 percentage points with a 95% bootstrap interval of −68.8 to −51.0.
* **Shape transfer.** Stream improved over Whole by 5.7 points on broad retrieval, with an interval of +0.5 to +11.5. Against Donor it scored 2.1 points lower, with an interval of −6.8 to +2.6. The evidence favors keeping an intact donor as the baseline.
* **Composition.** On the 24 broad images with multiple eligible classes, detection succeeded on 7 for Guided and 16 for SANA-Sprint. On the separate controlled set both objects were recognized in 32 and 105 images respectively.
* **Variation and reuse.** The caption bonus reduced seed distance by 0.028, with an interval of −0.040 to −0.017. All methods produced 192 distinct broad files each. Guided's maximum similarity to any of the 2,986 source photos was 0.815. Sprint's was 0.922. Whole-image similarity is sensitive to rendering style. The heuristic directly reuses derived object drawings, so these numbers cannot establish originality.

![Every twelfth controlled prompt with the first seed](focus.jpg)

## How the generator works

The planner rewrites known phrases into object labels and produces an ordered list of layers. It includes rules, aliases and supplied COCO and LVIS labels. The drawings were fitted from attributed source photos. This system does not discover arbitrary visual concepts from language alone. All rendering uses NumPy and OpenCV. The GPU models only render the comparison or score finished images.

For each object, A and B are different same-class examples in the selected view. A supplies a possible target outline. B supplies the donor's palette, tonal polygons and strokes. Each arm uses synthetic grain and relief. The two scalar texture amplitudes can draw on both examples. The [method code](stream.py) records the pair, source images, orientation, strength, palette controls and caption matches.

| Method | Operation |
|---|---|
| Intact | Use A's original shape and appearance |
| Donor | Use B's original shape and appearance, with the selected reflection |
| Whole | Transfer B's appearance into A's outline by occupied area rank |
| Fixed | Warp B's appearance with the smooth field and clip to A's outline |
| Stream | Move B's outline, appearance and log aspect ratio toward A with strength 0.65 |
| Quality | Reselect the pair by shape quality, similarity, view prior and seeded noise, then draw B |
| Selected | Add training caption matches to Quality, then draw B |
| Guided | Apply Stream to the same pair as Selected |
| Stage | Add a common ground plane when applicable, shadows, edge lighting and background blur to Guided |

The [inverse field](flow.py) aligns signed distances over seven scales on a 96 × 96 grid. It uses an average gradient to turn distance errors into displacement. After resizing to 192 × 192, it limits maximum displacement to 30 cells and the slope bound to 0.82. This is a single smooth deformation. The raster mask can still lose narrow structures. Fixed and Stream also differ in strength and aspect ratio.

Across 96 first objects on the red controlled prompts, target intersection over union increased in all 96. The median rose from 0.637 to 0.677. Median overlap with the donor remained 0.946 and the RMS displacement had a median of just 1.74 cells. The [audit](audit.json) found positive sampled local areas even at full strength and exact donor surfaces at zero. A single steep edge can suppress motion across the entire object.

## What the text actually controls

[Caption selection](evidence.py) uses 29,892 COCO training images for term frequency and computes matches for the 2,986 source images behind 3,585 drawings. It weights common words less and rewards agreement across captions. [Comparing the logs](choices.json) isolates this effect from the geometric selection prior.

* Adding caption matches changed 126 of 192 broad images. Correct first ranks moved from 70 to 74. Among 92 prompts with foreground objects, both seeds picked the same ordered list of appearance drawings 33 times, up from 12. Diversity fell.
* Changing the **left** object's color changed the drawing pair for the **right** anchor in 42 of 96 trials, up from 8 without the caption bonus. Each layer sees the entire prompt. A red object can reward a training caption mentioning red anywhere in the scene.
* The prompt about three black cats and two orange cats produced three cats and two oranges. The skateboarder doing a trick became a lone skateboard. These failures are visible before deformation in the [plans](fresh_guided.json). Four broad prompts have no foreground layers.

The [additional probe](probe.json) measures exact output collisions for eight prompt edits per group and two seeds. It was written after inspecting benchmark examples. These are diagnostics, separate from the held-out comparison.

| Edited phrase | Identical images out of 16 | Example that stayed identical at both seeds |
|---|---:|---|
| Relation | 5 | Cat on a bed vs beside it |
| Action | 8 | Dog jumping vs sitting |
| Appearance | 4 | Striped vs spotted vase |
| Style | 14 | Watercolor vs photo of a horse |

Even when pixels change, the edit may simply choose another drawing. A useful next test would bind words to specific objects and give relationships and actions explicit geometry. It should keep the donor set constant and check both whether the requested change happens and whether the rest of the scene remains stable.

## Try it

Unzip [kit.zip](kit.zip) in an empty directory. The included programs already contain the drawings required for replay.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay guided-focus-00.json --out crate.png
python draw.py --replay crate.json --layer 0 --strength 0 --out straight.png
python draw.py --replay crate.json --layer 0 --tone blue --out blue.png
```

To plan arbitrary prompts, place [vectors.zip](../relief60/vectors.zip), [strokes.zip](../relief60/strokes.zip) and [parts.zip](../parts61/parts.zip) beside the scripts. Leave these three archives compressed. The default is Guided. Use Donor as a strong simple baseline.

```bash
python draw.py "A green bicycle to the left of a red chair" --method donor --seed 27 --out bike.png
python draw.py --group fresh --case 37 --method guided --out cats.png
python draw.py --group focus --case 0 --second --method stage --out second.png
```

[Full-size examples and editable programs](examples.zip) include the first controlled case with two renderers and the first cases from each broad source. The [shape inspector](studio.zip) shows six strengths on all 96 audited objects. Unzip each viewer and open the HTML file locally. The [reproduction guide](reproduce.md) covers refitting, tests, metrics and scoring.

## Runtime and attribution

The host had an AMD EPYC 7352 with six allocated vCPUs and an RTX 2000 Ada GPU. On the broad run, median and p95 times including planning, encoding and file output were 298 and 357 ms for Guided on CPU and 974 and 992 ms for Sprint on GPU. Peak process RSS was 156 MB and 6.49 GB respectively. Sprint reported 10.92 GB peak allocated GPU memory. CPU generation used no GPU.

The main CPU run used three simultaneous processes. A second [serial run](latency.json) interleaved the nine CPU methods on 24 prompts, verifying each digest. Donor took 287 ms median, Guided 298 ms and Stage 342 ms. Sprint ran separately on the same machine. Timings exclude initial loading, training archive preparation and evaluation. CPU and GPU paths have different utilization and encoding implementations. The results describe this host. They do not establish equal-quality speed or throughput.

The rental ran about 29 minutes at $0.24 per hour, roughly $0.12 for preparation, both generators, scoring and verification combined before additional charges. The two Sprint pipeline loads took 7.44 and 7.34 seconds. All 36 clean-directory test renders matched the recorded PNG hashes on this host. Both offline galleries and the inspector passed browser checks at a width of 390 pixels.

The [base](../motif/sources.json) and [additional](../graft58/extra_sources.json) manifests list original photographers, links and CC BY or CC BY-SA 2.0 licenses. The embedded viewers and portable programs include credits. Heuristic drawings are traced, recolored, deformed and composited adaptations under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). COCO and LVIS annotations are CC BY 4.0. Keep the credits with shared renders.
