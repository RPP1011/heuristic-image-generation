# 54 · Motif and Press

Can an image generator keep recognizable objects after discarding the training photos? We fitted two small CPU renderers. Both take text and a seed and produce a 1024 × 1024 print with an editable JSON program. Neither opens an image database or runs a neural model at inference.

**Press improves caption matching over Motif, but the gap to SANA-Sprint is large.** Its best features are editable subjects, predictable latency and visible provenance. It often preserves a specific training outline, misses the action in the caption or fails to draw the subject at all.

[Side by side](confirm.jpg) · [All confirmation previews](confirm.zip) · [Full-size examples and programs](examples.zip) · [Offline editor](studio.zip) · [Reproduce the tests](reproduce.md)

## Try it

Extract [studio.zip](studio.zip) and open `press-studio.html` locally. Pick a subject, change the example, drag layers and export an SVG with attribution. The editor uses the same contour library with simplified colors and vector backgrounds. It is a manual drawing tool. Use the Python renderer for benchmark pixels.

![Offline vector editor](editor.jpg)

From this directory with Python 3.10, leave both model archives zipped.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py 'A tall horse next to a red car' --seed 874 --out poster.png
python draw.py --replay poster.json --layer 0 --tone blue --position .35 .71 --shape .9 .2 0 --out edit.png
python draw.py 'A tall horse next to a red car' --engine motif --seed 874 --out pooled.png
```

Inspect the PNG's sibling JSON. Each layer records the matched word, category, view, normalized center and size, turn, reflection, three shape and three appearance controls. Press adds the template, source image and annotation IDs. Replay takes the engine from the JSON. Position is measured from the upper left. Controls in `--shape` range from −2 to 2. Keep the credits with each print. See [draw.py](draw.py) for the full CLI.

## How the generator works

1. [Catalog](catalog.py) groups the shapes of segmented COCO train2017 objects. A caption and geometry bank covers 29,892 training images after filtering by license, size and caption. The catalog favors large, less clipped objects, aligns their heavier halves, clusters occupancy and aspect ratio and retains 234 groups across 80 categories. The appearance fits use [1,487 distinct credited photos](sources.json).
2. [Fit](fit.py) computes a mean and three principal directions per group from up to 36 silhouettes, using signed distances, area and log aspect. It registers seven appearances per group by optical flow and fits a separate three-direction model of lightness and chroma. [Motif](motif.py) samples these fields. It bounds each source coefficient at 0.40 in the linear appearance blend, before quantization and subsequent transformations. This limit does not constrain contour reuse in Press.
3. [Press](press.py) preserves sharper features by tracing three examples per group. Each of the 702 templates stores one subject's outline and four nested tonal regions. A shared warp moves all contours together. Group statistics or a requested color provide the ink palette. The extra archive is about 1 MB. This approach explicitly retains individual shapes and shading patterns.
4. Both use the same planner. It combines literal nouns, handwritten aliases, local number and color rules, learned view frequencies and layout statistics. When no noun matches it can infer a single class from 13,043 caption associations. It supports up to five noun groups, six copies per group and nine layers in all. [Scenery](scenery.py) paints one of seven settings. Limited placement rules do little to model contact, perspective, actions or occlusion.

## Confirmation run

We froze both generators, sampled 48 additional PartiPrompts and 48 COCO validation captions, then rendered two fixed seeds per prompt, batch size one. [Prompts](confirm/holdout.json) · [Generator hashes](confirm/frozen.txt) · [Paired estimates](results.json) · [Image scores](confirm/fresh_scores.json)

| Measure | Motif | Press | SANA-Sprint 1.6B, one step |
|---|---:|---:|---:|
| Correct text ranked first among 96 | 20/192 | 37/192 | 188/192 |
| PartiPrompts / COCO hits | 12 / 8 | 18 / 19 | 93 / 95 |
| Mean text–image cosine | .210 | .224 | .324 |
| Aesthetic proxy | 4.64 | 5.37 | 6.55 |
| Named, annotated categories detected | 24/102 | 23/102 | 94/102 |
| All named categories in multi-category subset | 1/24 | 1/24 | 17/24 |
| Mean distance between seeds | .098 | .113 | .082 |
| Distinct PNG hashes | 192 | 192 | 192 |
| Nearest photo cosine, median / p95 | .715 / .757 | .727 / .787 | .761 / .875 |
| Median / p95 ms including PNG | 241 / 286 | 224 / 255 | 691 / 704 |
| Peak host RSS, decimal GB | .139 | .179 | 6.600 |
| Peak CUDA allocation, decimal GB | 0 | 0 | 10.920 |
| Estimated host rental per 1,000 at median | $0.017 | $0.016 | $0.048 |

The paired improvement for Press over Motif is **8.9 percentage points** in top-one caption matching (95% bootstrap interval +2.6 to +15.6). Press trails SANA-Sprint by 78.6 points (70.8 to 85.4). We resampled 10,000 sets of prompt clusters, keeping the two seeds together and stratifying the overall comparison by corpus. These intervals describe this prompt sample and fixed candidate set.

All runs used the same AMD EPYC 7702 host with an RTX A4000 16 GB at $0.25/hour. CPU renderers used no GPU. SANA-Sprint used BF16 on the GPU. Timings include generation and file writing after model load. Cost extrapolates median serial time, excluding startup, downloads, fitting and evaluation. Host high-water RSS and peak PyTorch CUDA allocation measure different resources. See [timings](confirm/fresh_time.json) and [synchronized reference log](confirm/reference.jsonl).

The evaluators run separately after rendering. OpenCLIP ViT-B/32 scores caption ranking, cosine, seed distance (one minus cosine), similarity to training photos and the LAION linear aesthetic estimate. These measures share an encoder. Faster R-CNN scores category presence at 0.5 confidence on 36 COCO prompts where named classes overlap annotations. All 102 category–seed targets were in the programs. Detection can penalize stylization and cannot verify spatial relations, count or action. Distinct pixels and higher seed distance can reflect irrelevant changes. No human judgments have been collected.

![Eight paired scenes including a missed corgi and an owl rendered as a person](confirm.jpg)

### Where the planner fails

On the confirmation run, direct matches accounted for 63 prompts. The fallback guessed a category on 25 and generated no object on eight. For example, the owl became a person and the corgi got a background alone. The one successful caption rank on an empty scene illustrates why that metric alone can mislead.

| Planner outcome | Motif hits | Press hits | SANA-Sprint hits on the same prompts |
|---|---:|---:|---:|
| Direct noun or alias | 15/126 | 36/126 | 124/126 |
| Inferred noun | 4/50 | 0/50 | 48/50 |
| No subject | 1/16 | 1/16 | 16/16 |

This exploratory split is confounded by prompt difficulty. Even on the direct subset, 90 of 126 Press images miss. More aliases alone would leave a substantial gap. [Recompute this split](reproduce.md#planner-split).

### Where the renderer fails

We rerendered all 270 planned objects from the confirmation set separately on gray, including repeats and inferred subjects. Across 88 prompts with layers, 48 labels were represented. OpenCLIP ranked the intended label against all 80 catalog labels using three text templates. This post hoc test scores the planner's chosen class, even if that choice was wrong.

| Single-object rendering | Top 1 | Top 5 | Median rank |
|---|---:|---:|---:|
| Motif | 58 | 116 | 7 |
| Press outline with pooled lightness | 62 | 119 | 7 |
| Press | 107 | 201 | 2 |
| Press with nonlinear warp disabled | 120 | 213 | 2 |
| Selected source photo cutout, diagnostic only | 198 | 256 | 1 |

Internal tonal contours help. Disabling the nonlinear warp adds another 4.8 points over Press (95% interval +0.7 to +9.1). The rigid variant still allows scaling, aspect changes, rotation and reflection. The photo control has privileged access to a training crop. [Per-layer ranks](nouns.json) · [Category breakdown](panels.json)

![Isolated layer comparisons](panels.jpg)

## Development, ablations and reuse

We inspected the first 96 prompts during development. They include a close paraphrase of an earlier prompt. These results guided design. The second sample above is the confirmation test. [Browse all 2,112 development previews](gallery.zip) or [see a selection](gallery.jpg). Extract each gallery separately and open its own `gallery.html`.

| Development rendering | Caption hits / 192 | Detections / 94 |
|---|---:|---:|
| Pooled mean | 35 | 14 |
| Zero shape coefficients | 33 | 13 |
| Zero appearance coefficients | 31 | 16 |
| Flat | 20 | 4 |
| Continuous tones | 31 | 33 |
| Motif | 35 | 18 |
| Press outline with pooled lightness | 28 | 11 |
| Press with nonlinear warp disabled | 39 | 27 |
| Press | 43 | 23 |
| [Cut](../weave/README.md), photo-based control | 83 | 87 |
| SANA-Sprint | 186 | 91 |

Cut gets much closer to the detector by reusing photographs. In [a local overlap check](blocks.json), 92.4% of its blocks match one of its three source images within the tolerance. The screen compares corresponding 8 × 8 blocks at 128 px after several known source transformations, at luminance RMS below .05. The other methods score 4.9–6.6% **against Cut's donors only**.

A whole-image comparison to 2,056 training photos misses partial reuse. [Layer audit](components.json) compares each of 294 development layers to fitting examples from the same group, aligned by bounding box with either reflection. Median best silhouette overlap is .886 for Motif, .897 for Press and .960 for rigid Press. The chosen Press template was the closest silhouette in 249/294 Press layers, rising to 289/294 when rigid. Median best lightness correlations are .519, .653 and .779 respectively. Less warping improves recognition at a cost in direct source resemblance. SANA-Sprint's full training set is unknown here. These screens cannot establish novelty.

The practical next test is to preserve recognizable internal parts while recombining them across sources. Evaluate recognition and source overlap jointly, and separately measure the planner's coverage on unseen nouns. Reserve fresh prompts for confirmation.

## Sources

[COCO](https://cocodataset.org/) train2017 annotations and captions, validation captions and target annotations, [PartiPrompts](https://github.com/google-research/parti), [reference model](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers). See [photo credits](sources.json), [Cut credits](credits.json), [group IDs](selected.json) and [annotation mapping](contributors.json). COCO annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photos carry BY 2.0 or BY-SA 2.0 as listed. Adapted artwork is distributed under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Changes include cropping, registration, shape and appearance fitting, contour tracing, recoloring, warping and compositing. Keep source and license information with adaptations.
