# 55 · Splice with registered textures

**Can we make recognizable objects from pieces of different examples?** Splice aligns two segmented training examples, cuts through compatible regions and combines the fragments. It preserves much more recognizable detail than [Press](../motif/README.md). It still reuses substantial local texture. It has no model of what a dog does at a poker table, how a rider sits on a bicycle or which way a head should turn.

This revisits [the earlier Splice experiment](../splice/README.md), which assembled 128 px brightness ranks across 56 classes. Here we align 192 px color textures using optical flow across 80 classes, sample pairs from seven examples per view and measure object recognition separately from scene matching. Both studies find extensive local reuse. Their prompt sets and reuse metrics differ, so their raw scores are not directly comparable.

[Inspect 270 individual objects](objects.zip) · [Compare all 1,536 scenes](gallery.zip) · [Full-size examples with editable programs](examples.zip) · [Reproduce the experiment](reproduce.md)

Unzip the first two archives separately. Open `objects.html` to see aligned sources, slide the color overlay to inspect the join, compare variants and filter failures. Open `gallery.html` for the 96 new prompts with both seeds. Both pages run offline.

![Interactive source comparison and six renderings](objects.jpg)

## Draw and edit

Use Linux, Bash and Python 3.10 in `scenes/splice55` on the [experiment/splice55 branch](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/splice55). Keep the sibling `motif` directory. The environment script assembles the three parts of the 19 MB texture archive, links the earlier models and adds their code to the Python search path.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
python draw_scene.py 'A black dog next to a red chair' --seed 3761 --out scene.png
python draw_scene.py --replay scene.json --layer 0 --swap --share .65 --position .29 .56 --out edit.png
python draw_scene.py 'A corgi in a field' --engine stage --out field.png
bash smoke.sh
```

The output is a 1024 × 1024 PNG and a sibling JSON with the scene, both source IDs per layer, transformations, seam, requested and observed contributions, digest and credits. Keep them together. The share request biases the split. Moving the boundary to a low-cost path changes the realized share. Layer positions use normalized coordinates from the upper left. Replay recomputes the seam deterministically from the selected donors and parameters. [draw_scene.py](draw_scene.py) supports `--case 42 --second` to rerender a benchmark prompt.

## The main result

All methods received identical prompts and seeds. The 96 new prompts comprise 48 PartiPrompts and 48 COCO validation captions. Each got two renders at 1024 × 1024, batch size one. We froze the rendering code and model digests before sampling. The one-step reference is the pinned BF16 SANA-Sprint 1.6B pipeline. See [freeze record](frozen.txt), [prompts](holdout.json), [results](results.json) and [per-image scores](fresh_scores.json).

| Measure | Press | Splice | Stage | SANA-Sprint |
|---|---:|---:|---:|---:|
| Correct caption ranked first out of 96 | 29/192 | 46/192 | 47/192 | 179/192 |
| PartiPrompts / COCO hits | 13 / 16 | 14 / 32 | 13 / 34 | 90 / 89 |
| Image–text cosine | .219 | .224 | .223 | .315 |
| Aesthetic proxy | 5.34 | 5.14 | 5.12 | 6.61 |
| Named, annotated categories detected | 23/116 | 102/116 | 100/116 | 110/116 |
| All categories, multi-category cases | 0/32 | 21/32 | 20/32 | 27/32 |
| Mean distance between two seeds | .115 | .176 | .177 | .090 |
| Unique PNG digests | 192 | 192 | 192 | 192 |
| Nearest training photo cosine, median / p95 | .723 / .782 | .720 / .805 | .723 / .801 | .738 / .864 |
| Median / p95 ms including PNG | 225 / 272 | 244 / 358 | 244 / 343 | 592 / 606 |
| Peak host RSS in GB | .181 | .193 | .196 | 6.696 |
| Peak allocated GPU memory in GB | 0 | 0 | 0 | 10.920 |
| Host rental per 1,000 at median | $0.017 | $0.019 | $0.019 | $0.046 |

Splice improves caption ranking by **8.9 percentage points** over Press (paired 95% bootstrap interval +2.6 to +15.6) but trails SANA-Sprint by **69.3 points** (60.4 to 77.6). Detection rises 68.1 points over Press while the aesthetic proxy drops 0.20 (interval −0.30 to −0.11). Restoring photographic texture may help a detector trained on photographs. There is no evidence here for broad quality parity.

**Recognizable objects are only part of prompt adherence.** For a post hoc comparison, keep the 64 COCO image pairs where the detector found every tested category in both Splice and SANA-Sprint. Splice matched the caption in 25, SANA-Sprint in 61. This selection favors images the detector understands. The [calculation](reproduce.md#conditional-caption-check) cannot isolate the cause of a miss.

![Fixed prompt indices from the new test. The bicycle is pink, but nobody is riding it.](gallery.jpg)

Case 74 asks for a woman walking next to a man riding a pink bike. The planner merges repeated references to people. The image has one person and an empty bicycle. Case 02 asks for seven dogs. A six-copy limit truncates the count, and the grid leaves the table apart from the dogs. Case 14 asks for a blue circle and gets a person. The fallback can be actively misleading. The reference also makes mistakes, including wheels on the supposedly wheel-less truck in case 26.

## What helped

The following comparisons use the same 192 prompt–seed pairs. They separate the effect of using photographic fragments from the effect of choosing a particular boundary.

| Rendering | Correct caption | Detections | All categories in multi-category cases |
|---|---:|---:|---:|
| Press, previous vector model | 29 | 23 | 0 |
| Single, first donor without registration | 48 | 103 | 21 |
| Blend, registered 50/50 average | 42 | 91 | 14 |
| Straight, registered with a straight split | **54** | 102 | 21 |
| Splice, registered with optimized split | 46 | 102 | 21 |
| Words, Splice with noun expansion | 46 | 101 | 21 |
| Stage, Words with pair placement | 47 | 100 | 20 |

**The simpler straight cut won this sample.** The paired caption difference for Splice minus Straight was −4.2 points (interval −7.3 to −1.0). These are exploratory comparisons without a multiple-comparison correction. We retain Splice as the original primary arm. Straight is a candidate for independent replication.

The WordNet extension changed ten prompts. It correctly maps pickup to truck but can interpret “aviator glasses” as a person. It left seven prompts with no foreground and matched four of the 20 affected images, the same count as Splice. The layout model changed 11 prompts and moved hits from five to six on their 22 images. Its placement statistics do not encode actions.

## What the program learns and what it copies

1. [bank.py](bank.py) uses 1,638 segmented examples from 1,487 credited COCO train2017 images. Each of the previous 234 shape groups has seven examples. It records texture, masks and pair affinities based on silhouette overlap, aspect ratio, color and source quality. It checks both horizontal orientations. The archive contains actual cropped image content. Generation is offline and uses no neural network.
2. [splice.py](splice.py) samples a pair using these scores and seeded noise. It registers signed distance fields toward a shared shape with classical optical flow and adjusts color statistics. Dynamic programming finds a path on a 96 × 96 grid that penalizes color mismatch, sharp detail, silhouette disagreement and deviation from a requested area split. The result mixes high-frequency detail across a narrow boundary and low frequencies across a broader one. Shape comes from the two warped distance fields. This is a geometric partition. The program has no explicit labels for heads or limbs.
3. [compose.py](compose.py) adds optional WordNet noun translations and relative layout statistics from training boxes. Pair estimates require at least ten observations and shrink toward the default placement for sparse pairs. [The base planner](../motif/motif.py) still chooses among 80 categories and seven procedural settings.

### Isolated object test

We reused the previous 270 planned layers across 88 prompts, including wrong guesses. A frozen OpenCLIP evaluator ranks 80 noun labels for each normalized layer on gray. The score measures agreement with the **planned class**. It says little about whether the plan is appropriate. [Per-layer results](nouns.json) · [Summary and paired intervals](panels.json)

| Method | Top 1 / 270 | Top 5 / 270 | Median closest silhouette IoU | Median strongest lightness correlation |
|---|---:|---:|---:|---:|
| Press | 107 | 201 | .909 | .623 |
| Rigid Press | 120 | 213 | .962 | .721 |
| Single | 211 | 264 | .963 | .949 |
| Blend | 185 | 242 | .895 | .649 |
| Straight | 201 | 261 | .899 | .599 |
| Splice | 199 | 260 | .899 | .600 |

Splice improves isolated recognition by 34.1 points over Press (25.4 to 42.5). The single-donor control has higher recognition and much stronger correlation to one source. Splice versus Straight is inconclusive here (−0.7 points, interval −4.0 to +2.3).

### Novelty audit

In the new scenes, 308 of 310 Splice layers assign each donor at least a quarter of the fine-detail mask. Median first-donor share is 49.2%. Searching all 1,487 whole photos finds a selected source as the nearest neighbor for 30/192 Splice images and 54/192 Single images.

A [local audit](ownership.json) reveals substantial reuse hidden by whole-image measures. Before final tint, pose and compositing, **86.0%** of interior 9 × 9 neighborhoods match either registered, color-adjusted donor within RGB RMS error of 3 on the 0–255 scale. The larger matching source alone covers 51.4% on average. The corresponding two-source rate is 85.4% for Straight and 0.13% for Blend. This measures transfer from the transformed sources. It does not imply that pixels are identical to the original photographs. Lower correlation with one donor does not establish novelty.

## Measurement limits

The AMD EPYC 7352 host with one RTX 4000 Ada 20 GB rented for $0.28/hour. Press, Splice and Stage used CPU only. The reference used the GPU. Primary arms ran sequentially with no batching. Times start after model loading and end with PNG export. Cost estimates exclude provisioning, fitting, downloads and scoring. Auxiliary arms ran concurrently, so their times are excluded above. [Timing records](fresh_time.json) · [Reference timings](reference.jsonl)

OpenCLIP ViT-B/32 supplies the caption and similarity metrics and features for a LAION linear aesthetic head. Seed distance is one minus cosine and can reward irrelevant changes. Faster R-CNN scores category presence at 0.5 on 40 COCO captions whose words match annotations. A category only counts once per image. These tests cannot validate count, spatial relations or intent. The evaluators run separately from generation. The [label-hidden review](review.py) has no human votes yet.

A useful next comparison would combine the [Tandem](../tandem/README.md) action and pose controls with these registered textures. Hold the nouns fixed, vary the action and measure whether contact and pose change in the requested direction. Keep Straight and an unarticulated control, with local reuse measured alongside recognition.

## Credits

[Photo sources](../motif/sources.json) include authors, original URLs, BY or BY-SA 2.0 licenses and hashes. [Selected annotations](../motif/selected.json) and [image mapping](../motif/contributors.json) identify training examples. [COCO](https://cocodataset.org/) annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photo adaptations are distributed under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Changes include segmentation, compression, registration, recoloring, cutting and compositing. Keep attribution with exported files. [WordNet license](WORDNET-LICENSE) · [PartiPrompts](https://github.com/google-research/parti) · [SANA-Sprint weights](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers).
