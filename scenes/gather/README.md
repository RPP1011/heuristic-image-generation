# Gather

[Offline studio ZIP](gather_studio.zip) · [Reproduce the experiments](reproduce.md) · [Primary measurements](report.json) · [Prompt set](prompts.json)

**More realistic spacing did not reliably produce more recognizable images.** The new group operation improved retrieval on captions with words like *herd*, *several* and *two*. A simple grid did about as well. On isolated count prompts the previous renderer was better. One-step SANA-Sprint still led across all three sets.

![Two and four backpacks, four and two dogs and a natural caption about boats, first seed](scenes.jpg)

The first backpack pair shows the problem. The learned scale and spacing can make the objects too small for the frame. In the last row, several boats are reduced to a sailboat and a few lines. A grouping operation cannot always recover from a missing subject.

## Try it

Open the extracted studio HTML and enter “Four zebras with a field in the background.” Change the arrangement seed to keep the subjects and setting. Reduce the minimum separation to let the original group overlap. The drawing program lists the count cue, support, selected clusters, mixing weight and member coordinates. PNGs are 1024 × 1024. Save the program alongside the PNG for source credits.

The [lab builder](explore.py) adds two experimental options and the ability to move and resize members. Use **Compare** to toggle two versus four with the same seed. Select **Edit** to adjust that example. Drag near a member or select one and use the arrow keys. The editor marker is excluded from the exported PNG.

## How it works

1. The [fit](fit.py) groups non-crowd COCO train2017 boxes by image and category. It records frequencies for counts two through six, with larger counts binned at six. For geometry it uses groups of exactly two through six and filters very small or degenerate configurations.
2. Remove translation and overall scale. Sort members by horizontal position. Each contributes center coordinates and longest side relative to the largest member. Deterministic clustering fits up to ten configurations per category and count with at least 16 examples, plus a pooled model for each count. There are 91,696 eligible training groups and 2,001 prototypes across 322 tables.
3. The [generator](gather.js) selects one eligible group. A number or pair cue can set an exact count. Otherwise a plural or collective phrase sets a lower bound and a count histogram supplies a likely count. These language rules are hand-written. They can attach a number to the wrong noun. If a subject has no learned geometry for that count, the pooled distribution supplies it.
4. Draw two cluster centers according to their support, interpolate up to 22% toward the second and optionally mirror. Push centers apart for 22 iterations and fit the result to the group frame. The scale, orientation and position of each arrangement are inspectable. Posed prop interactions remain with the [earlier renderer](../habitat/). The group operator does not solve multi-person contact.
5. Render with the existing stroke, pose, texture and scenery engines. The four group variants share the same member programs and background for every input. Only placement, size and the resulting depth order can differ. Habitat uses its original foreground parser, so comparisons against Habitat include changes to member selection.

The inference pipeline is non-neural. SANA-Sprint and the CLIP-based metrics run in separate processes after prompts are selected. No evaluation model selects the rendered output.

## Do learned groups resemble real arrangements?

The [geometry test](geometry.py) compares 64 draws per category and count with 3,960 held-out groups in 2,543 COCO validation images. The **energy score** is the mean distance to a target minus half the mean pairwise distance between predictions. Lower is better. Distances use log horizontal and vertical spread, variation in relative size, log nearest-neighbor separation and mean overlap estimated from centers and longest sides. The last quantity is a proxy for overlap.

| Geometry | All | People | Other categories |
|---|---:|---:|---:|
| Regular grid | 0.790 | 0.772 | 0.795 |
| Pooled categories with separation | 0.575 | 0.570 | 0.576 |
| Category fit before separation | **0.522** | **0.482** | **0.534** |
| Gather with separation | 0.549 | 0.559 | 0.546 |

The category fit with separation improved over the pooled version by 0.0254 (95% image bootstrap interval 0.0203 to 0.0305). Separation made the geometry less faithful, especially for people. This test uses known categories and counts. It cannot evaluate parsing or perceived quality.

## End-to-end comparison

The primary set includes 24 matched noun pairs, two seeds each, changing only “Two” to “Four”. Habitat already produces the requested number of layers for every one of these examples. There are also 24 COCO validation captions selected for count or group words and 24 without that filter. We inspected the prompt selection and extended the operator to people and sketch categories before rendering. Treat these and the initial PartiPrompts check as development results.

Each entry counts images for which CLIP ViT-B/32 ranked the requested caption first among all 96 captions.

| Method | Count pairs /96 | Collective /48 | Random /48 | Total /192 |
|---|---:|---:|---:|---:|
| Habitat | 51 | 3 | 14 | 68 |
| Grid | 48 | 11 | 14 | 73 |
| Pooled | 34 | 9 | 14 | 57 |
| Raw category fit | 36 | 11 | 14 | 61 |
| Gather | 38 | 10 | 14 | 62 |
| Repair only, exploratory | 51 | 9 | 14 | 74 |
| SANA-Sprint | 86 | 43 | 48 | 177 |

On the collective subset the change from Habitat to Gather was +14.6 percentage points (95% interval +4.2 to +27.1). On the count pairs it was −13.5 points (−27.1 to −1.0). Intervals use 10,000 resamples of prompts or matched subjects with both seeds kept together. They are exploratory and unadjusted for multiple comparisons.

The stricter number contrast asks whether the correct caption beats the alternative count for **both images** at the same seed. Habitat and Gather both passed 34/48 trials, Grid passed 32/48 and SANA-Sprint passed 41/48. This is a caption preference test. CLIP is an imperfect judge of object count.

## Which part of placement matters?

The [visibility audit](visible.py) replays the 96 count images per heuristic method and captures foreground alpha before compositing. It measures coverage at 256 × 256 and computes the remaining contribution of each layer after subsequent layers cover it. Shadows are excluded. This measures rendered layers, not human recognition.

| Method | Mean foreground coverage | Images with a member less than half visible | Correct choice between two counts /96 |
|---|---:|---:|---:|
| Habitat | 27.6% | 0 | 82 |
| Grid | 22.1% | 0 | 80 |
| Pooled | 10.3% | 0 | 77 |
| Raw fit | 13.2% | 5 | 77 |
| Gather | 11.9% | 0 | 82 |
| Close framing | 16.6% | 20 | 72 |

Three exploratory tests followed the primary results.

- [Same sizes, grid centers](positions.py) replaces only the center coordinates of Gather members. Exact program comparisons check that the layer order, scales and appearances stay fixed. Top-1 retrieval was 41/96 versus 38/96 with the learned centers. The difference for learned minus grid centers was −3.1 points (95% interval −14.6 to +8.3). Both scored 82/96 on the two-caption choice.
- [Close framing](focus.js) enlarges small members toward a shared size and alternates separation with boundary clamping for isolated groups. It improved mean alignment from 0.258 to 0.264 but left 20/96 images with a severely obscured member. Top-1 retrieval was 37/96. This mode remains an optional diagnostic.
- [Repair](repair.js) compares the requested group size to the number of matching objects already in Habitat’s drawing program. It keeps Habitat when the count matches or the operation is unavailable. [The decision test](repair.py) checks program equality before reading scores. It preserved the previous result on every controlled count prompt. Inferring the right group from an open caption is harder.

## Generalization

Four previously unused rows from each of twelve PartiPrompts categories were evaluated with two seeds per row. The image below shows the first seed of the first sampled row per category. The separate [COCO replication](holdout.json) uses 96 unfiltered captions drawn after freezing the main group operation. The two sets have different retrieval pools. The repair rule was added after the initial main test, before scoring these secondary tests.

| Correct caption ranked first | Habitat | Gather | Repair | SANA-Sprint |
|---|---:|---:|---:|---:|
| 48 PartiPrompts, 96 images | 26 | 28 | 28 | 89 |
| 96 fresh COCO captions, 192 images | 67 | 64 | 65 | 182 |

Gather changed 16/96 [PartiPrompts images](broad.json) and 24/192 [COCO images](unseen.json). On the latter the change relative to Habitat was −1.6 percentage points (95% interval −4.7 to +1.6). The observed gain on group captions did not generalize to unfiltered captions. The new operation remains experimental.

![Selected success and failure of framing](examples.jpg)

For “two runners crossing the finish line together” (PartiPrompts row 1100), Habitat drew two lines. Gather added two people and the correct caption moved from rank 12 to 1 on the first seed and from 9 to 1 on the second. Both people still float above a mismatched surface. For “Two backpacks.” all three renders ranked first despite the tiny subjects in Gather. These selected cases illustrate why the ranking cannot replace visual review.

![One example from each PartiPrompts category, with shared seeds](broad.jpg)

## Quality, diversity and runtime

All 192 primary outputs per model were generated at 1024 × 1024. Measurements use the same RunPod machine with an AMD EPYC 7542 CPU and NVIDIA L4 GPU at $0.69 per hour. Each timed pass uses one image at a time after model loading. The two passes ran sequentially. CPU Chromium exported PNGs through Playwright with base64 decoding. One-step BF16 SANA-Sprint ran on the GPU with CUDA synchronization and Pillow PNG compression level 1. Different codecs and compute paths prevent a pure model-speed comparison.

| Main test | Gather | SANA-Sprint |
|---|---:|---:|
| Mean CLIP alignment | 0.2445 | 0.3029 |
| LAION aesthetic proxy | 4.48 | 6.54 |
| Mean CLIP distance between seeds | 0.138 | 0.090 |
| Median RGB distance between seeds | 0.244 | 0.223 |
| Median distance to closest other prompt | 0.130 | 0.203 |
| Median / p95 latency including PNG export | 310 / 422 ms | 700 / 713 ms |
| Sampled or peak process RSS | 0.83 GB | 6.57 GB |
| Peak CUDA allocation | None | 10.92 GB |
| Exact PNG replay | 192/192 | 192/192 |

Gather RSS sums a worker and child processes, which can double-count shared pages. The reference uses the process high-water mark. GPU tensor allocation excludes driver overhead. The aesthetic and alignment proxies share an encoder. No human votes entered the results. A [blinded review tool](blind.py) is included.

Both models produced 192 unique PNG digests. Neither had another prompt within 0.01 normalized RGB RMS at 32 × 32. Variation can come from mistakes. These comparisons cannot establish novelty relative to training originals. The heuristic generator explicitly reuses transformed fragments of training photos. Four primary Gather images had no foreground object. The results fall well short of general text-to-image parity.

## Sources

- [Backdrop photo credits](../habitat/sources.json) and [foreground credits](../fusion/sources.json) list authors, links and [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) terms. Adaptations include masking, resizing, inpainting, quantization, warping, recoloring and blending. Preserve applicable credits when sharing.
- [COCO](https://cocodataset.org/) captions, masks, boxes and keypoints and [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches by Google and contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The renderer uses adapted strokes, group statistics, layouts, word counts and shapes.
- [PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip) and [LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) are used only for benchmarking. Exposure to evaluation prompts by the reference model and evaluator is unknown.
