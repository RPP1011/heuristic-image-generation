# How much does the learned shape contribute?

**The shape model is editable, but most of the recognition benefit came from retaining a coherent source photograph.** The detector found the requested subject in 71 of 80 single-object draws with the learned deformation and in 71 with an unmodified outline. The earlier method joined two photographic fragments and got 65. SANA-Sprint got all 80. Across all 128 images, the three photographic heuristics each ranked the correct caption first 74 times, versus 122 for SANA-Sprint.

![Five fixed first-seed examples comparing the earlier fragments, intact cutout, learned form and one-step SANA-Sprint](form_examples.jpg)

## Try the experiment

From this directory run `python build.py` and open `form_studio.html` offline. Change the source view or one of five shape directions. Compare the intact source, warped object, poster colors and bare silhouette. Show the program to inspect the selected source, deformation strength and overlap with the original outline. The comparison tab includes all 768 draws, with detector results for the controlled prompts.

[Exact prompts](prompts.json) · [Image results](report.json) · [Held-out silhouettes](shape_results.json) · [Measurements and traces](study.tgz) · [Instructions](reproduce.md)

## Learning and generation

1. [Fit](fit.py) on 296,512 eligible non-person COCO train2017 segmentations, excluding crowds and small masks. For each of 79 categories, favor large connected instances away from image edges with nearby silhouettes and a diversity penalty for repetition. Select three views from photos under license IDs 4 or 5. The 237 views come from 236 images. Keep one masked 256 × 256 WebP texture per view.
2. Find up to 36 neighboring masks from other images by normalized silhouette disagreement, allowing reflection and penalizing aspect difference. Estimate an inverse displacement from each neighboring signed-distance image to the source with classical Farnebäck flow. Compress each field to a 12 × 12 vector grid. Learn the local mean and the first five principal directions of displacement by SVD. These directions capture a median 72.7% of local displacement variance across views.
3. [Sample](forms.js) a view, reflection and five bounded, zero-centered coefficients from the seed. Add 76% of the local mean and constrain the maximum displacement slope to avoid folds. Bilinear sampling warps the color and transparency together. A color modifier shifts luminance around the requested color. Directions are local to a view and can mix features. Text selects a class and sometimes a color. The seed or user controls the new shape parameters. Most descriptive adjectives are ignored.
4. Reuse the [setting](../settings), [human pose](../articulation) and [layout](../relations) models. Each heuristic receives the same predicted background for each prompt and seed. The four new variants use identical views, boxes and reflections to isolate shape and appearance. They fit the natural aspect ratio into the earlier layout box, so comparisons with the earlier renderer also include that change. No neural inference or neural reranking participates in generation.

## Does the model learn category-specific variation?

[Fit validation outlines](oracle.py) to the closest of three source masks in either orientation, using normalized boxes. Try adjusting five coefficients with two passes of coordinate search. Keep the original outline if fitting does not improve it. Compare with the same search using fields from a different category, chosen by a fixed rotation through the sorted vocabulary. This is an oracle test using the actual target mask. Text generation has no such access.

| Model | Mean silhouette IoU on 1,919 validation instances |
|---|---:|
| Closest source view | .688 |
| Adjust with another category’s fields | .720 |
| Adjust with its own fields | .729 |

The own-category gain over the original outline is .041, with 95% category bootstrap interval [.037, .045]. The gain over the other-category control is only .009 [.005, .012]. Most of the improvement is consistent with generic deformation. This comparison changes both the local mean and directions and does not disentangle specific physical parts.

## Image study

We froze 20 pairs of single-subject prompts that change the noun while preserving the rest of the sentence, eight prompts naming two targets, and 16 randomly sampled COCO validation captions. We removed exact normalized training-caption matches before rendering. None of the 64 texts exactly overlaps the prior five scene studies after normalization. The controlled prompts deliberately use supported classes. They are a narrow diagnostic. No claim is made about overlap with external models' training data.

Each method rendered two seeds at 1024 × 1024. Seeds are shared within contrast pairs and across generators. Matching numbers do not couple the random processes. One-step SANA-Sprint 1.6B used a separate process. [Faster R-CNN](detect.py) checked the images for the named classes at confidence .5 without seeing the prompt. The multi-object test requires both expected categories. It does not check counts, spatial order, pose or scale. The 16 natural captions have no manual detector targets. [OpenCLIP ViT-B/32](../relations/score.py) ranks each image against all 64 texts.

| Method | Single detected /80 | Both detected /16 | Detected and top caption /96 | Natural top caption /32 | Overall top caption /128 |
|---|---:|---:|---:|---:|---:|
| Earlier fragments | 65 | 10 | 55 | 11 | 74 |
| Source cutout | 71 | 13 | 57 | 14 | 74 |
| Solid silhouette | 8 | 0 | 4 | 8 | 29 |
| Poster colors | 41 | 2 | 32 | 13 | 67 |
| Learned form | 71 | 13 | 53 | 14 | 74 |
| SANA-Sprint | 80 | 13 | 91 | 30 | 122 |

Paired bootstrap intervals retain both seeds and both sides of each of the 20 single-subject contrasts. The detection gain for learned forms over earlier fragments was 7.5 percentage points, 95% interval [−3.8, 18.8]. Against intact cutouts it was zero [−5, 5]. At detector thresholds .3 and .7, learned forms got 74 and 64 hits respectively, versus 72 and 66 for intact cutouts. The detector is trained on photos and may strongly penalize stylization.

**Context can still fool the scorers.** The solid silhouettes got 31/40 paired caption assignments despite only 8/80 requested subjects detected. A correct assignment just means that the sum of the caption similarities beat the swapped sum. The learned forms got 39/40. In eight of their 80 single-subject images the detector also reported the alternative category at .5 confidence or higher. See the supplied traces and every draw before interpreting a rank as full adherence.

## Appearance and reuse

| Method | Text cosine | Aesthetic proxy | Seed distance | Median generation time | p95 |
|---|---:|---:|---:|---:|---:|
| Earlier fragments | .267 | 5.71 | .123 | 70.5 ms | 134.6 ms |
| Source cutout | .261 | 6.03 | .143 | 19.3 ms | 28.1 ms |
| Solid silhouette | .235 | 5.28 | .072 | 23.2 ms | 35.6 ms |
| Poster colors | .259 | 5.91 | .140 | 27.6 ms | 36.2 ms |
| Learned form | .262 | 5.95 | .138 | 23.4 ms | 33.2 ms |
| SANA-Sprint | .318 | 6.61 | .065 | 863.8 ms | 925.7 ms |

The LAION linear aesthetic proxy and seed cosine distance use the same OpenCLIP features. Differences can reflect style or identity changes. There is no human preference study. All 128 PNGs per method had unique hashes. Yet the learned forms reuse just 99 source IDs for 160 non-person placements, with a median **.939 silhouette IoU to their own source** before reflection and placement. The cutout and learned versions differ by a median RGB RMSE of about 35 levels within overlapping masks, measured without realigning the warp. That change cannot establish new texture synthesis. The model remains strongly source-dependent.

The bicycle retains grass through the wheels. The dog is upright despite the request for a lying pose. The bus view contains passengers, and the table renderer can introduce unrelated food. These are significant failures of segmentation, view selection and scene composition. A more useful target than additional deformation directions is generating the internal parts, materials and pose that make an object identifiable without its original pixels.

## Timing and attribution

The initial CPU and reference batches partially overlapped. For timing, [rerun sequentially](timings.py) on every fourth prompt, first seed, batch size one, same AMD EPYC 7443 host with RTX 2000 Ada 16 GB. All 96 replayed PNGs matched their recorded hashes. The table uses only that 16-image sample per method. Timings exclude startup, encoding, transfer and scoring. Browser drawing can defer raster work. Peak sampled summed process-tree RSS was 801 MB for learned forms. SANA used about 6,657 MB host high-water RSS and 10,920 MB peak CUDA allocation. Memory accounting differs. The canvas generator requested no CUDA work. The complete rental, including fitting, downloads and judging, cost roughly $0.07 at $0.24/hour before any additional fees.

[COCO](https://cocodataset.org/#download) supplies captions, masks and the adapted source views. [Visual Genome](https://visualgenome.org/) supplies inherited layout data. Original source licenses are CC BY 2.0 and CC BY-SA 2.0. Flickr author names were available for 190 of 237 views. The remaining records include the image ID, original URL, photo page link and license. The studio exports those credits with each program. Keep them with exported images. Foreground adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
