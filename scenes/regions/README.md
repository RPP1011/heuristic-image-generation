# Learning editable color regions across 79 categories

**Experiment 29** tests how far better foreground appearance can take the existing non-neural text-to-image system. The strongest evidence is for preserving object cues at a fixed number of colors. The results fall well short of one-step SANA-Sprint on complete scenes.

## Run the studio

From this directory on branch `experiment/regions`, run `python build.py` with Python 3.10 or newer and open **region_study.html** in Chromium. The build uses the Python standard library. The page works offline.

- Select a region on the colored map, switch its donor or give it a custom color. Adjust learned detail, change the seed, or export the 1024 × 1024 image and its JSON program.
- Open **Comparisons** to inspect both seeds of every prompt across all seven methods. The gallery uses 256-pixel previews. **Open in generator** reconstructs the selected heuristic scene at full resolution.
- For the CLI, raw scores, refit, timings and blind ballot, see [reproduce.md](reproduce.md).

![Five scenes across all systems, including a missing lighthouse and a blue-eyed dog whose whole body turned blue](scenes.jpg)

## Controlled comparison

We froze [96 prompts and two seeds](prompts.json) before rendering. [Sampling](prompts.py) selects four COCO validation captions for each of 16 named categories, then 16 unrestricted validation captions, skipping previously used images and normalized training caption matches. Sixteen additional authored prompts cover topics such as landscape, style, text and counts. These are challenges, not a random sample. No validation image supplies pixels. We cannot audit the reference model's pretraining overlap.

All seven methods rendered all 192 draws at 1024 × 1024. The comparison used NVIDIA SANA-Sprint 1.6B at one step in bfloat16. Neural networks run only in the independent reference and evaluation scripts. No render was reranked or rejected. The previous renderer here is the contact baseline from the support experiment. The source control places the first registered texture on the same deformed silhouette.

| Appearance | Target detected /128 | Caption retrieved /192 | All required classes /78 | Aesthetic score | Seed distance |
|---|---:|---:|---:|---:|---:|
| Previous | 89 | 72 | 39 | 5.859 | 0.089 |
| Grid | 25 | 56 | 11 | 5.823 | 0.088 |
| Regions | 94 | 76 | 43 | 6.028 | 0.090 |
| Regions with detail | 100 | 77 | 45 | 6.026 | 0.091 |
| Remix | 95 | 71 | 45 | 6.044 | 0.085 |
| Registered source | 111 | 81 | 51 | 6.037 | 0.091 |
| SANA-Sprint | 122 | 184 | 68 | 6.523 | 0.084 |

The [main report](report.json) uses Mask R-CNN ResNet-50 FPN v2 at confidence 0.50 for the named class on the first 64 captions. Retrieval asks whether OpenCLIP ViT-B/32 ranks the original caption first among all 96. Image quality is approximated by the LAION linear aesthetic predictor on that embedding. Seed distance is mean cosine distance between two images per prompt. These measures are imperfect, correlated proxies. Detector misses can reflect unfamiliar rendering styles. A [blind review tool](blind.py) is included. There are no human ratings.

The region and detail model improved target detections over the previous renderer by 8.6 percentage points (95% paired interval −0.8 to +18.0). Most of the gain came from the second eight categories, where detections rose from 50 to 62 of 64. In the first eight they fell from 39 to 38. Caption retrieval improved by 2.6 points (−2.6 to +7.8), while the aesthetic score rose by 0.166 (+0.090 to +0.248). These are exploratory intervals from 10,000 prompt bootstrap resamples keeping the two seeds together, without a correction for multiple comparisons.

The full gap is much larger. For the unrestricted validation set the model retrieved 14 of 32 prompts. On the authored challenges it retrieved 6 of 32, with six background-only draws. SANA-Sprint retrieved all 32 in each set. Even substituting registered source textures only yielded 81 of 192 overall. This control tests texture fidelity under the same layout and silhouettes. It is not a bound on future models.

### Where composition breaks

The [composition audit](composition.json) is exploratory. We manually specified distinct object classes for 39 multi-object prompts after the main evaluation. [The script](composition.py) records the exact subsets, missing labels, failures and threshold sensitivity. It checks listed classes once each, ignoring counts. It also checks 14 prompts about sitting, riding or support using the vertical order of the highest-confidence box centers. This is a weak requirement for those poses and does not establish physical contact.

- The heuristic plans contained every listed class on 74 of 78 draws. Only 45 of 78 rendered images passed the all-classes check, compared with 68 for SANA-Sprint.
- The plans contained both classes on 24 of 28 vertical-order draws. The detector found both in only 10. All ten passed the order check. SANA-Sprint had both detected in 27 and passed the order check in 25.
- Chairs accounted for nine misses among the 24 complete pair plans. Inspect prompts 2, 24, 25, 26 and 27. Several seats are visibly distorted or cropped, even with the registered source. Prompt 27 interprets “glasses” as a wine glass and separates the seated figure from the chair. These failures suggest testing visible support geometry and language binding before adding more surface detail.

## What the model learns

The [region fitter](learn.py) takes three existing views for each of 79 nonhuman categories. It uses the same poses, masks and registered photos as the [views](../views/) and [structure](../structure/) studies. It gets the category and silhouette. It does not get the names of internal parts.

1. Start with foreground pixels on a 144 × 144 raster. Merge four-connected neighbors using [Ward's cost](ward.cpp) on RGB and aspect-adjusted spatial coordinates. Stop when the number of regions matches the number of occupied 6 × 6 grid cells, averaging 294 per view. The grid and adaptive partitions have equal palette counts, **not** equal storage costs.
2. Store each region's mean color in three aligned photographs. The first supplies the normal palette. Remix uses a second palette selected by seed, mixing in 58% of its chroma difference and 22% of its luminance difference. A manual edit can select a donor or an RGB value for one region.
3. Fit 384 normalized 6 × 6 brightness patterns on each of two disjoint sets of categories with twelve rounds of clustering. Reconstruct each category only with the opposite set's vocabulary. All 768 patterns have positive gain in at least ten other classes each. The locations, indices and strengths are still fitted to the original view.
4. The [renderer](regions.js) applies these programs inside the existing shape deformation. The same parser, layout, pose, camera, support pass and backgrounds serve all six heuristics. Human figures and fabrics bypass the substitution. The audit checks that all 192 layouts agree and that inactive substitutions give identical pixels.

The representation retains source-specific boundaries, colors, alpha and spatial detail. It can reconstruct and edit familiar views. It does not infer independent 3D objects or synthesize arbitrary appearances from scratch. The download includes the earlier photo controls and source data.

## Isolated views

![First views with their region maps, grid, regions, detail, remix and registered source](objects.jpg)

The [isolation test](recognition.json) fixes pose and removes language and layout variability. OpenCLIP ranks all 79 class names against each of 237 views in each condition. The last column measures median similarity to the same registered view. It is a direct check for retained source appearance.

| Appearance | Top 1 of 237 | Cosine to source |
|---|---:|---:|
| Grid | 102 | 0.852 |
| Regions | 152 | 0.982 |
| Regions with detail | 151 | 0.987 |
| Remix | 150 | 0.945 |
| Registered source | 170 | 1.000 |

Regions beat the grid by 21.1 percentage points (95% bootstrap interval 14.8 to 27.4, sampling categories with all three views). Adding detail changed this by −0.4 points (−2.1 to +1.3). The clock hands and zebra stripes illustrate what the partition itself encodes. The dog illustrates the cost of inheriting an incomplete view.

On the fitted foreground pixels, mean absolute error per RGB channel on a 0–255 scale fell from 14.81 to 5.77 to 4.99 for grid, regions and detail. This measures reconstruction of the anchors. Only the pattern vocabulary is tested across disjoint categories.

### Do these boundaries correspond to parts?

The [containment check](containment.json) assigns each cell its most common PACO label, including the unnamed remainder. Across 69 layouts in 23 categories, mean intersection over union for named parts fell from 0.719 to 0.683 (paired difference −0.036, 95% interval −0.053 to −0.020). Boundary recall rose from 0.198 to 0.252, but precision fell from 0.060 to 0.053. The regions cut more neighboring pixels apart. They are useful editable patches with no reliable semantic meaning. Registration errors between the color donor and annotated layout can also lower this score.

## Diversity, reuse and cost

All methods produced 192 distinct file hashes. Mean seed distance differed by +0.006 for detail versus SANA-Sprint (paired 95% interval −0.009 to +0.023). Distinct files and two samples cannot establish meaningful diversity.

The [similarity screen](similarity.json) compares each full scene to 1,288 checksum-verified training photographs. Median nearest cosine was 0.719 for detail, 0.717 for remix and 0.770 for SANA-Sprint. For detail, 10 of 192 nearest photos were recorded foreground donors. A composite can reuse local pixels without matching the full photograph. The isolated views above show high source similarity. We cannot infer greater originality than SANA-Sprint or measure its training-set overlap here.

| Warm single-image export | Median | p95 | Host memory | CUDA allocation |
|---|---:|---:|---:|---:|
| Regions with detail | 125 ms | 167 ms | 1.38 GiB | No CUDA |
| SANA-Sprint | 694 ms | 708 ms | 6.08 GiB | 10.17 GiB |

Both timed replays ran sequentially on the same AMD EPYC 7453 host with an RTX A4000 16 GB. Each reproduced all 192 PNG hashes for its method. The heuristic time includes the browser round trip, PNG and JSON transfer. The reference includes synchronized generation and in-memory PNG encoding. Encoders differ. Both exclude model loading and scoring. Host memory is the highest sampled sum of process-tree RSS for the browser workflow, which can double-count shared pages, versus process high-water RSS for the reference. CUDA is peak allocated tensor memory. At the advertised $0.17 per hour, mean export times imply about $0.006 and $0.033 per 1,000 images on this rented host, respectively, excluding setup, idle time and evaluation. This is a runtime estimate, not a billing statement.

## Provenance

The [archive](archive/) includes program traces, scores, detections, reference records, logs and PNG hashes. The [previews](previews/) contain all 192 comparison strips. The [checkpoint](checkpoint/) supplies the learned palettes, labels, codes, gains and patterns. The studio displays source IDs, links and license information. Export the program and pattern credits with adaptations. The inherited COCO photos are under CC BY 2.0 or CC BY-SA 2.0. Photo adaptations here are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the earlier studies for PACO-LVIS masks, COCO and Visual Genome data, and [the pinned reference setup](../reference.sh) for the comparison model.
