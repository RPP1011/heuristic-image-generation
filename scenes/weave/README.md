# Weave and Cut · How much comes from a training photo?

Experiment 53 tests whether a phrase can select a coherent scene and whether a non-neural renderer can change that scene without losing the subject. The best evidence here is for **source selection and compositing**. A large share of the apparent gain comes from preserving recognizable source layouts. The system is still far behind SANA-Sprint at following diverse prompts.

[Offline replay kit](replay.zip) · [Patch inspector](inspector.zip) · [All eight initial methods](gallery.zip) · [Interactive boundary viewer](boundary.zip) · [CLI and reproduction](reproduce.md)

Unzip the patch inspector and open `hydrant.html`. Select a frequency band and move over the image. Four outlined patches contribute to the point under the cursor. The boundary viewer opens as `viewer.html`. It displays the two guides, the actual cut path, the matched single-source control and the reference for both seeds on every prompt.

![Examples on the first seed with the previous renderer, Weave, Relay and SANA-Sprint](examples.jpg)

The training bank contains 29,892 images with captions. The [planner](plan.py) builds a sparse term index, scores a new sentence and samples three different sources. The [renderer](weave.py) uses only numerical image operations, training annotations and seeded choices. Neural networks are confined to evaluation and the reference run. No learned image encoder, text embedding, neural reranker, denoiser or neural upscaler participates in generation.

## Broad test

All methods use the same [96 previously unused prompts](holdout.json) and two fixed seeds, one output per seed at 1024 × 1024. There are 48 PartiPrompts sampled across categories and 48 natural COCO validation captions. Prompt retrieval asks whether OpenCLIP ranks the given text first among **all 96 texts** for that image. Parti and COCO split the same ranking by corpus.

| Method | Prompt first /192 | Parti /96 | COCO /96 | Cosine | Aesthetic proxy | Objects /128 | All on multi-class /36 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Tandem](../tandem/README.md) | 48 | 15 | 33 | .219 | 4.41 | 98 | 14 |
| Bag · word scoring | 90 | 30 | 60 | .251 | 5.17 | 89 | 14 |
| Weave · phrase scoring | 91 | 27 | 64 | .254 | 5.11 | 81 | 12 |
| Small · 32 px guide | 38 | 16 | 22 | .231 | 3.30 | 25 | 0 |
| Guide · no patch synthesis | 92 | 27 | 65 | .240 | 4.52 | 101 | 22 |
| Retrieval · source photo | 96 | 25 | 71 | .244 | 5.76 | 109 | 24 |
| Relay · replace setting | 85 | 25 | 60 | .252 | 4.81 | 83 | 12 |
| SANA-Sprint · one step | 188 | 96 | 92 | .317 | 6.66 | 120 | 28 |

* **Source selection matters.** Weave gains 22.4 percentage points over Tandem on prompt retrieval (paired 95% interval +12.5 to +32.3). It loses 13.3 points on object detection (−25.0 to −2.0). The gap to SANA-Sprint is still 50.5 points on retrieval (42.2 to 58.9).
* **Little evidence favors the phrase bonus.** The top-ranked eligible guide changes on 53 of 96 prompts. After sampling, the two policies choose the same guide for only 73 of 192 images. Weave gains one retrieval hit over Bag (+0.5 points, interval −6.8 to +7.3). The tiger prompt above ranks a yin-yang symbol highly and loses the main subject. “A shiba inu” has no matching term and uses the flagged fallback.
* **Texture changes the appearance and can hurt recognition.** Compared to the enlarged 128 px Guide, the patch bands raise the aesthetic proxy by 0.59 (interval +0.53 to +0.65) and reduce object detection by 15.6 points (−24.6 to −7.5). With only 32 px of structure the system often loses the subject. Direct retrieval remains competitive with the full pipeline.

[Summary](summary.json) · [Per-image scores](fresh_scores.json) · [Detections](fresh_boxes.json) · [Source and detail comparison](ablation.jpg)

## Inspectable operations

1. **Rank.** Lowercase tokens, remove common words, normalize a small set of inflections and synonyms, and count support across the training captions for each image. Both policies weight rare terms and caption agreement. Phrase mode additionally rewards adjacent content words and joint support within a caption. “Adjacent” is measured after stop-word removal, which can erase relations. The algorithm has no general parser. It uses five accessible candidates per policy in this study. Seeded score perturbations choose three distinct photos.
2. **Build the guide.** Center-crop the first source, reduce it to 128 × 128, quantize each channel in steps of eight, then apply a small, smooth seeded warp. Shift the color distribution toward the other two sources using bounded quantile matching. This operation preserves much of the original spatial structure.
3. **Synthesize missing bands.** At 256, 512 and 1024 px, compare overlapping neighborhoods with low-pass donor patches using luminance, contrast and local cosine-transform coefficients. A k-d tree supplies four candidate matches. Seeded selection picks one. Transfer only its high-frequency luminance residual and combine patches with a tapered window. The donors supply about half of the patch positions each. Mean band RMS falls from 6.63 to 5.96 to 1.58 intensity levels. A 1024 px canvas can still look soft.
4. **Change the setting.** [Relay](relay.py) groups annotated subjects, preferring those named in the text. It moves the group into one of the two other scenes, removes conflicting instances by inpainting, and blends the group before decoding. It changes 148 images and falls back to Weave on the other 44. The group can be irrelevant or poorly scaled. The diagnostics include the skipped cases.

## A second layout, then a matched control

I tested two more variants after seeing the primary results. They use the **same prompts**, adding 384 images to the original 1,536. The results are follow-up diagnostics.

[Cut](cut.py) tests every ordered pair from the same three sources in both orientations. Dynamic programming finds a low-cost seam on a 64 × 64 grid. It favors color continuity, penalizes crossing training masks, and rewards keeping named subjects. Each photo must cover at least one quarter of the unblended canvas. Cut smooths the boundary at two scales on a 256 px guide and synthesizes the remaining bands at 512 and 1024. In 26 of 192 images the selected pair omits the initial guide altogether.

![Selected pairs and results from Relay, Cut and SANA-Sprint](cut.jpg)

The bird and table in the final row illustrate a useful recombination. The hydrant row contains too many hydrants, and the canal row splices mismatched views. A detector can reward the added subject even when the scene fails as a whole. [Toggle the seams](boundary.zip) to compare every pair.

Cut detects 116 of 128 target classes, compared with 81 for Weave and 120 for SANA-Sprint. Several things changed together, including the higher-resolution guide and weaker palette transfer. To isolate the second layout, [Solo](paired.py) runs the same search and then uses only the higher-ranked of the two selected spatial sources. It preserves the warp, resolution, palette strength and both texture donors. Every timed Cut output had to reproduce the first Cut run byte for byte.

| Method | Prompt first /192 | Parti /96 | COCO /96 | Aesthetic proxy | Objects /128 | All on multi-class /36 |
|---|---:|---:|---:|---:|---:|---:|
| Solo | 89 | 25 | 64 | 5.48 | 107 | 23 |
| Cut | 99 | 32 | 67 | 5.00 | 116 | 26 |
| SANA-Sprint | 188 | 96 | 92 | 6.66 | 120 | 28 |

The [matched difference](matched.json) in retrieval is +5.2 points (95% interval −1.0 to +11.5). The change in detection is +7.0 points (−0.8 to +16.2). Both gains remain uncertain. The aesthetic proxy falls 0.48 (−0.61 to −0.36). Mean cosine to the nearest cached photo drops from .934 to .825, but large regions still derive from the inputs. These results favor keeping Cut experimental.

## How much does the output reuse?

A new PNG digest can hide a near-copy. The [comparison](extended.json) checks which training photos remain recognizable. It uses the same three selected photos for Weave, Relay, Cut and retrieval. For Tandem and SANA-Sprint these are controls selected from the prompt, with no claim they were training sources for those models.

| Method | Selected photo nearest /192 | Mean nearest cosine | Mean best structural similarity | Mean local matches to one source | Mean local matches to any source |
|---|---:|---:|---:|---:|---:|
| Direct retrieval | 192 | .998 | 1.000 | 100.0% | 100.0% |
| Weave | 185 | .872 | .954 | 75.0% | 75.4% |
| Relay | 164 | .806 | .731 | 61.1% | 72.0% |
| Cut | 165 | .825 | .652 | 57.2% | 92.5% |
| Tandem | 7 | .691 | .194 | 3.8% | 5.3% |
| SANA-Sprint | 49 | .733 | .185 | 3.8% | 5.1% |

**Whole images.** [OpenCLIP search](reuse.py) compares every render with the 601 cached training photos. The first column counts cases where the nearest neighbor is any of the three selected photos. For Weave the primary guide alone ranks first in 183 of 192 cases. The structural measure is the average best luminance SSIM over the three sources with and without the known guide transforms, evaluated at 128 px. These scores describe this cache. They cannot establish novelty relative to unknown training data.

**Local reuse.** [The block audit](partial.py) divides the 128 px luminance image into 256 blocks. A match requires RMS error below .05 on a 0–1 scale at the corresponding location in the original center crop or a replayed guide warp. It includes the known Relay displacement as an extra comparison to source one with invalid edges excluded. The single-source column takes the highest fraction from one photo per image. The final column allows a different source per block. Uniform areas can match by coincidence, and other transforms can defeat this test.

Cut reduces reliance on any **one** photo while raising the fraction of blocks accounted for by the **set**. The local audit is especially important for a renderer designed to splice regions. Even the 192 distinct Weave outputs depend strongly on the chosen photo. The same guide was selected for both seeds on 48 prompts. Mean OpenCLIP seed distance was .050 for that group and .336 for the other 48. Changing the retrieved subject can increase diversity while undermining prompt fidelity.

## Reading the metrics

OpenCLIP ViT-B/32 scores alignment, ranking and seed variation. The LAION linear aesthetic predictor shares that encoder. Faster R-CNN at confidence .5 checks [named, annotated classes](fresh_targets.json) for 42 COCO captions, giving 128 class trials over 84 images. The multi-class column requires all targets on the 36 images with at least two classes. Detection misses stylized images and gives no guarantee of correct attributes, counts or relations. The [review tool](review.py) can collect human comparisons. The reports contain no human judgments.

Differences use paired bootstrap resampling with 10,000 draws. Both seeds stay together. Full-set comparisons preserve 48 prompts from each corpus. Class trials cluster by prompt. These are exploratory intervals with no multiple-testing adjustment. The two follow-ups reuse prompts after development and need independent replication.

## Latency and resources

All rows use the same RunPod host at $0.28 per hour. Generation used the CPU for our methods. SANA-Sprint 1.6B used the RTX 4000 Ada Generation in BF16 with one inference step, batch one and CUDA synchronization. Timing starts after loading, includes the first sample and PNG export, and uses one image per call. Weave, Cut and Solo recompute rankings on the CPU with their training images already cached. Solo also runs the seam search for the matched comparison.

| Method | Median / p95 | Max host RSS | CUDA allocated | Rental per 1,000 at median |
|---|---:|---:|---:|---:|
| Tandem | 383 / 547 ms | 1.15 GB | — | $0.030 |
| Weave | 1116 / 1527 ms | 0.40 GB | — | $0.087 |
| Cut | 1128 / 1424 ms | 0.40 GB | — | $0.088 |
| Solo | 1192 / 1529 ms | 0.40 GB | — | $0.093 |
| SANA-Sprint | 593 / 606 ms | 6.69 GB | 10.92 GB | $0.046 |

The [primary runs](fresh_time.json) were sequential, as were the later [Cut](cut_timing.json) and [Solo](solo_timing.json) runs. CPU diagnostics with four workers were excluded. Timing includes output transfer in the browser baseline. Browser RSS sums the controller and children and may count shared pages twice. The other rows use process high-water RSS. CUDA allocation counts tensors. Costs omit model setup, fitting, image downloads, evaluation and idle time. The estimates are specific to this host. Feeding cached sources to a single process is faster than a cold CLI call that has to fetch and attribute photos.

## What to change next

The indexed photographs are carrying most of the scene structure. Two plausible tests follow from the failures above. First, require a planner to represent the requested head noun and relationships before ranking backgrounds. Measure that on fresh mismatched subject–context pairs. Second, learn a distribution over coarse shape and layout variables shared across many scenes, and sample those variables without taking a spatial grid from any one photo. Keep retrieval as an explicit control. Evaluate local reuse against every contributing source along with prompt accuracy and visual coherence.

## Data and credits

[Credits for the study](credits.json) include the title, photographer, source URL, license and image digest. The [index](bank.zip) is based on [COCO](https://cocodataset.org/) training captions and metadata. COCO annotations are used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photographs retain their [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. The renderer crops, resizes, warps, recolors, mixes and retextures photos. Weave, Relay and Cut photographic adaptations here are shared under CC BY-SA 2.0. Preserve the credits, changes and license with each export. The [Tandem documentation](../tandem/README.md) lists its earlier source banks and sketch licenses.

[PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [torchvision](https://github.com/pytorch/vision) and the [LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) supply test prompts, the reference and external evaluators. See the [reproduction guide](reproduce.md) for commands, file formats and version pins.
