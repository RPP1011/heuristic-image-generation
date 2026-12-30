# Can the same foreground inhabit different places?

Changing only the setting raised first-choice caption matches from **51 to 82 out of 128**. Averaging away the learned vertical information got 85, a statistically inconclusive difference. The gain came mostly from the designed place contrasts. **On 16 randomly sampled captions with two seeds each, the neutral background got 17/32 and the new renderer got 16/32.** One-step SANA-Sprint got 32/32 there and 128/128 overall.

![Neutral, colors only, learned scene and one-step SANA-Sprint for five prompts](setting_examples.jpg)

## Try it

Run `python build.py` here and open `setting_studio.html`. No packages, downloads or GPU are needed once you have the checkout. Try the beach example and enter “a busy city street” in **Change the setting only**. Inspect material scores, change the seed, export a 1024 × 1024 image with its program or open the comparison tab for all 640 previews.

[Reproduction](reproduce.md) · [Exact inputs](prompts.json) · [Validation](validation.json) · [Image results](report.json) · [Coefficients and validation records](model.tgz) · [Scores, traces, digests and timings](study.tgz)

## What changed

The previous [articulation experiment](../articulation) drew a figure on a neutral gradient. The earlier [context experiment](../context) stitched bands of donor photos together. Here, the setting learner uses **captions and panoptic annotations only**. No background photograph, neural feature or neural generator is used. The existing foreground still relies on a fixed vocabulary, a pose atlas, vector drawing and encoded photo fragments for props.

1. [Prepare](prepare.py) the COCO 2017 panoptic maps. Subsample each map at 48 × 48, discard images with less than 25% labelled background and count pixels in six horizontal bands. Keep 32,000 shuffled training images and 4,300 eligible validation images. Split by image ID.
2. [Fit](fit.py) a linear model to 160,083 training captions. Learn 108 coefficients per word for 18 material groups and six bands. Binary indicators for the 1,800 most frequent words predict visible fractions relative to the training mean. Ridge penalty is 35. Store coefficients in thousandths, zeroing magnitudes below four after rounding.
3. [Generate](environment.js) by summing the matching word effects, clipping negative or near-zero predictions and deriving an interior or exterior, a ground surface, horizon and distant layers. Hand-written selection rules, colors and procedural drawing primitives turn the scores into trees, buildings, roads, waves, peaks, floors or furnishings. The renderer has no learned depth, camera, light transport or horizontal geometry. The “flat” control averages the six estimates per material before executing the same rules.
4. Composite the unchanged foreground. The analysis checks equality of all 128 foreground programs across all four non-neural methods. For the 20 place pairs at each seed, neutral renders are byte-identical across both captions. Three unsupported open prompts generate backgrounds alone. All remain in the results.

## Does the model predict material positions?

On 21,511 validation captions, select the dominant material per band and compare against the most frequent mapped material in the annotations. Weight by mapped area, average within each image, then average images equally. The second metric is the sum of squared errors between normalized predicted and observed shares, aggregated the same way. Neither is pixel segmentation accuracy.

| Prediction | Dominant material | Squared error |
|---|---:|---:|
| Training mean for each band | 20.4% | .668 |
| Caption with vertical position removed | 44.6% | .516 |
| Caption with six separate bands | 54.1% | .436 |

The full predictor gains 9.5 percentage points over averaged positions, 95% bootstrap interval [9.0, 10.1] across validation images. This improvement did **not** translate into better caption matching after rendering. The final conversion into a few hard choices can discard information.

## End-to-end comparison

64 frozen prompts, two fixed seeds per prompt, one 1024 × 1024 image per method and seed. The first 40 are 20 designed place contrasts, with identical seeds within each pair. Eight more are open requests. Sixteen COCO validation captions were randomly sampled without filtering for our vocabulary. Normalized exact matches to training captions were excluded. The validation captions can share image IDs with the material diagnostic. We have no guarantee about the external models' training sets. This study emphasizes place changes and cannot establish general parity.

| Method | Matched pairs /40 | Single image vs alternative /80 | Places /80 | Open /16 | Random /32 | Top 1 /128 |
|---|---:|---:|---:|---:|---:|---:|
| Neutral | 20 | 40 | 31 | 3 | 17 | 51 |
| Colors only | 36 | 55 | 47 | 4 | 17 | 68 |
| No vertical position | 40 | 74 | 63 | 5 | 17 | 85 |
| Learned scene | 40 | 73 | 61 | 5 | 16 | 82 |
| SANA-Sprint 1.6B, one step | 40 | 80 | 80 | 16 | 32 | 128 |

The external [scorer](../relations/score.py) uses OpenCLIP ViT-B/32 after rendering. Pair assignment compares the sum of correct similarities to the swapped sum. Ties within 1e−6 get half credit. All 40 neutral pairs tied. The next column independently compares each image to the paired texts. The last four columns require the original prompt to rank first among all 64. Numeric seeds are shared across methods, which use different random processes.

The full renderer gains 24.2 percentage points over neutral (95% interval 13.8 to 33.8) and 10.9 over colors alone (2.5 to 19.2). The difference versus averaged positions is −2.3 points (−7.6 to 2.4). Intervals resample 44 independent prompt designs with replacement, retaining both seeds and both sides of every contrast.

**False positives matter.** Prompt 42 asks for a fox in a snowy pine forest. Both learned scenes were ranked first even though no fox was drawn. Prompts 45 and 46 also have no recognized foreground. Counting those six draws as misses lowers the full score to **80/128**, including just **3/16** open draws. This partial audit still misses incorrect interpretations such as a glass lighthouse becoming a wine glass. The birds over the sea and bicycle on the sidewalk show another limitation. Subjects can have the wrong scale or appear to float. Human judgments, object completeness and semantic novelty are still unresolved.

| Method | Text cosine | Aesthetic proxy | Seed distance | Unique PNGs |
|---|---:|---:|---:|---:|
| Neutral | .241 | 4.91 | .100 | 83 |
| Colors only | .254 | 5.16 | .097 | 121 |
| No vertical position | .269 | 6.06 | .090 | 128 |
| Learned scene | .266 | 6.10 | .088 | 128 |
| SANA-Sprint | .322 | 6.73 | .078 | 128 |

The LAION linear aesthetic predictor and seed cosine distance use the same OpenCLIP features. These are correlated proxies. Exact SHA-256 uniqueness is a duplicate check only. Across 128 draws the foreground used 123 distinct photo sources in 244 fragment placements. Foreground reuse, limited attributes and unmeasured training-set similarity preclude a novelty claim. Neither scores nor reference outputs feed generation or seed selection.

## Resources

Both sides ran sequentially on one AMD EPYC 7443 host with an RTX 2000 Ada GPU, batch size one. Browser timings cover JS planning and canvas drawing, which can defer raster work. SANA timings cover the synchronized pipeline call. Both exclude startup, PNG serialization, transfer and evaluation. The generator requests no CUDA work. Peak sampled browser process-tree RSS and reference high-water process RSS have different accounting.

| Method | Median | p95 | Approx. host RSS | Peak CUDA allocation |
|---|---:|---:|---:|---:|
| Neutral | 58 ms | 117 ms | 929 MB | Unmeasured |
| Colors only | 59 ms | 122 ms | 733 MB | Unmeasured |
| No vertical position | 65 ms | 132 ms | 736 MB | Unmeasured |
| Learned scene | 65 ms | 134 ms | 717 MB | Unmeasured |
| SANA-Sprint | 936 ms | 950 ms | 6,380 MB | 10,920 MB |

Approximate rental for the whole study was $0.11 before other fees. That includes the first machine at $0.34/hour, which completed CPU fitting but failed CUDA initialization. Its trial outputs were discarded. The fitted archive was checksum-verified on the second machine at $0.24/hour. All reported image timings and scores are from that second machine.

## Data and credits

[COCO](https://cocodataset.org/#download) provides captions, segmentation and the earlier foreground inputs. The inherited relationship estimator uses [Visual Genome](https://visualgenome.org/). The studio records the original CC BY 2.0 and CC BY-SA 2.0 source links and credits. Foreground adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep the program JSON with exported images. SANA-Sprint uses the pinned [reference script](../reference.sh) and a separate process.
