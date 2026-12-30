# Can objects and scenery share the same light?

Shared lighting makes time of day easier to control. It leaves the random-caption score unchanged and reduces the aesthetic score. One-step SANA-Sprint leads by 96 correct caption matches in 192 trials.

Experiment 33 tests scene integration with the [previous scene planner](../frames). The renderer uses a ground plane estimated from silhouettes, time-dependent illumination and a shared light direction. The heuristic pipeline uses no neural networks. SANA-Sprint and neural scoring models run separately.

![The same five programs under four lighting controls](lighting.jpg)

These are the first five subjects in the paired set at the first seed, with the time phrase removed. A row uses the same text, objects, positions and materials throughout. Only the atmosphere control changes. [Photo credits](light_sources.json).

The parked car shows a limitation. The lighting and shadow change, but the body is still misshapen and the wheels are missing. The sailboat is difficult to distinguish from a rock. Lighting cannot recover lost structure.

## Run it

```sh
cd scenes/world
python build.py
```

Open **world_study.html** for the generator, comparisons and traces. **world_studio.html** omits the evaluation records. The browser needs no server or GPU service. The [reproduction guide](reproduce.md) covers the CLI, Node, refitting and full evaluation.

Try “A lone horse standing in a grassy meadow.” with seed 32175. Choose **Shared ground and light**, then change **Atmosphere** between daylight, overcast, sunset and night. Switch the light from left to right. Export program JSON to inspect the selected color statistics, estimated horizon, support points, projected shadow coefficients, source IDs and any near-surface occlusion.

## How it works

- [learn.py](learn.py) uses repeated instances of a category in COCO train2017 to estimate how apparent height varies with the vertical position of its base. With equal-height objects on level ground, the bottom coordinate follows an approximate line in projected height. Each usable image contributes its smallest and largest height pair. The model keeps median slope and horizon estimates for 72 categories with at least eight samples. Different real sizes, posture and camera tilt can break the assumption.
- At draw time [world.js](world.js) reads the lower contour of a downsampled transparent foreground. It skips likely airborne, held or supported objects, blends class estimates with the existing scene horizon, then limits the plane relative to the lowest visible points. Surface detail uses noise in back-projected coordinates. This changes the surroundings and preserves the foreground geometry.
- Lighting statistics come from 512 training photos, 128 per condition. Captions supply weak labels. The fit measures luminance percentiles, mean upper and lower colors and luminance changes at three scales. The shader uses the luminance, upper color and shortest-scale detail values. [world_model.json](world_model.json) stores aggregate parameters. [statistics.json](statistics.json) contains per-photo summaries and checksums.
- Time-word matching, the warm and cool tints, sun placement, vignette, highlight strength and surface rules are hand-written. A directional transform projects the foreground silhouette as a soft shadow. Selected surfaces reflect it. Small marks can cross the lower edge to approximate grass, snow or water. The layer has no hidden 3D surface model. Nearby overlapping objects can cast part of one another’s silhouettes.

## Main comparison

[96 prompts](prompts.json) × two seeds × six methods at 1024 × 1024. The [sampler](prompts.py) makes 16 authored pairs that vary only in lighting phrase, 40 random COCO validation captions, 16 validation captions mentioning lighting or weather and eight authored open challenges. It excludes listed earlier evaluation images and normalized captions, the preceding 1,024-image plan audit and exact normalized training captions. The test emphasizes lighting. Reference pretraining overlap is unknown.

All methods receive the same text and integer seed on each draw. Paired captions share seeds. Changing the words can change a planner's scene. The separate control above holds the plan fixed. In the main test, across all five heuristic methods for a given text and seed, the stored objects, links and original setting must match. The four new methods also check a fingerprint of the same foreground before lighting. The previous renderer provides the control. The reference is one-step SANA-Sprint 1.6B in BF16.

| Mode | Operation |
|:--|:--|
| Previous | Unmodified frame renderer |
| Ground | Ground plane, surface detail, projected shadows, reflection and near-surface occlusion |
| Light | Shared illumination of the existing scene and foreground |
| Background | New ground and lighting on the environment alone, retaining the existing foreground |
| Shared | All effects together |
| SANA-Sprint | Independent text-to-image reference |

![First seeds for five prespecified indices](scenes.jpg)

Previews above are indices 0, 1, 3, 32 and 88. The viewer includes all 1,152 thumbnails. Top 1 is the number of renders for which OpenCLIP ViT-B/32 ranks the intended caption first among all 96. Two-way choice compares the intended caption to its lighting counterpart on 64 renders, giving half credit to ties. Both correct counts subject-seed combinations where the scorer prefers the right caption for both images. The LAION aesthetic proxy and between-seed CLIP cosine distance are separate diagnostic measures. No human votes were collected.

| Method | Top 1 /192 | Paired /64 | Random /80 | Lighting /32 | Open /16 | Two-way | Both correct /32 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Previous | 62 | 21 | 29 | 8 | 4 | 46.9% | 0 |
| Ground | 66 | 25 | 29 | 8 | 4 | 50.0% | 0 |
| Light | 83 | 43 | 26 | 10 | 4 | 90.6% | 26 |
| Background | 87 | 45 | 28 | 10 | 4 | 89.1% | 25 |
| Shared | 91 | 45 | 29 | 12 | 5 | 92.2% | 27 |
| SANA-Sprint | 187 | 64 | 75 | 32 | 16 | 100.0% | 32 |

| Method | Aesthetic | Diversity | Detected /216 | Day brighter /16 | Sunset warmer /16 |
|:--|--:|--:|--:|--:|--:|
| Previous | 6.230 | 0.074 | 165 | 3 | 6 |
| Ground | 6.239 | 0.072 | 175 | 7 | 6 |
| Light | 6.024 | 0.072 | 164 | 16 | 16 |
| Background | 5.970 | 0.077 | 171 | 16 | 16 |
| Shared | 6.035 | 0.073 | 170 | 16 | 16 |
| SANA-Sprint | 6.693 | 0.081 | 210 | 16 | 16 |

We listed [supported subjects](targets.json) from the text before rendering, omitting unsupported classes and collapsing repeated instances. Detected counts these class occurrences at Mask R-CNN ResNet-50 FPN v2 confidence ≥0.50. A detector can penalize darkness and illustration style. A detection alone cannot establish correct contact or spatial relationships. Day brighter and sunset warmer compare mean sRGB luma for daylight versus night and red minus blue for sunset versus overcast. Neither heuristic guarantees realism.

**The gain is concentrated in lighting contrasts.** Shared gains 29 top-ranked captions over Previous. The 16 authored pairs account for 24 of those gains. On random validation captions both methods match 29 of 80, versus 75 for SANA-Sprint. The aesthetic proxy decreases by 0.195 (95% interval −0.286 to −0.110). On this evidence Shared is a useful edit option and a poor substitute for general image synthesis.

Across all images the top-1 change is +15.1 percentage points (95% interval +9.9 to +20.8). Removing the authored pairs leaves +3.9 points (−2.3 to +10.2). Shared versus Background alone gives +2.1 points (−1.6 to +6.3) overall. [Analysis](analyze.py) uses 10,000 bootstrap replicates, retaining both seeds together and resampling matched pairs together. The combined estimate fixes the fraction of paired prompts. Intervals are descriptive, without multiple-comparison corrections. See the [full report](report.json).

The combined procedure adjusts 151 horizons with a median absolute change of 104.5 pixels across all 192 images. It activates 207 of 210 candidate contact points across 152 images, adds 74 reflections and draws 78 near-surface occlusions. These counts record what the program did. They do not verify geometric accuracy.

## Did the planner include the subject?

The [subject audit](subjects.json) finds 212 of the 216 target class occurrences in the object lists. The two omissions are a dining table and a TV, each at both seeds. Of 46 missed detections for Shared, **42 have a planned box**. Eleven subjects are detected only with Shared when comparing to Previous, and six only with Previous. Ground alone has the most detections of the heuristic methods at all three thresholds tested.

The detector misses 20 of 71 planned subjects with boxes covering less than 5% of the canvas and 22 of 141 with larger boxes. Area uses the largest clipped box of that class before occlusion. These are descriptive comparisons. A class can be in a program yet look wrong or be hidden. The detector may also fail on a recognizable drawing. Run `python review.py` after building and open **subjects.html** to see all 216 cases with the planned boxes and detection scores.

The audit covers only supported nouns. Consider the blue mug in the bottom row above. The renderer supplies a blue object and a shadow but puts the mug on a street, losing the striped tablecloth. The bicycle is missing the wall it should lean against. Large gaps in scene content can persist even when a subject is recognized.

## What do the learned profiles contribute?

The planner changes object records in all 32 same-seed contrasts when the time phrase changes. To isolate lighting, [counter.py](counter.py) removes that phrase and sets the atmosphere directly. Each contrast has identical scene content and foreground fingerprints. The images are scored against the original captions. These are exploratory controls on the same 16 subjects.

| What varies between the two images | Two-way /64 | Top 1 /64 |
|:--|--:|--:|
| Nothing, pooled profile and daylight rules | 32 | 23 |
| Learned profile alone, daylight rules | 43 | 32 |
| Hand-written rules alone, pooled profile | 56 | 41 |
| Rules with the opposite fitted profile | 45 | 33 |
| Full system applied to background only | 54 | 41 |
| Full system | 57 | 45 |

The constant control gives identical PNGs within pairs. Half credit for ties yields 32. Varying only the fitted statistics improves two-way choice by 17.2 percentage points over that control (95% bootstrap interval +7.8 to +28.1). With the rendering rules active, adding the learned profiles to the pooled baseline gains just 1.6 points (−4.7 to +7.8). The rules carry most of this signal. The full system gets both images right for 25 of 32 subject-seed combinations. See [fixed scenes](intervention_report.json) and [factorial controls](profile_report.json).

## Preventing an edit from moving the subject

We added **Separate lighting words first** after observing the layout changes. This optional policy sends the original caption to the lighting selector and strips common lighting phrases before scene search. For example, “A bicycle leaning against a brick wall on a quiet street in bright daylight.” becomes “A bicycle leaning against a brick wall on a quiet street.” for planning. The model still infers daylight. Use the same seed and change the suffix to “at night.” to see the difference.

The policy preserves all 32 paired scene plans and foreground fingerprints while changing all 32 final images. It matches 92 of 192 captions, a gain of one over Shared (95% interval for the difference −3.6 to +5.7 points). All 80 random-caption outputs stay byte-identical. These [post hoc results](factored_report.json) demonstrate edit control on a small family of phrases. They cannot establish a general gain in image quality. Stripping a word can alter meaning, for example in “night market.”

## Runtime and resources

Sequential, batch-one replays on the same RunPod host with an Intel Xeon Gold 6342 and one RTX A5000 24 GiB. Each timed draw ends with PNG bytes in process memory. Chromium also returns the JSON program. Initial model loading, disk writes and evaluators are excluded. Each replay verified all 192 PNG hashes.

| Method | Mean ms | Median ms | p95 ms | Host GiB | CUDA GiB | Cost per 1,000 |
|:--|--:|--:|--:|--:|--:|--:|
| Shared, Chromium CPU | 372.5 | 370.0 | 471.8 | 1.31 | No CUDA | $0.0279 |
| SANA-Sprint, CUDA | 508.3 | 502.5 | 530.7 | 6.12 | 10.17 | $0.0381 |

The rental rate was $0.27/hour. Costs extrapolate continuously busy time on that host, without setup, fitting, benchmarking or storage. The CPU method does not require a GPU rental. Host memory is sampled total process-tree RSS for the browser run (shared pages may be counted twice) and the process high-water mark for the reference. CUDA is peak PyTorch allocation, excluding non-PyTorch overhead.

A browser check of the subject review page ran briefly on the host during the reference replay. File transfers and monitoring also ran on the host. These timings describe one configuration, including different PNG encoders and transfer paths. They do not measure best achievable throughput for either method.

## Reuse and verification

Both Shared and SANA-Sprint produced 192 distinct PNGs. Between-seed embedding distances use just two samples per caption. The [similarity screen](similarity.py) compares each image with 1,288 verified training photographs from the foreground and fabric libraries. The median, 95th percentile and maximum nearest-photo cosines are 0.712, 0.766 and 0.830 for Shared and 0.769, 0.875 and 0.943 for SANA-Sprint. In four Shared draws the nearest image is a source named by the object program. Matching visual style or subject matter can raise this score. The heuristic renderer explicitly reuses adapted photo material, and this limited gallery cannot establish originality or measure overlap with the reference training corpus.

A clean build reproduced both HTML files and the numeric reports. All 192 Previous images also match the unmodified frame studio. [Browser checks](smoke.py) reproduced 60 primary PNGs and exercised the study, mobile layout and editing controls offline. The [reproduction guide](reproduce.md) includes a blind ballot for future comparisons.

The renderer supports 80 foreground categories and a limited range of settings. This experiment does not establish broad compositional accuracy, human preference or parity with SANA-Sprint. A useful next test would keep the subject fixed and vary the surface or local structure the text asks it to touch. A mug on a tablecloth and a bicycle against a wall need different geometry and texture at the point of contact.

Photo adaptations in the heuristic examples are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep the exported program JSON with images for source attribution. It lists the original photographs and authors with COCO codes 4 ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)) and 5 ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)). Sources are cropped, transformed, recolored and composited. See also the viewer’s source links and [lighting example credits](light_sources.json).
