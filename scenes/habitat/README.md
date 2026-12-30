# Habitat

[Open the offline generator ZIP](habitat_studio.zip) · [Reproduce the tests](reproduce.md) · [Main results](report.json) · [Prompt list](prompts.json)

**Changing a setting is easier than composing a convincing scene.** In 46 of 48 matched trials an external evaluator preferred the correct full caption for both pictures when offered just the two alternatives. It named both the subject and the setting correctly in both pictures in only 16 trials. SANA-Sprint achieved 48 and 26 respectively. The comparison is still far from parity.

![First two matched pairs and first setting-related COCO caption, first seed](scenes.jpg)

Try `A truck with a beach in the background.` at seed `169198545`. Change the setting to kitchen and toggle the source map. The truck, including its surface and shape, stays fixed. The beach has visible rectangular seams and the truck has no plausible contact with the ground. In the COCO example, the generator reduces a herd of sheep to one animal.

## What the generator learned

The [fit](fit.py) starts with hand-written lists of anchor words for 40 settings. Two or more anchor hits across a training image’s captions assign it a label. For each setting the fit retains up to 200 words associated with that label using smoothed log lift discounted for low support. For example, *appliances*, *cabinets* and *dishwasher* emerged as kitchen cues even though the only kitchen anchors were *kitchen* and *kitchens*. These are learned associations to supplied categories.

The [scene engine](habitat.js) isolates the setting in a phrase of the form “with … in the background”. Otherwise it reads the complete prompt. It adds a direct-name bonus to the five highest word contributions with diminishing weights. A seed picks a setting if there are no positive cues. The foreground comes from [Inlay](../inlay/) and has the same program across all five heuristic variants.

For each setting the checkpoint stores four 120 × 120 photos with annotated objects masked and inpainted. A seeded shuffle assigns the 25 tile positions to sources in counts of 7, 6, 6 and 6. Over 850 proposed swaps, simulated annealing searches for neighbors that agree in color near their shared boundary. The renderer blends across seams and can mirror the backdrop. All tiles come from the corresponding position in a photo. This preserves some sky and ground structure but leaves inconsistent perspective, low effective resolution and fragments of the original scenes.

The renderer runs offline on CPU. Training and inference use no neural models. The SANA-Sprint baseline and the CLIP-based evaluators run separately.

## Main test

Each cell below counts images whose prompt ranked first among **all 96** captions by OpenAI CLIP ViT-B/32. Two seeds were used per prompt. The first group has 24 pairs with identical nouns and seeds and a changed setting. The other groups use new COCO validation images, first with a setting word filter then without. The second sample excludes previously selected images.

| Method | Setting swaps /96 | COCO with setting words /48 | Random COCO /48 | Total /192 |
|---|---:|---:|---:|---:|
| Inlay, no learned backdrop | 23 | 6 | 16 | 45 |
| Random setting | 27 | 2 | 2 | 31 |
| Chosen setting reduced to 6 × 6 colors | 41 | 10 | 15 | 66 |
| Shuffled tiles before optimization | 78 | 15 | 9 | 102 |
| Habitat | 83 | 16 | 7 | 106 |
| SANA-Sprint, one step | 96 | 45 | 44 | 185 |

Inlay and the random-setting control return identical pixels for both members of each pair. They can get at most half of those captions right. The setting test heavily favors an engine that can parse the template. In 92 of 96 controlled draws the chosen setting had a direct name match.

For a second test CLIP selects a subject from 24 names and a setting independently from 24 names. Each trial uses a common seed and two settings. The last column requires four correct decisions.

| Method | Subject /96 | Setting /96 | Both /96 | Both on both images /48 |
|---|---:|---:|---:|---:|
| Inlay | 80 | 2 | 1 | 0 |
| Random setting | 72 | 1 | 1 | 0 |
| Colors | 80 | 5 | 3 | 0 |
| Shuffled tiles | 78 | 47 | 38 | 9 |
| Habitat | 78 | 61 | 53 | 16 |
| SANA-Sprint | 95 | 71 | 70 | 26 |

The [paired bootstrap](analyze.py) resamples subjects, keeping their settings and both seeds together. Optimized tiles increased joint success over the shuffle by 15.6 percentage points per image (95% interval +8.3 to +25.0). Across the full mixed test, the gain in retrieval was 2.1 points (−3.6 to +7.8). This is weak evidence for a general benefit. Intervals use 10,000 draws and are exploratory, without multiple-comparison correction.

Removing the foreground reduced subject recognition to **2/96** and raised setting recognition to **72/96**. This checks whether the evaluator can recover the subject just from context. The [audit](audit.json) also measures color jumps on the rendered backdrop. Average absolute channel differences in the seam bands fell from 9.80 to 7.38 on a 0–255 scale, a smaller change than the internal matching cost suggests. Smoothness can also reflect blur.

## Does the learned vocabulary help?

The [anchor control](cues.py) gives each supplied anchor a weight of one, leaving the direct-name bonus, fallback, foreground and patch renderer intact. This comparison ranks the 48 natural COCO captions together with 48 new PartiPrompts, so the competing texts differ from the main test.

| Caption source | Anchor top 1 /96 | Learned top 1 /96 | Mean change in cosine similarity and 95% prompt bootstrap interval |
|---|---:|---:|---:|
| COCO | 22 | 24 | +0.0043 [+0.0001, +0.0085] |
| PartiPrompts | 15 | 12 | +0.0061 [+0.0009, +0.0117] |

Learning associations slightly raised average text similarity. It did not reliably improve identification of the specific caption. See the [per-image records](cues.json).

## Generalization

The [PartiPrompts test](broad.json) scores four prompts per category with two seeds each. The first seed of the first sampled prompt per category appears below. Retrieval uses only these 48 competing captions.

| Method | Top 1 /96 | Mean alignment | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|
| Inlay | 14 | 0.1984 | 3.89 | 0.099 |
| Habitat | 16 | 0.2232 | 4.20 | 0.129 |
| SANA-Sprint | 94 | 0.3222 | 6.51 | 0.111 |

![One row from each PartiPrompts category with the same seeds for Inlay, Habitat and SANA-Sprint](broad.jpg)

Adding scenery leaves the foreground mistakes intact. For example, for “corgi pizza” (row 766) Habitat places a dog and pizza side by side. The reference integrates the dog into the pizza. On row 357 the parser chose a screwdriver and a bridge for a Renaissance portrayal of the Virgin Mary. Two prompts produced no foreground objects for either seed. Resolving entities, binding their relationships and making the composition physically coherent are still open problems.

## Can the generator decide when to skip the background?

After the first random-caption result we fixed one rule. Use Habitat only when a supplied anchor appears in the input. Otherwise use Inlay. We drew [96 additional validation captions](holdout.json) from previously unused images without filtering for settings. Both models saw the same captions and seeds. The rule chooses between the two deterministic programs before rendering and cannot see the scores.

| Top 1 among 96 captions | Inlay | Habitat | Switching rule | SANA-Sprint |
|---|---:|---:|---:|---:|
| Anchor present, 90 images | 12 | 36 | 36 | 83 |
| Anchor absent, 102 images | 26 | 23 | 26 | 98 |
| All 192 | 38 | 59 | 62 | 181 |

The [rule](dispatch.py) improved retrieval over Inlay by 12.5 percentage points (95% prompt bootstrap interval +6.3 to +19.3). Its advantage over Habitat was inconclusive at +1.6 points (−3.1 to +6.8). It reduced average CLIP alignment from 0.2330 to 0.2292 and the aesthetic proxy from 4.65 to 4.39. Habitat remains the default.

Only 70 image keys in [dispatch.json](dispatch.json) had rank one for **either** Inlay or Habitat. Even choosing the winner after scoring every seed could reach at most 70/192 using these two outputs. The next experiment should change which objects get drawn and how they interact. A better switch cannot close this gap.

## Quality, variation and cost

The main test uses 192 outputs per method at 1024 × 1024. Timings are separate batch-one replays, warm after loading, through delivery of PNG bytes in memory. Chromium runs on CPU with Playwright transfer and base64 decoding. SANA-Sprint runs one BF16 step with synchronized CUDA and Pillow compression level 1. The codecs and CPU/GPU paths differ. Both used the same RunPod host with an AMD EPYC 7702 and one NVIDIA RTX A4000. The advertised pod rate was $0.25/hour.

| Main test | Habitat | SANA-Sprint |
|---|---:|---:|
| CLIP alignment | 0.2608 | 0.3186 |
| LAION aesthetic proxy | 4.47 | 6.72 |
| Mean CLIP distance between seeds | 0.134 | 0.083 |
| Median RGB distance between seeds | 0.212 | 0.220 |
| Median RGB distance to closest other prompt | 0.189 | 0.201 |
| Median / p95 latency | 275 / 346 ms | 693 / 701 ms |
| Sampled or peak process RSS | 0.89 GB | 6.63 GB |
| Peak CUDA tensor allocation | None | 10.92 GB |
| Exact PNG replay | 192/192 | 192/192 |

RSS for Habitat is sampled across the Chromium worker and children during the original render. Shared pages may be counted twice. The reference uses the process high-water mark. GPU allocation excludes driver overhead. Text similarity and the aesthetic regressor share an encoder and can be biased. No human preference data was collected. A [blind review tool](blind.py) is included.

All 192 outputs per model had unique PNG digests. Neither had another prompt within 0.01 normalized RGB RMS at 32 × 32. For the isolated backdrops the median RMS to the closest of their four masked sources was 53.93 on the 0–255 scale, with a minimum of 28.64 after undoing mirroring and reducing to 120 × 120. This narrow check cannot rule out copying patches or establish novelty against training data. The pipeline explicitly reuses photo fragments. More distance can reflect noise or an incorrect setting.

## Data and credits

- [Backdrop photo credits](sources.json) and [foreground photo credits](../fusion/sources.json) include source links, authors and [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) terms. Photos were cropped or resized, masked, inpainted, quantized, warped, recolored or blended. Preserve applicable credits on redistribution.
- [COCO](https://cocodataset.org/) captions, masks, boxes and keypoints and [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches by Google and contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The generator uses adapted strokes, layouts, word counts and shapes.
- [Google Research PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip) and [LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) for benchmarking only. Held-out here refers to these experiments and the specified data splits. Exposure by the reference model or the evaluator is unknown.
