# A paired test of scene composition

Can a non-neural renderer do more with a caption than arrange cutouts? Adding a setting improves image–caption matching over the previous studio system. The experiment still falls far short of SANA-Sprint on visual quality. Training photos supply nearly all the foreground detail. Rebuilding that detail from other photos produces rough textures.

![First three held-out prompts rendered with and without context, with rebuilt texture, and by SANA-Sprint](scene_rows.jpg)

Run `python viewer.py` in this directory with Python 3.10+ and open `scene_study.html`. All **546** previews are included. No training data, packages or GPU are needed to build this viewer. It shows the original prompts, both seeds, methods, program traces, failed requests and photography credits.

## Experimental design

[Fixed prompts](prompts.json) · [Sampling code](prompts.py) · [All render plans](plans.json) · [Measurements](summary.json) · [Individual scores](scores.json)

- We set 24 new prompts in four groups before fitting the renderer and sampled another 24 captions from COCO val2017, one per image. Exact normalized training captions are excluded. COCO validation images were never loaded into the renderer. Earlier work used aggregate validation caption statistics, so this is an in-domain comparison. These prompts are now public and should be treated as development data for subsequent experiments.
- We used eight separate development prompts to inspect and improve donor quality. We then froze the primary methods, rendered two fixed seeds per prompt at 1024 × 1024, and saved every draw. Matching numeric seeds does not synchronize the random processes. A separate environment ran [SANA-Sprint 1.6B](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), one step, bfloat16, same host. Its images and all neural evaluation features are excluded from our generator.
- Three prompts failed to produce a supported subject on either seed. They concern a city reflection, a porcelain lighthouse and takeout food. The main table compares the other 45 prompts, 90 images per method. Partial or incorrect interpretations still count. SANA-Sprint rendered all 96. Across all 96 trials, treating a refusal as a miss, the Scene method had 67 correct first-choice captions and SANA-Sprint had 95.
- External [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-B/32 QuickGELU OpenAI weights score each finished image against all 48 captions. First choice measures whether the caption used to generate it ranks highest. The [LAION linear aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) operates on the same normalized image features. These are correlated proxies. Neither establishes human preference, correct spatial relationships or realism. Seed distance is one minus image cosine similarity, so unrelated or failed interpretations can also increase this measure.

| Method | Prompt cosine | First choice | Aesthetic estimate | Seed distance |
|---|---:|---:|---:|---:|
| Earlier studio cutout | .237 | 51.1% | 4.83 | .206 |
| New foreground on gray | .251 | 63.3% | 4.42 | .142 |
| Scene | .265 | 74.4% | 4.76 | .158 |
| SANA-Sprint | .325 | 98.9% | 6.74 | .078 |
| Coarse sketch, exploratory | .261 | 72.2% | 4.20 | .144 |
| Rebuilt texture, exploratory | .262 | 67.8% | 4.33 | .157 |

**Scenery helps with recognition.** Average both seeds per prompt, then bootstrap 45 prompts with replacement 10,000 times. Scene gains .028 cosine over Studio (95% interval .016 to .040), and .014 over Gray (.006 to .022). It trails SANA-Sprint by .060 (.046 to .075). Scene beats SANA-Sprint on this score for 3 of 45 prompts. The difference between Gray and Scene includes the ambient light adjustment. Studio uses the same interpreted object list as the new methods, so this comparison does not isolate changes to language understanding.

**Interactions still fail.** For the six relationship prompts, scenery dropped mean cosine from .276 to .261. The dog and frisbee can appear together in midair, but the child in a helmet can appear beside an empty cycle. A cityscape may be rejected entirely. In the open-ended group, recognized fragments can dominate the subject, as when an astronaut becomes a person on a field. These small groups are diagnostic.

## How it works

1. [Index](index.py) the five captions and object masks of 30,371 COCO train2017 images with license IDs 4 or 5. [Plan](plan.py) uses the earlier 80-class phrase model, TF-IDF caption similarity, instance counts, visibility, overlap and box sizes. It samples three background sources and one or more separate foreground sources. All donors for a single image have distinct IDs.
2. Reuse grouped masks when training examples contain the requested objects together. Otherwise, use the median arrangement of paired training boxes if one object appears to support the other, or fall back to explicit spatial rules. Among 90 successful draws, 14 used a group mask and 6 used an inferred support arrangement.
3. [Render](paint.py) with object removal and inpainting, two minimum-cost seams and a multiscale blend. The main, upper and lower donor bands average 47%, 28% and 25% of the background before feathering. Place the subjects, adjust reflected color and project soft contact shadows. The sum of foreground masks covers about 17% of the canvas on average, counting overlaps twice. Gray uses the same placement and subjects without the scenery or ambient adjustment.
4. After inspecting the source dependence, we added [two exploratory variants](texture.py). Both retain a foreground color sketch with longest side 48 px and the original silhouette. Texture estimates missing detail with overlapping 12-pixel residual tiles drawn from other category examples across three scales. All 319 scene source IDs across this study are excluded from the texture banks. In a grouped mask the largest member determines the texture class. The CLI excludes only that request's donors, so use the batch scripts to reproduce the experiment.

[Local reuse audit](reuse.json) aligns the original foreground crop to its output box, erodes the mask and computes the correlation of high-pass luminance residuals in 128 usable regions. Median correlation is .999 for Scene, .148 for Sketch and .059 for Texture. On the independent SANA image the same coordinates give −.001, a negative control without correspondence. This tests a specific form of local copying. The texture model still inherits masks, colors and layout, and the backgrounds use photographic patches. Compared with the sketch, adding texture changed prompt cosine by .0016 (−.0023 to .0056). We cannot claim a reliable gain.

## Resource use

Same RunPod host with one 16 GB RTX 2000 Ada. Batch size one, excluding the first matched render per method. CPU rendering includes text planning and local image reads. The reference includes text conditioning and synchronized GPU inference. Model setup, cache population and PNG writing are excluded. No CPU affinity or exclusive host allocation was enforced. Some unrelated setup work shared the host while the reference ran.

| Method | Median | p95 | Peak process RSS | Peak PyTorch GPU allocation |
|---|---:|---:|---:|---:|
| Scene, CPU | 131 ms | 183 ms | 907 MiB | 0 |
| SANA-Sprint, GPU | 865 ms | 877 ms | 6,347 MiB | 10,414 MiB |

These are machine-specific timings for visibly different outputs. Texture rendering alone took a median 226 ms, excluding planning. See [CPU traces](run.json), [GPU traces](reference_run.jsonl) and [texture timings](texture_run.json).

## Running a prompt

From this directory in a fresh checkout, install Python 3.10 dependencies and build the local index. The annotation archive is 242 MiB. The command fetches only the selected training photos and caches them locally. Add `--offline` after the images are cached. A JSON program and donor URLs accompany the result.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r requirements.txt
python index.py
python sample.py "A horse grazing in a field" --seed 251 --output horse.png
```

For `--mode texture` also run `python ../bank.py` and `python ../fit.py` from **this** directory. No neural model is used by these commands. Some remote images can become unavailable.

## Reproducing the comparison

Run in a fresh copy because the scripts write new measurements. The reference and external judge require a separate GPU environment. The reference script pins the exact checkpoint revision. The scoring script verifies the LAION weights. The last two checks need Playwright and Chromium for the viewer, and only Python and the training files for the renderer.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python prompts.py
python ../bank.py
python ../fit.py
python batch.py --test
python run.py
python texture.py
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python reference_run.py
sprint/bin/python judge.py
python summarize.py
python reuse.py
python sheets.py
python pack.py
python viewer.py
python -m pip install playwright
python -m playwright install chromium
python check_viewer.py
python verify.py
```

Use Node with Sharp and run `node figure.cjs` to reproduce the static comparison. Original [COCO](https://cocodataset.org/) photographs belong to their creators. [Photo credits](sources.json) list the 444 studio and scene source IDs. Flickr returned creator names for 362. The other 82 retain IDs and links. [Texture image IDs](dictionary.json) record the resynthesis pools. Cropped, recolored, repositioned and blended adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
