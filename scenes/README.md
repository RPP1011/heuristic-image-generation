# Controlled text-to-image generation

This experiment asks how close an inspectable CPU renderer can come to [SANA-Sprint](https://arxiv.org/abs/2503.09641) on prompt following and image quality. The main result is a substantial gap between those two measures. The photo blend gets **0.72878 on GenEval**. It still looks like an arrangement of cutouts. The compact model without a source bank at inference loses much of the texture that made those cutouts recognizable.

![The first three visual prompts, in order](first_three.jpg)

Each column uses the same prompt and seed number. The rows use different random processes. All methods emit 1024 × 1024 images. Preview cells are downsampled. Run `python gallery.py` and open the resulting offline page for all 12 prompts, including a case the heuristic renderer rejects. The gallery reads the saved renders without running either model. [Photo credits and source IDs](sources.json) · [Reference timings and prompts](reference.json)

## What the model learns

1. From COCO train2017 images tagged with license IDs 4 and 5, select 40 masked objects per class, using distinct photographs across classes. Favor large, connected instances away from frame edges. Compute a neighborhood of compatible silhouettes, an aspect-ratio distribution and three bands of surrounding color. These inputs require labeled segments. This experiment replaces the earlier disk grammar with continuous image warping.
2. Convert a short prompt into a list of classes, counts, colors, one spatial relation and an optional background color. The 80-class vocabulary and layout rules are explicit. For longer captions, learn associations between one-to-three-word phrases and classes present in each training image. The learned fallback reports which words triggered a label. Unsupported details can disappear. It does not infer actions, style, perspective, lighting or depth.
3. **Photo blend** samples a donor and a neighboring shape. Match cumulative foreground mass along each axis, correct using signed distances, then warp the first donor partway toward the second. The second contributes 28% of the low-frequency color field. Fine texture remains tied to one image. For the control, keep the donor, cell, color transformation, reflection and background while disabling the warp and pigment blend. Both methods render heuristic contact shadows and a smooth studio background.
4. **Compact models** use six modes per class, each built from four registered examples at 64 × 64. The remaining 16 photos per class supply small patches. Group patches with similar local structure into 3,837 shared texture entries. Synthesize detail on overlapping tiles at up to 256 × 256 before upsampling. One model averages colors. The other emphasizes high-contrast areas before storing each mode. Both omit the original photographs at inference. These templates can still preserve recognizable features and are not evidence of independent part discovery.

## Benchmark

[GenEval](https://github.com/djghosh13/geneval) evaluates object presence and attributes. Its 553 public prompts and category names were inspected during development. This is an in-domain benchmark for a system designed around the same vocabulary and syntax. The renderer reads only prompt text and seed. The evaluator reads the expected labels separately. Mask2Former and CLIP are used solely for external scoring. Both the source bank and detector draw on COCO, which may favor recognizable source cutouts.

| GenEval task | Passes | Rate |
|---|---:|---:|
| Single object | 292 / 320 | 91.25% |
| Two objects | 297 / 396 | 75.00% |
| Count | 230 / 320 | 71.88% |
| Color | 291 / 376 | 77.39% |
| Position | 300 / 400 | 75.00% |
| Bind each color to its object | 187 / 400 | 46.75% |

The task macro-average is 0.72878. The fraction of all images passed is 72.20%. The paper reports 0.74 GenEval and 7.59 MJHQ-30K FID for one-step SANA-Sprint 1.6B. We did not rerun SANA on GenEval or measure MJHQ-30K FID. Matching a single metric would leave the open-world quality goal unresolved.

**The simpler control wins on matched draws.** Score just the first seed of four for each of the 553 prompts, using the same primary donors, templates for spatial placement, tint and reflection. Photo blend scores 0.73692 versus 0.77063 for the cutout control. Blending turns 18 failures into passes and 38 passes into failures. The task-balanced difference is −3.37 percentage points (paired 95% bootstrap interval −5.85 to −0.87, resampling prompts within tasks). The largest loss occurs with two objects, 73 versus 83 passes in 99 trials. Counting improves from 55 to 58 in 80. Only the photo blend ran all four seeds. Neither score establishes parity with a general text-to-image model.

[Paired analysis](report.json) · [Raw evaluator JSONL, per-sample outcomes and logs](scores.tgz). The primary run used 1,557 distinct first-donor photographs. Across each group of four draws, the mean number of distinct ordered first-donor tuples was 3.87. This measures source selection, not visual diversity.

On the 80 single-object prompts using only the first seed, photo blend passed 72. Both compact methods passed 45. Detail fusion fixed seven and broke seven compared with averaging. These are single-task results, not full GenEval scores for the compact variants.

The [donor audit](audit.json) compares the first render to its matched cutout control after normalizing box sizes. Median interior luminance correlation was 0.814 across 1,012 usable objects. The mask reflection is estimated by matching the control to the source. Mean absolute pixel difference divided by 255 had median 0.026 across matched whole images and 0.127 across first and second seeds. These numbers indicate strong source dependence and do not establish novelty.

The four-worker CPU run took 50.54 s including writes for 2,212 PNGs on a RunPod host reporting AMD EPYC 7443P. Median render call was 51.6 ms under that workload, excluding model setup and PNG writing. The visual reference used a 16 GB RTX 2000 Ada, CPU offload and a GPU shared with the evaluator. Its timings are unsuitable for a speed comparison. The SANA-Sprint reference never supplies inputs, training targets or scoring for these generators.

### Beyond the controlled grammar

Only 1 of 25,014 COCO val2017 captions matched the strict syntax. The fallback learned 3,210 phrase associations across 118,287 training images. A separate [caption diagnostic](captions.json) compares proposed object labels with all non-crowd categories in each validation image, including those the caption omits.

| Extraction | Captions with any correct class | Label precision | Label recall |
|---|---:|---:|---:|
| Literal names and aliases | 17,492 | 95.50% | 29.63% |
| Plus learned phrases | 23,516 | 84.39% | 50.68% |

These are caption-to-label results only. Co-occurrence can add objects the prompt never requested. The [three challenge prompts](challenges.json) illustrate the remaining gap. The dog and frisbee appear separately, the lighthouse is unsupported, and only the clock survives the glass-dome scene.

## Reproduction

Use Python 3.10 on Linux. Run in this directory in a clean checkout. Fetching the image bank needs roughly 800 MB of downloads. The photo renderer needs the local bank directory during inference. The compact model can be moved separately with `export_model.py`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r requirements.txt
python bank.py
python fit.py
python captions.py
python distilled.py --fit
python distilled.py --fused
python scene.py "A yellow bicycle and a purple umbrella" --seed 334 --model primary
python scene.py "Three apples on a teal background" --seed 336 --out fruit.png
python preview.py
python supplement.py
python credits.py
python gallery.py
python test_scenes.py
python export_model.py
```

The prebuilt gallery inputs are in Git. The scene viewer reuses the saved one-step outputs. Rebuilding that reference requires a separate NVIDIA GPU environment with Python 3.10. Run `bash reference.sh` then `sprint/bin/python reference.py`. The checkpoint revision is pinned. To check the gallery with Playwright and Chromium, run `python check_gallery.py`. For the static contact sheet, use Node with Sharp and run `node comparison.cjs`.

### Independent scoring

Use a CUDA-capable GPU with drivers supporting CUDA 11.7 and install libGL and GLib. The evaluator setup uses a separate Python 3.10 environment. The GenEval code is downloaded from the upstream repository. The run used metadata SHA-256 `5c48e0813e812e3c373fa5c8ed07a8f0a483be30272b4427b0559c8048e67c13` and evaluate_images.py SHA-256 `c0fdeb8315f7d3ed72b56f466652afba5216f854109c6eeea339f9982474ea46`. Only data-loader concurrency and progress logging change. Use fresh output folders. Repeating a render into an existing folder is rejected to avoid scoring stale samples.

```sh
bash prepare_judge.sh
bash evaluator.sh
python benchmark.py
python benchmark.py --control --draws 1 --out runs/control
python benchmark.py --mode aggregate --draws 1 --single --out runs/aggregate
python benchmark.py --mode fused --draws 1 --single --out runs/fused
bash score.sh primary control aggregate fused
python analysis.py
python audit.py
```

Sources are [COCO 2017](https://cocodataset.org/), [GenEval](https://github.com/djghosh13/geneval) and [SANA-Sprint 1.6B](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers). Original photographs remain copyright their owners. Each photo blend lists its source and license in the gallery. Seven of the 44 Flickr lookups did not return a creator name, so the original identifiers and links are retained. Cropped, warped, blended and recolored adaptations are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
