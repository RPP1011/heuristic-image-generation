# Reproduce Grip

Use Python 3.10 on Linux. Run the commands in `scenes/grip73` in a disposable checkout of this branch, with sibling directories present. The scripts overwrite local reports. For just the six editable examples see [quick start](README.md#try-the-generator).

## Check archived results without a GPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
bash archives.sh
bash checks.sh
python reuse.py --report
```

[env.sh](env.sh) extracts the [Vista runtime](../vista65/kit.zip), links earlier drawing banks and calls [prepare.py](prepare.py) to add the Alloy renderer and transformed mask hashes. [archives.sh](archives.sh) joins and verifies the compressed photo regions from Splice and Graft.

[checks.sh](checks.sh) extracts [logs.zip](logs.zip) and [balanced.zip](balanced.zip), checks frozen hashes and reconstructs the score tables from archived measurements. It checks twelve render hashes per CPU method, including the follow-up. It replays the six examples, checks both wrists, restores the original layout, tests the foot placement and refit, and regenerates every example from text with the source banks. Machine and native library differences can affect exact byte comparisons.

## Refit and resample

Skip this step to use the committed rules and prompts.

```bash
source env.sh
python fetch.py
python fit.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
```

[fetch.py](fetch.py) verifies the COCO annotation archive. [landmarks.py](landmarks.py) associates polygons and body landmarks in image space. It requires a visible or labeled shoulder and hip, six or more labeled joints and a torso length of at least 22 pixels. It scores each wrist, ankle and the hip midpoint when available. The distance to the nearest solid object polygon is measured in torso lengths. A small preference for the center of the bounding box and a penalty on hip assignments resolve ambiguous proximity. A gap above 0.29 is labeled apart. These geometric labels can differ from the intended action.

[fit.py](fit.py) uses the 2017 training split. It keeps images with a single qualifying actor and one instance of the candidate category, and captions naming that category. It accumulates 65,785 caption–object observations for 20,807 pairs in 17,210 images. The object name is replaced by a common token before extracting unigrams and bigrams. The model stores 5,733 count rows including the overall prior. For each category it also stores counts contributed by any image annotated with that category, and pooled geometry after removing those images.

[grip.py](grip.py) subtracts those counts for Transfer. It ignores terms with fewer than twelve remaining examples, shrinks their frequencies toward the remaining role prior, and uses up to four terms ranked by maximum log lift. Grip also uses a category prior and shrinks category-specific median geometry toward a global median. Probabilities shown in the viewer are uncalibrated. The exclusion is specific to the contact predictor for each candidate. The inherited object library, pose selector, layout and scenery models can use the category. In a multi-object scene, competing candidates use their own exclusions. Props outside the COCO vocabulary can use general cues.

[sample.py](sample.py) uses seed 7315741, checks the [PartiPrompts](https://github.com/google-research/parti) digest, rejects exact COCO training captions, uses a content filter, and excludes prior recorded rows and validation image IDs through Tessera. It also checks token overlap with earlier prompts. Training exposure for Sprint is unknown.

- The broad set has 48 PartiPrompts and 48 COCO validation captions. A subset of 38 validation captions has annotated detection targets.
- The contact set uses 48 different COCO validation images with an explicitly named person and target. Selection uses the reference image annotations. There are 24 wrist, 20 ankle and four hip cases across 17 object categories. Selection relaxes a per-category cap to fill the strata. The natural caption alone need not imply the reference contact. There are no apart cases in this set.

## CPU rendering

```bash
source env.sh
python smoke.py
bash benchmark.sh
for m in joint wrist opposite transfer grip framed;do python latency.py "$m";done
python pack.py
python reuse.py
```

The six arms share an [Alloy](../alloy71/README.md) Joint plan. They preserve donor identities, surface parameters, setting, initial framing and background decisions. All except Framed preserve the exact actor and transformed object masks. Wrist, Opposite and Transfer share the same candidate, activation and classifier. Opposite maps a predicted hand to a foot and any active lower-body role to a hand. Grip and Framed share their decision. The planner selects at most one actor–prop interaction. It projects a learned fractional position onto a solid prop pixel, choosing a side and reflection by displacement, clipping and proximity to the upper body. Framed can also rescale, rotate a tall foot prop and fit the group into the image.

[balance.py](balance.py) is an exploratory follow-up after the primary test. It considers alternative sites on the same prop and the same kind of joint. A geometric score penalizes clipping, overlapping other layers, hiding the actor and moving far from the starting point. It samples the object mask for efficiency. It preserves the figure, surface and prop scale and uses no evaluator scores. All follow-up numbers are separate from the primary comparison.

## Run the separate neural reference and evaluators

Install DejaVu Sans, libatomic1 and chromium-headless-shell for the gallery tests. Use a separate GPU venv with CUDA 12.4 compatible drivers.

```bash
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
python -m pip install playwright==1.66.1
bash ../motif/fresh.sh
bash refs.sh
bash evaluate.sh
python contact_eval.py
gpu/bin/python observe.py
python external.py
bash balance.sh
python trade.py --pack
python view.py
python studio.py
bash checks.sh
```

Use about 45 GB of working disk. The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) uses one step, BF16, original captions and identical seed integers. The 2,016 primary images and 288 follow-up images use no reranking. [manifest.py](manifest.py) checks resolution, input seeds, file hashes, shared layers and matching conditions.

## Measurements

- [contact_eval.py](contact_eval.py) measures the minimum distance from the specified type of landmark to an in-frame prop pixel with alpha above 0.5. The two-pixel criterion is evaluated on the generated scene program. A single figure and a unique prop layer matching the exact target category are required. Missing cases count as failures. For example, a more specific LVIS label such as “soccer ball” need not equal the COCO label “sports ball.” This test measures projected geometry. Its visibility estimate uses the renderer's depth order.
- [observe.py](observe.py) uses Keypoint R-CNN and Mask R-CNN v2 on generated pixels without access to programs. Each model must return a detection of at least 0.5 and the torso must span at least ten pixels. The distance from the appropriate detected landmark to the thresholded target mask must be at most 0.29 torso lengths. The strict check uses 0.10. No detection counts as a failure. On multi-person outputs the highest-scoring actor can differ from the intended actor. [external.py](external.py) computes paired differences and stricter checks.
- [judge.py](judge.py) ranks the original prompt against all captions in its set using OpenCLIP ViT-B/32. It measures a LAION linear aesthetic proxy and one minus the cosine between the two seed embeddings. The separate category check uses Faster R-CNN v2 at 0.5. [pair.py](pair.py) compares detected boxes with one annotated composition. The tolerance is 0.35 of the larger extent per normalized displacement and a factor of two on the size ratio, allowing left–right reflection. The detectors can disagree and can miss stylized subjects.
- Intervals are exploratory 95% percentile intervals using 10,000 paired prompt-cluster bootstrap samples. Both seeds stay together. Strata are caption source for broad retrieval and upper versus lower landmark for contact. Broad detection uses only eligible cases. There is no multiple-testing adjustment.
- [reuse.py](reuse.py) measures nearest training sources before placement. It extends the masked colors, averages to 24 × 24 grayscale, centers and normalizes the descriptor and searches all 3,585 regions including horizontal flips. All six arms share these surfaces. [repeat.py](repeat.py) checks all within-method image pairs at 32 × 32 with an RGB root mean square difference threshold of 0.05 on a 0–1 scale.
- [compare.py](compare.py) compares single-worker latency on every fourth broad prompt at seed A. CPU times include planning, rendering, PNG encoding and writing after a warmup. The reference uses synchronized GPU wall times with PNG writing including its first broad prompt. Concurrent host work can affect the results.
