# Reproduce Alloy

Use a disposable checkout of this branch on Linux with Python 3.10. Start in `scenes/alloy71`. Leave the sibling experiments in place. Full reruns overwrite local summaries and logs. To edit one example offline, use the smaller [replay kit](README.md#run-locally).

## Verify the recorded results without a GPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
bash archives.sh
python -m zipfile -e logs.zip .
python -m zipfile -e order.zip order
python smoke.py
bash checks.sh
python segments.py
python reuse.py --report
python order.py --report
python diagnose.py
git diff --exit-code -- results.json compare.json segments.json reuse.json order_summary.json diagnosis.json
```

[env.sh](env.sh) extracts [Vista](../vista65/kit.zip), links the earlier vector, stroke, part, pose and scenery banks, and calls [prepare.py](prepare.py). It adds a texture dispatch and records the transformed alpha digest. [archives.sh](archives.sh) reconstructs and checks the two source archives from [Splice](../splice55/README.md) and [Graft](../graft58/README.md).

[smoke.py](smoke.py) checks that the integrator reproduces constant-weight blends and identical inputs, then exercises all six CPU methods. [checks.sh](checks.sh) validates the frozen inputs, recomputes two reports, checks 72 PNG hashes and tests the portable kit both with and without the linked banks. It regenerates all six examples and tests layout restoration, depth and an isolated surface edit. Platform and native library differences can affect exact PNG hashes.

## Refit placement and resample prompts

```bash
source env.sh
python fetch.py
python fit.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
```

[fetch.py](fetch.py) retrieves the COCO 2017 annotation archive and verifies its digest. These downloads are optional if using the committed model and prompts. [fit.py](fit.py) retains the largest qualifying instance per category per training image. It measures absolute horizontal and signed vertical displacements divided by the larger box extent, together with the log size ratio. It drops extreme pairs and fits one to three clusters per category pair using repeated median updates. Each mode records its support, center and robust scale. The 115,762 images with eligible objects contributed 291,417 observations across 1,310 retained category pairs and 2,559 modes.

[sample.py](sample.py) uses seed 7111937 and verifies the [PartiPrompts](https://github.com/google-research/parti) file digest. It excludes previously recorded rows and COCO image IDs through Marks, exact COCO training captions, and high token overlap with known evaluation captions. It also applies a content filter. The [broad split](holdout.json) has 48 PartiPrompts and 48 COCO validation captions. Of the latter, 42 have named annotated detection targets. The [pair split](natural.json) uses 48 different validation captions with two named categories and one qualifying instance of each. Half include people. Training exposure for Sprint is unknown.

## Image formation

[alloy.py](alloy.py) starts from the two sources selected by Vista. Their stored masks, images and source identifiers stay in the replay program. Figures and background fields use the earlier procedural renderer.

1. Reflect the second source when called for by the original pose. Warp the two 192 × 192 silhouettes to an intermediate frame using opposing silhouette flows. Threshold a blend of signed distances clipped to ±10 pixels. The seeded weight of source A is between 0.38 and 0.62.
2. Extend the colors outside each object and warp them into that frame. Use Farnebäck optical flow on local luminance differences to refine the interior alignment. Smooth the flow, cap its magnitude at eight pixels and taper displacement at the boundaries.
3. Solo takes the aligned second surface. Mean blends both with a seeded weight between 0.44 and 0.56. Alloy scores each pixel by relative edge energy, mask support and a smooth random field. A quantile of this score and a soft threshold set the spatial gradient weights. The realized average can differ from the target share.
4. For each horizontal and vertical edge, combine the two input differences using the average weight at the endpoints. Minimize the sum of squared deviations from these differences plus 0.012 times the squared distance from Mean. A cosine transform diagonalizes the rectangular Laplacian with natural boundaries. Restore contrast with a bounded gain before the common scene renderer.

[framing.py](framing.py) selects a placement mode using support and distance to the initial pose. It solves regularized least squares for log extents, then for centers. It scores the original layout, reframing alone and blends with the fitted layout at several spacings. The score rewards visible area and agreement with the modes and penalizes occlusion and size changes. It approximates visibility using a 160 × 160 canvas. Frame uses this procedure on Solo and Joint on Alloy.

[depth.py](depth.py) is a separate follow-up. It counts exact pixel overlaps of the transformed masks at alpha above 0.5 within the 1024 × 1024 canvas. For two to six non-articulated objects it tries all layer orders and minimizes maximum hidden fraction plus 0.3 times the sum of squared hidden fractions. The order can change shadows. Positions, scales, masks and texture choices stay fixed. This score ignores clipping outside the canvas and does not enforce semantic depth.

## Rebuild all CPU outputs

```bash
source env.sh
bash benchmark.sh
for m in vista solo mean alloy frame joint;do python latency.py "$m";done
python pack.py
python reuse.py
```

The benchmark writes 1,728 CPU renders. [reuse.py](reuse.py) extends each masked object to its rectangular working grid, averages to 24 × 24 grayscale and normalizes the centered descriptor. It ranks 3,585 original regions by dot product, taking the better score for each region and its horizontal flip. It also measures error and high-pass correlations with both registered sources using Gaussian sigma 1.4 and a two-pixel erosion where possible. This tests source recovery before lighting and compositing. Repeated uses of a source are dependent observations.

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
bash score.sh
source env.sh
python results.py
python compare.py
python metadata.py
python repeat.py
python segments.py
python view.py
bash order.sh
python diagnose.py
python studio.py
bash checks.sh
```

Use about 45 GB of working disk. The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) uses one step, BF16, original captions and identical seed integers. The main benchmark includes 288 reference images. There is no reranking. [manifest.py](manifest.py) checks resolution, seeds, hashes, shared source choices, background records and equality of the relevant layer geometry and masks within each registration condition. [order.py](order.py) verifies the original outputs before changing order and rescoring all 288 cases. The galleries and inspector require Chromium for offline tests.

## Interpret the evidence

OpenCLIP ViT-B/32 ranks all candidate captions within each set. The aesthetic proxy uses the LAION linear head, and diversity is one minus cosine similarity between that prompt's two image embeddings. Faster R-CNN ResNet-50 FPN v2 checks requested categories at confidence ≥ 0.5. The geometry test requires both detections. It permits horizontal reflection, an error up to 0.35 of the larger object's extent in each normalized separation and up to a factor of two in the size ratio. Planned error is the Euclidean norm of the two normalized displacement errors and the log size-ratio error. The original photograph is one possible arrangement. A detector trained on photographs may miss drawn objects.

[results.py](results.py), [segments.py](segments.py) and [diagnose.py](diagnose.py) report paired differences and 95% percentile intervals from 10,000 prompt-cluster bootstrap samples. Both seeds and all requested classes from a prompt stay together. The strata are prompt source for broad caption tests and person presence for pairs. Broad detection uses eligible cases only. Intervals are exploratory and unadjusted for multiple comparisons.

The single-worker timing check includes program planning, PNG encoding and writing, and excludes initialization and a warmup. It checks every fourth broad prompt at the first seed. The Sprint sample uses the corresponding synchronized wall times including its first broad image. There was concurrent host work. See [compare.py](compare.py) and individual latency logs. Low-resolution duplicate detection uses all within-method image pairs, with 32×32 RGB root mean squared error below 0.05 on a 0–1 scale. It cannot establish training-set originality.
