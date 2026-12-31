# Reproduce Fresco

Use a disposable checkout of the experiment/fresco74 branch on Linux with Python 3.10. Start in `scenes/fresco74` and leave sibling experiments in place. Reruns overwrite generated outputs and summaries. The [quick start](README.md#run-locally) needs only two small archives.

## Check the saved evidence without a GPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
bash archives.sh
python -m zipfile -e logs.zip .
python smoke.py
bash checks.sh
python diagnose.py
python trace.py --report
git diff --exit-code -- results.json compare.json diagnosis.json trace.json
```

[env.sh](env.sh) extracts [Vista](../vista65/kit.zip), links the earlier vector, stroke, part, pose and scenery banks, and calls [prepare.py](prepare.py). It adds a texture dispatch and records the transformed alpha digest. [archives.sh](archives.sh) reconstructs and checks the two source archives from [Splice](../splice55/README.md) and [Graft](../graft58/README.md).

[smoke.py](smoke.py) checks the gradient integrator, tests that a vertical edge receives mostly vertical strokes, compares centers and colors with the round control, and verifies that removing the fifth pass recovers Fresco. [checks.sh](checks.sh) verifies frozen inputs, recomputes the two main summaries, regenerates 72 benchmark hashes, and tests six programs both with and without source banks. Native library or platform changes may affect PNG hashes.

## Recreate the prompts

```bash
source env.sh
python fetch.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
```

The [sampler](sample.py) uses seed 7443617. It verifies the PartiPrompts digest and excludes prior evaluation records listed in its source, including image IDs and rows through Grip. It filters exact COCO train captions, rejects high token overlap with prior prompts and applies a content filter. Only 42 eligible [PartiPrompts](https://github.com/google-research/parti) remained after filtering. This limits direct comparisons with earlier splits. The [broad set](holdout.json) adds 54 COCO validation captions, of which 43 have labeled targets. The [pair set](natural.json) uses 48 other validation captions with two named categories and one qualifying instance of each. Half include people. Prompt contents were screened before rendering. No generated output was used to select cases. Sprint's training exposure is unknown.

## Render the CPU methods

```bash
source env.sh
bash benchmark.sh
for m in joint grade round fresco detail ink;do python latency.py "$m";done
python pack.py
python trace.py
```

The [Joint control](../alloy71/REPRODUCE.md#image-formation) combines two deformed source objects with gradient-domain synthesis, a learned arrangement, articulated figures and caption-conditioned scenery. This experiment reuses the fitted [placement modes](modes.json). They can be refit with `python ../alloy71/fit.py` after fetching annotations.

[Trial logs](trial.py) store each scene's layers, source IDs, alpha hashes, placement and background data. [Fresco](fresco.py) fits operations to the entire graded image on jittered lattices with spacings of 32, 16, 8, 4 and optionally 2 pixels. For each scale we downsample to twice the lattice resolution. Let x and y be the Sobel derivatives of luma. A 5 × 5 box average of x², xy and y² gives the local structure tensor. The minor eigenvector estimates the edge tangent. Anisotropy controls both elongation and angular jitter.

The first two passes cover the canvas. Finer passes select salient points by local tensor energy and color residual, with the same random perturbation across methods and caps of 7,000, 10,000 and 20,000 strokes. Stronger marks land last. Color is sampled at that scale, with a small shared random brightness perturbation. Circles and ellipses have equal analytic area before rounding. Detail adds the last pass. Ink modifies pigment near strong, dark edges on the final two scales.

[Trace](trace.py) uses logged centers, sizes and orientations to approximate rectangular crops in the final PNG. It retains background, occlusion and edge padding. It centers and normalizes 24 × 24 grayscale thumbnails, then compares them with 3,585 unwarped training regions extended beyond their masks, trying both reflections. It checks if either donor appears first or among the five nearest. This is an assisted source identification test. Multiple crops can share a source. Missed matches cannot establish originality.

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
python diagnose.py
python view.py
python atelier.py
python failure.py
bash checks.sh
```

Use about 45 GB of working disk. The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) uses one step, BF16, original captions and identical seed integers. The main benchmark includes 288 reference images. There is no reranking. [manifest.py](manifest.py) checks dimensions, seeds and PNG hashes. It requires matching scene layers, masks, fields, framing and settings across CPU conditions and equal counts for shared passes. The viewer and paint inspector are tested in offline Chromium.

## Interpret the evidence

OpenCLIP ViT-B/32 ranks all candidate captions within each set. The aesthetic proxy uses the LAION linear head, and diversity is one minus cosine similarity between that prompt's two image embeddings. Faster R-CNN ResNet-50 FPN v2 checks requested categories at confidence ≥ 0.5. The geometry test requires both detections. It permits horizontal reflection, an error up to 0.35 of the larger object's extent in each normalized separation and up to a factor of two in the size ratio. Planned error is the Euclidean norm of the two normalized displacement errors and the log size-ratio error. The original photograph is one possible arrangement. A detector trained on photographs may miss drawn objects.

[results.py](results.py) and [diagnose.py](diagnose.py) give paired differences and 95% percentile intervals over 10,000 prompt-cluster bootstrap replicates. Both seeds stay together. Caption comparisons stratify by source or person presence. Broad detection uses eligible COCO cases. Comparisons are exploratory and unadjusted. The union of CPU successes uses evaluation labels and serves only as a diagnostic. No results use reranking.

The single-worker timing check includes program planning, PNG encoding and writing, and excludes initialization and a warmup. It checks every fourth broad prompt at the first seed. The Sprint sample uses the corresponding synchronized wall times including its first broad image. There was concurrent host work. See [compare.py](compare.py) and individual latency logs. Low-resolution duplicate detection uses all within-method image pairs, with 32×32 RGB root mean squared error below 0.05 on a 0–1 scale. It cannot establish training-set originality.
