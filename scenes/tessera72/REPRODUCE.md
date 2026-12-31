# Reproduce Tessera

Use a disposable checkout of this branch with Linux and Python 3.10. Start in `scenes/tessera72` and leave the sibling experiments in place. Scripts write in their working directory. To edit one example, follow the [standalone replay instructions](README.md#edit-an-example).

## Check the archived evidence without a GPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
bash archives.sh
python smoke.py
bash checks.sh
```

[env.sh](env.sh) assembles `trees.zip` from two chunks, extracts [Vista](../vista65/kit.zip) and links earlier assets. [prepare.py](prepare.py) adds a statistical decoder, loads a metadata-only planning index for the four new methods and records each object's alpha digest. [archives.sh](archives.sh) assembles the source images used for training, source recovery and the photographic control. For new Tessera captions only the model, poses and scenery archives are needed in addition to the scripts and JSON data in the kit.

[checks.sh](checks.sh) extracts [logs.zip](logs.zip) and [followup.zip](followup.zip), verifies frozen digests, recomputes reports and checks twelve image hashes per CPU method. In an isolated temporary directory it replays a saved program with no linked archives, checks that a color edit preserves shape, adds the three generation archives and checks all six examples both by replay and by generation from text. The script also verifies that the tested CPU process never loads Torch, Diffusers or OpenCLIP. Native library and platform differences can affect exact bytes.

## Refit from the source banks

```bash
source env.sh
bash archives.sh
python fit.py
sha256sum -c frozen.txt
python coupling.py fit
```

[fit.py](fit.py) builds 974 models for the 820 categories inherited from Vista. Each view has two, three or seven observations. For each view, it chooses a consistent reflection by mask similarity, thresholds the average clipped signed distances and deforms each member 80% of the way toward this common shape. The working grid is 48 × 48. The four channels are clipped signed distance scaled by five, centered luminance and two chroma channels.

1. Average the fields. If there are at least three members, compute the leading eigenvector of the sample Gram matrix, tapering the influence of exterior color. Save its projection into the original field divided by the square root of the sample count minus one. Remove that variation before fitting the children.
2. With seven members, recursively split a rectangle twice. For candidate horizontal and vertical cuts in the middle third, score the sum of the leading eigenvalues on each side. Retain the cut that captures the most residual variation. Each of the four rectangles stores its own leading variation with a three-cell blending margin. Quantize fields to signed bytes. A view with two members stores only a mean.
3. [tessera.py](tessera.py) draws independent normal coefficients clipped at ±1.65 and scaled by 1.12. Blend the child margins with smoothed rectangular windows. Enlarge the resulting field to 192 × 192 by cubic interpolation, threshold the distance channel, remove small islands and raise luminance contrast. The code includes a fallback for nearly empty shapes. The shared renderer adds materials, rotation, grain and lighting.
4. The original caption planner selects a category and view using text, seed and training metadata. Original pair IDs remain in the trace for planning and auditing. No individual source mask, stroke set or photograph is read by the new decoder. [Placement](framing.py) uses mean geometry before any variation. All four primary statistical methods share final placements, background, articulated figure program and object aspect ratios. Split and Tessera also share exact alpha hashes.

The empirical follow-up stores five standardized scores per member of each seven-member view. [coupling.py](coupling.py) draws two distinct member indices and takes 75% of the first score vector plus 25% of the second. Independent uses the same root coefficient and shifts the two indices by the same random offset within each region, choosing four distinct nonzero offsets. Each coordinate has the same marginal sampling distribution as Coupled. Views with fewer examples keep the primary behavior. This test changes how coefficients co-occur without changing the learned basis.

## Rebuild prompts and render

The committed [broad](holdout.json) and [pair](natural.json) prompts and existing [placement data](modes.json) suffice. To rebuild the prompts, run the following optional steps.

```bash
source env.sh
python fetch.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
```

[sample.py](sample.py) uses seed 7274973. It verifies the [PartiPrompts](https://github.com/google-research/parti) digest, excludes prior recorded evaluation rows and COCO image IDs through Alloy, rejects exact COCO training captions and checks token overlap with prior evaluations. A content filter applies to both sets. The 96 broad prompts include 48 PartiPrompts and 48 COCO validation captions, of which 39 have named detection targets. The 48 further validation captions each name two categories with one qualifying instance per selected class. Half include people. Sprint's training exposure is unknown.

```bash
source env.sh
bash benchmark.sh
for m in vista joint center whole split tessera;do python latency.py "$m";done
python pack.py
```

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
python coverage.py
python view.py
python isolate.py generate
gpu/bin/python isolate.py evaluate
python isolate.py report
python withhold.py
bash empirical.sh
bash probe.sh
python analyze.py --pack
python overview.py
python studio.py
bash checks.sh
```

Use about 45 GB of working disk. The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) uses one step, BF16, original captions and identical seed integers. There are 1,728 CPU renders and 288 reference renders in the primary test, followed by 576 additional CPU renders with empirical coefficients. Every caption and seed is retained. [manifest.py](manifest.py) checks the PNG dimensions, seed pairing, hashes and shared program fields before scoring. The empirical experiment repeats the same prompts and is exploratory. Keep it separate from the frozen comparison.

## Interpret scores

OpenCLIP ViT-B/32 ranks all candidate captions within each set. The aesthetic proxy uses the LAION linear head, and diversity is one minus cosine similarity between that prompt's two image embeddings. Faster R-CNN ResNet-50 FPN v2 checks requested categories at confidence ≥ 0.5. The geometry test requires both detections. It permits horizontal reflection, an error up to 0.35 of the larger object's extent in each normalized separation and up to a factor of two in the size ratio. Planned error is the Euclidean norm of the two normalized displacement errors and the log size-ratio error. The original photograph is one possible arrangement. A detector trained on photographs may miss drawn objects.

[results.py](results.py), [coverage.py](coverage.py) and [analyze.py](analyze.py) report paired differences and 95% percentile intervals from 10,000 prompt-cluster bootstrap samples. Both seeds and all requested classes from a prompt stay together. The strata are prompt source for broad caption tests and person presence for pairs. Broad detection uses eligible cases only. Intervals are exploratory and unadjusted for multiple comparisons.

The single-worker timing check includes program planning, PNG encoding and writing, and excludes initialization and a warmup. It checks every fourth broad prompt at the first seed. The Sprint sample uses the corresponding synchronized wall times including its first broad image. There was concurrent host work. See [compare.py](compare.py) and individual latency logs. Low-resolution duplicate detection uses all within-method image pairs, with 32×32 RGB root mean squared error below 0.05 on a 0–1 scale. It cannot establish training-set originality.


## Additional diagnostics

- [isolate.py](isolate.py) renders objects from the benchmark programs before scene lighting, positioning and caption tint. It places each on a 256-pixel neutral square at a common maximum extent with its aspect ratio. For seven-member views it ranks 80 category names using OpenCLIP with the same text prefix. The silhouette control fills the Tessera mask with dark gray. The diagnostic uses 306 occurrences from 57 represented categories. [probe.py](probe.py) extends the same rows to empirical draws.
- The source audit extends masked colors, averages to 24 × 24 grayscale, centers and normalizes each vector. Rank all 3,585 source regions by dot product, allowing horizontal reflection. A hit means the nearest region belonged to the selected training cohort. Joint actually uses two of the cohort members. The separate pair column tests those original two IDs. Similarity is measured in the canonical square before display transforms. This diagnostic has privileged object access and cannot establish originality against unknown training data.
- [withhold.py](withhold.py) removes one member per seven-member view using seed 721863, refits on six and compares learned splits with fixed quadrants at equal capacity. The held-out object is used as a target. Choose the better horizontal reflection against the mean distance field, then fit the coefficients by least squares and clip at ±2.5. Score distance everywhere and color inside the target. Joint RMSE uses the scaled four-channel representation and counts only included elements. This test measures representation capacity with a known target. It provides no inputs to text-only sampling. Its intervals resample object categories. The underlying view grouping was already established before the member was withheld.
