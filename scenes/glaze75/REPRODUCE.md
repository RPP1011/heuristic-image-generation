# Reproduce Glaze

Use a disposable checkout of this branch on Linux with Python 3.10. Start in `scenes/glaze75` and keep the other experiments in place. A full rerun overwrites generated files. For a compact CPU-only demo use the [kit](README.md#try-it-locally).

## Verify recorded scores and examples without a GPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
bash archives.sh
python -m zipfile -e logs.zip .
python -m zipfile -e follow.zip .
python smoke.py
python bind.py --report
bash checks.sh
git diff --exit-code -- repair.json results.json compare.json contrast.json audit.json review.json
```

[env.sh](env.sh) extracts the earlier Vista kit, links the scene banks and dispatches to the registered surface renderer. [archives.sh](archives.sh) rebuilds and verifies the object archives. [checks.sh](checks.sh) recomputes summaries, checks frozen inputs, regenerates 80 PNGs against archived hashes and replays five examples without photo banks. It also edits a whale into a shark and verifies that the other layer is unchanged. Exact PNG hashes can depend on the platform and native libraries.

## Train and sample

The committed [material archive](materials.zip?raw=true) and prompts suffice for normal runs. To rebuild them, use the following after installing the CPU dependencies.

```bash
source env.sh
python -m pip install resvg-py==0.6.0 scikit-learn==1.7.2 scipy==1.15.3
python fetch.py
python data.py
python fit.py
python sample.py
python ../motif/targets.py
python extra.py
sha256sum -c frozen.txt
```

[Data hashes](data.json) cover the [Fluent Emoji snapshot](https://github.com/microsoft/fluentui-emoji/tree/1ffb34c752ecf5d402f04cfb4b392c77f57c54bc), [DrawBench CSV](https://huggingface.co/datasets/sayakpaul/drawbench/tree/9a5650ef674fce263b4217a2a523c4f64abc1ef8) and [T2I-CompBench color prompts](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/color_val.txt). The separate COCO download verifies the 2017 annotations digest. Source archives or library versions can change. Use the committed inputs if a digest differs.

[fit.py](fit.py) rasterizes matching Flat and Color SVGs to 144 × 144. It keeps subjects with one file per style and 200 or more shared opaque pixels. It samples 384 pixels with replacement for each subject. Styles may differ geometrically. For each of five test families, it fits ten extremely randomized regression trees on the other four. Targets are per-channel Color minus Flat differences, clipped to ±64 for training. The comparison forest receives only BGR and chroma. The full forest also sees coordinates, smoothed distance gradients, local contrast, patch boundaries and coverage. We report absolute errors against unclipped differences, before rendering and smoothing, averaged over the held-out samples. Each family gets a separate model. This tests transfer of surface appearance to known flat drawings. It does not generate unseen subjects from scratch.

[shader.py](shader.py) evaluates numeric arrays directly. Each row stores two child indices, a feature index, threshold and three channel offsets. [glaze.py](glaze.py) looks up labels, compound heads and selected keywords, then resolves plural forms. Existing articulated people keep their prior scenes. An active layout places at most six layers in a grid with simple relational adjustments. A seeded 4 × 4 displacement field warps each material. A palette override precedes a smoothed lighting offset. The original silhouettes and the naming vocabulary are provided by the collection.

[sample.py](sample.py) uses seed 7519433, excludes previously recorded prompts through Fresco, checks token overlap and excludes exact COCO training captions. Prior PartiPrompts sampling was exhausted, so the broad set now uses 48 DrawBench prompts and 48 different COCO validation captions. DrawBench includes unusual words, misspellings, writing requests and descriptions. The separate color test samples 48 existing T2I-CompBench prompt pairs that reverse the colors. Both assignments share both seed integers. Prompts were screened before rendering. Sprint training exposure is unknown. Comparisons to prior rounds on different sets are descriptive only.

## Generate all primary outputs

```bash
source env.sh
bash archives.sh
python smoke.py
bash benchmark.sh
for m in joint extend neutral flat glaze;do python latency.py "$m";done
python pack.py
```

A smoke test caught duplicate plural objects in the first integration. The final run used the original category identifier to resolve regional names. All five methods were rerun before scoring. Compared with the superseded run, 16 broad PNGs changed and the color images were unchanged.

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
python audit.py
python view.py
bash follow.sh
python contrast.py
python bind.py
python panel.py
python panel.py --report
bash checks.sh
```

Use about 45 GB of working disk. The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) uses one step, BF16, original captions and identical seed integers. The main benchmark includes 384 reference images. There is no reranking. [manifest.py](manifest.py) checks resolution, seeds, hashes, common background records and matching geometry within the three replacement variants. It verifies exact equality with Joint on inactive cases. GPU models are confined to the reference and evaluation. The reference runs once per prompt and seed and is shared across comparisons.

## Interpretation

OpenCLIP ViT-B/32 ranks each correct caption against 96 in its set. The aesthetic proxy uses a LAION linear head. Diversity is one minus cosine similarity between the two image embeddings per prompt. Faster R-CNN ResNet-50 FPN v2 checks all named annotated COCO targets at confidence ≥ 0.5. The detector can favor photographic images. For the color test, a positive contrast means the correct caption beats the reversed one. Both assignments must have positive contrast to count a complete pair. [Results](results.py) use paired 95% percentile intervals from 10,000 bootstrap resamples clustered by prompt for broad cases and by assignment pair for colors. Broad retrieval stratifies by source. Intervals are exploratory and unadjusted for multiple comparisons.

[Audit](audit.py) crops isolated deformed alpha masks, downsamples to 28 × 28, centers and normalizes each descriptor and compares with all 852 source masks and their horizontal flips. It counts all material uses, including repeated names and seeds. This test has access to isolated masks. It measures template retention and cannot measure novelty relative to Sprint's training set.

The single-worker timing check includes program planning, PNG encoding and writing, and excludes initialization and a warmup. It checks every fourth broad prompt at the first seed. The Sprint sample uses the corresponding synchronized wall times including its first broad image. There was concurrent host work. See [compare.py](compare.py) and individual latency logs. Low-resolution duplicate detection uses all within-method image pairs, with 32×32 RGB root mean squared error below 0.05 on a 0–1 scale. It cannot establish training-set originality.

## Development checks

After inspecting the original color outputs, [Pigment](pigment.py) moved recoloring after shading. [Extra](extra.py) samples 24 further color-reversal pairs with seed 751051. These are different pair texts, with some shared nouns. [Contrast](contrast.py) independently scores Glaze and Pigment on these prompts and on the primary color set. It checks the original Glaze hashes and keeps follow-up results separate. [Bind](bind.py) is a later debugging change. It exposes leading color words embedded in compound names. Its local check takes median BGR at alpha above 0.8 in each eligible isolated material, converts to Lab, and finds the nearest entry in the generator's own palette. This circular diagnostic verifies the control. It cannot establish perceptual quality.

[Panel](panel.py) shuffles columns for 16 fixed examples, first seed of every third pair, starting at pair zero. To repeat the visual check, open the sheets in [review.zip](review.zip?raw=true) without reading the key. Record five letters per row from left to right. Use M for missing or unrecognizable subjects, U when both are recognizable but the colors are wrong or unclear, and C when both are clear and correctly colored. The existing ratings are an assistant review. The code reproduces the drawings and tabulates the saved judgments. It does not infer fresh human judgments.
