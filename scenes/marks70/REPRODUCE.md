# Reproduce Marks

Start in `scenes/marks70` in a checkout of this branch. Keep the earlier experiment directories. The scripts write to their working directory, so use a disposable checkout for reruns. The benchmark used Linux and Python 3.10.

## Check the evidence without a GPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
python -m zipfile -e logs.zip .
python -m zipfile -e controls.zip controls
python results.py
python compare.py
python segments.py
python reuse.py --report
python ablate.py report
bash checks.sh
```

[env.sh](env.sh) extracts [Vista](../vista65/kit.zip) under `runtime` and links the five earlier drawing banks. [prepare.py](prepare.py) starts from that original archive each time. It inserts one call for the new surfaces and records the alpha channel digest after the object transform. The original planner, donor selection, masks, articulation, backgrounds and postprocessing remain fixed.

[checks.sh](checks.sh) checks the frozen inputs and recomputes the two main tables. It verifies twelve PNGs per CPU method against their logged hashes, skipping Photo if the source archives are absent. It exercises portable replay with no linked banks, then checks all six examples against fresh planning and tests gain and tile edits. Byte identity can depend on platform and native library versions.

## Refit the dictionary and rebuild prompts

```bash
source env.sh
bash archives.sh
python fit.py
python fetch.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
```

[archives.sh](archives.sh) assembles the two source banks from [Splice](../splice55/README.md) and [Graft](../graft58/README.md) and checks their SHA-256 hashes. Only refitting, Photo and the source attribution test require them. [fetch.py](fetch.py) downloads and verifies COCO 2017 annotations for prompt sampling and evaluation. Neither image generation nor a rerun with the committed prompt lists requires the download.

The [sampler](sample.py) uses seed 7019117. It checks the [PartiPrompts](https://github.com/google-research/parti) digest, excludes recorded evaluation rows and COCO image IDs through Attach, rejects exact COCO training captions, and checks token overlap with prior evaluations. Training exposure for SANA-Sprint is unknown.

- **Broad** has 48 PartiPrompts and 48 COCO validation captions. Detection uses the 39 COCO captions with named, annotated targets.
- **Pairs** has 48 further COCO validation captions naming two classes with one qualifying instance each. Half include people. The original boxes give one possible relative layout.

## Fit and decode

The input to [fit.py](fit.py) is a 192 × 192 BGR region and a rasterized object outline. Color outside the mask extends from the nearest interior pixel. A 12 × 12 average color grid provides the base. Subtract its cubic enlargement and transform the residual to luminance.

1. Draw up to 18 occupied, non-flat, 8 × 8 tiles per scale per object from the 96-pixel residual and the remaining 192-pixel detail. Normalize each by root mean square. With seed 70145, run 16 iterations of maximum dot product assignment and normalized mean updates to get 256 signed marks. Store each coefficient as a signed byte in units of 1/32.
2. Fit each occupied coarse tile with the best normalized dot product and a nonnegative projection amplitude. Round to a byte and suppress amplitudes below two. Enlarge the result, subtract it and fit the fine grid in the same way. Each object uses 432 color bytes, 288 coarse bytes and 1,152 fitted fine bytes before compression.
3. Group observed fine marks by coarse ID and quadrant. Give zero-amplitude parents their own group. Normalize a child's strength by multiplying by 32 and dividing by the parent amplitude plus six. Retain 128 draws with replacement for each parent and quadrant. The [fitted counts](fit_stats.json) include the number of eligible parents before sampling.
4. [Sample](marks.py) draws independently in each quadrant and reverses the amplitude normalization, clipping after rounding. Its fine grid uses no fitted fine code from the object's own record as a direct input. The same sources can contribute to the shared distributions. The fitted mode instead reads the saved fine codes. Neither mode synthesizes the initial color grid or the coarse codes from scratch.

The two post hoc [controls](ablate.py) use the Sample programs. Coarse sets fine gain to zero. Unbound permutes the parent IDs used for sampling among nonzero cells of each object. It keeps the rendered parent layer, the zero-parent positions, quadrant, random table indices and parent amplitudes unchanged.

## Render all CPU variants

```bash
source env.sh
bash benchmark.sh
for m in vista wash shuffle sample marks photo;do python latency.py "$m";done
python pack.py
python reuse.py
```

The benchmark writes 1,728 CPU images. [reuse.py](reuse.py) measures each non-figure surface occurrence before staging. For source attribution it extends the masked surface, averages to 24 × 24 grayscale, subtracts the mean, normalizes and compares by dot product to all 3,585 candidates processed the same way. The known mask and alignment make this an intentionally strong test of recoverable source identity. It also measures BGR error and correlation after subtracting a Gaussian blur of sigma 1.4. The mask is eroded two pixels where enough support remains. No neural model participates.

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
python lab.py
python poster.py
bash ablate.sh
bash checks.sh
```

Use about 45 GB of working disk. The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) uses one step, BF16, original captions and identical seed integers. The 2,016 primary images and 576 follow-up images use no reranking. [manifest.py](manifest.py) checks image hashes, resolution and seeds. It also compares the logged layer records including all prop alpha hashes, figure programs, scenery and source IDs. Follow-up checks compare final masks for props and the actual joint programs for people. A provisional planning mask can exist for a person but is never painted as their figure.

## Read the evidence

OpenCLIP ViT-B/32 ranks all candidate captions within each set. The aesthetic proxy uses the LAION linear head, and diversity is one minus cosine similarity between that prompt's two image embeddings. Faster R-CNN ResNet-50 FPN v2 checks requested categories at confidence ≥ 0.5. The geometry test requires both detections. It permits horizontal reflection, an error up to 0.35 of the larger object's extent in each normalized separation and up to a factor of two in the size ratio. The original photograph is one possible arrangement. A detector trained on photographs may miss drawn objects.

[results.py](results.py), [segments.py](segments.py) and [ablate.py](ablate.py) report paired differences and 95% percentile intervals from 10,000 prompt-cluster bootstrap samples. Both seeds and all requested classes from a prompt stay together. The strata are prompt source for broad caption tests and person presence for pairs. Broad detection uses eligible cases only. Intervals are exploratory and unadjusted for multiple comparisons.

The single-worker timing check includes program planning, PNG encoding and writing, and excludes initialization and a warmup. It checks every fourth broad prompt at the first seed. The Sprint sample uses the corresponding synchronized wall times including its first broad image. There was concurrent host work. See [compare.py](compare.py) and individual latency logs. Low-resolution duplicate detection uses all within-method image pairs, with 32×32 RGB root mean squared error below 0.05 on a 0–1 scale. It cannot establish training-set originality.
