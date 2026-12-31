# Reproduce Attach

Start in `scenes/attach69` on Linux with Python 3.10. Keep the earlier experiments in their sibling directories. Use a disposable checkout for reruns. Output files will be overwritten.

## Verify saved results on CPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
python -m zipfile -e logs.zip .
bash checks.sh
python framing.py --report
python diagnose.py
```

[env.sh](env.sh) extracts the [Vista kit](../vista65/kit.zip) and links five drawing archives. [checks.sh](checks.sh) verifies inputs against the recorded digests, regenerates the tables from the logs, checks 72 CPU PNGs against the benchmark and tests the embedded programs. The first edit test runs without the archives. Byte identity may depend on platform and library versions.

## Refit from annotations

The repository includes the fitted model. This step is optional.

```bash
source env.sh
python -m pip install ijson==3.4.0.post0
python - <<'PY'
from urllib.request import urlretrieve
from hashlib import sha256
from pathlib import Path
urlretrieve('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip','anno.zip')
assert sha256(Path('anno.zip').read_bytes()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
PY
python fetch.py
python fit.py
python sample.py
python ../motif/targets.py
python contrast.py
sha256sum -c frozen.txt
```

[fit.py](fit.py) checks the LVIS v1 train digest. Only images with qualifying COCO train keypoints can contribute examples. It filters small and crowd objects, chooses a nearby visible or labeled nose or wrist by box proximity, projects the landmark onto the closest polygon edge and aggregates quartiles for each category and landmark type with at least five observations. The columns are longest box edge divided by torso length, absolute horizontal offset and signed vertical offset in torso units, then absolute horizontal and signed vertical contact offsets as fractions of box dimensions. The method has no interaction labels. A nearby person may have no connection to the object.

## Sample and render

[sample.py](sample.py) uses seed 6901903, checks the [PartiPrompts](https://github.com/google-research/parti) TSV digest, excludes recorded rows and image IDs, rejects exact COCO training captions and checks token overlap with earlier evaluations. Sprint training exposure is unknown.

- **Broad** contains 48 PartiPrompts and 48 COCO validation captions. Detection is limited to 42 COCO captions with named and annotated targets.
- **Pairs** contains 48 more COCO validation captions naming two classes with one qualifying instance each. Half include people. The boxes in the source photograph describe one valid layout.
- **Actions** contains 24 constructed contrasts with two seeds per contrast. Each has two sentences with the same nouns, colors and setting. The first 12 compare wearing and holding, and the last 12 compare holding and standing beside. These are a targeted development diagnostic.

```bash
source env.sh
bash benchmark.sh
for m in vista neutral anchor attach;do python latency.py "$m";done
python pack.py
python overlap.py
```

The CPU benchmark writes 1,536 PNGs. [overlap.py](overlap.py) verifies the pre-occlusion drawing hash, then rasterizes the foreground arm over black to count affected object pixels. It counts any antialiasing as coverage. The hand distance is the shortest distance from the wrist joint to a pixel with mask value above 0.5, before foreground compositing. The visible change counts RGB pixels differing anywhere in each pair of final images, including shadows. Summary arrays give the minimum, median and maximum.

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
python view.py
gpu/bin/python framing.py
python diagnose.py
bash checks.sh
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) uses one step, BF16, original captions and the same seed integers. No reranking. [manifest.py](manifest.py) checks all 1,920 PNGs against recorded seeds, dimensions and hashes. It checks that prompts without attachments produce the original Vista outputs. Within each controlled pair it compares the actor program, field, canonical text, prop data and pre-placement raster hashes. It requires identical images under Neutral and different images under Anchor and Attach.

## Follow-up checks

[framing.py](framing.py) is a diagnostic on completed scenes. It checks each original noun rank against the archived score. It uses the prop mask bounds from the three matched CPU programs to crop a square of side six, three or 1.5 times the larger box dimension. The side is capped at 1024 and the square shifts to fit inside the frame. Each view goes through the same OpenCLIP preprocessing. Sprint has no program mask and is excluded from this check. The comparison changes scale and context together. No crop affects a benchmark image, caption or decision.

[diagnose.py](diagnose.py) joins the eligible broad COCO and pair targets to the class names in Attach's foreground plan and the two sets of detector scores. It tests exact class names only. A semantically close alternative or an object drawn in the scenery can be absent from the plan counts. The detector can make mistakes, including false positives. These are descriptive checks on the same outputs.

## Read the metrics

OpenCLIP ViT-B/32 ranks all candidate captions within each set. The aesthetic proxy uses the LAION linear head, and diversity is one minus cosine similarity between that prompt's two image embeddings. Faster R-CNN ResNet-50 FPN v2 checks requested categories at confidence ≥ 0.5. The geometry test requires both detections. It permits horizontal reflection, an error up to 0.35 of the larger object's extent in each normalized separation and up to a factor of two in the size ratio. The original photograph is one possible arrangement. A detector trained on photographs may miss drawn objects.

For each contrast let A and B be the two images and a and b their captions. A correct assignment means that sim(A,a) + sim(B,b) exceeds sim(A,b) + sim(B,a). Ties count half. The stricter measure requires each image independently to prefer its own caption. The noun test ranks 21 labels phrased as “a picture of a …” against the entire image. It does not isolate the prop. Detection on the first 12 contrasts checks people alone because the accessories lack COCO labels. Use `pair_hits` for joint detection on the remaining 12 contrasts. Avoid pooling the two detection tasks.

[results.py](results.py) reports paired differences and 95% percentile intervals from 10,000 bootstrap draws. It keeps both seeds together, groups both sides of each contrast, and stratifies by source, presence of people or contrast type. Broad detection uses its eligible subset alone. These exploratory intervals have no multiple-comparison correction.

The single-worker timing check includes program planning, PNG encoding and writing, and excludes initialization and a warmup. It checks every fourth broad prompt at the first seed. The Sprint sample uses the corresponding synchronized wall times including its first broad image. There was concurrent host work. See [compare.py](compare.py) and individual latency logs. Low-resolution duplicate detection uses all within-method image pairs, with 32×32 RGB root mean squared error below 0.05 on a 0–1 scale. It cannot establish training-set originality.
