# Reproduce Vista

Use this branch with the sibling experiments present. Work from `scenes/vista65` on Linux with Python 3.10. Only the reference and evaluation commands use a GPU. Keep a clean checkout for comparisons. Rerunning writes to the current directory.

## CPU only

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
python -m zipfile -e logs.zip .
python results.py
python coverage.py
bash checks.sh
bash smoke.sh
```

`prepare.py` extracts the preceding Gesture kit into runtime and adds one conditional canvas branch. The environment links the previous shape, stroke, recipe and pose archives and selects single-thread BLAS. The checks verify the frozen inputs, regenerate the tables and map diagnostics from logs, compare 60 regenerated images to the hashes and test the packaged portable programs in isolation. The smoke test creates a sibling temporary directory, runs both seeds on the first two prompts of both sets through all five CPU methods and compares all 40 SHA-256 digests. Hashes are sensitive to the native libraries.

## Refit and resample

The two original COCO 2017 annotation archives can be obtained from [COCO](https://cocodataset.org/#download). No COCO photographs are needed for the Vista fit.

```bash
python - <<'PY'
from urllib.request import urlretrieve
from hashlib import sha256
from pathlib import Path
for name,local,digest in [
 ('annotations','anno.zip','113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'),
 ('panoptic_annotations','pan.zip','c05f76d2129b6b561eb70efe16e7006df62f73fb92889132d373b9d90e31a370')]:
    urlretrieve('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/'+name+'_trainval2017.zip',local)
    assert sha256(Path(local).read_bytes()).hexdigest()==digest
PY
source env.sh
python sample.py
python ../motif/targets.py
python fit.py
sha256sum -c frozen.txt
```

Sampling uses the pinned hash of [PartiPrompts](https://github.com/google-research/parti) and COCO validation captions. It excludes previously recorded prompts, near matches by token Jaccard, earlier COCO image IDs, exact matches to the training captions and sensitive terms. It first draws 48 Parti prompts across available categories, then 48 captions from distinct validation images. The separate scene test cycles through eligible panoptic categories with a matching noun and at least 7.5% area, without reusing images. A caption can contain multiple concepts. The sampler uses those labels only to form the scene test. Generation receives a string and a seed. Public prompts may have occurred in pretraining of the external models.

## New benchmark

```bash
bash benchmark.sh
source env.sh
python pack.py
python audit.py
python demo.py
for m in gesture fusion vista;do python latency.py "$m";done
```

A separate venv keeps the reference and metrics out of the generator. The host had an RTX A4000, 15,352 MiB reported by nvidia-smi, 6.8 CPU cores by quota and a 31 GB memory limit. Use about 45 GB of disk. Install DejaVu Sans and chromium-headless-shell with your system package manager for the optional gallery tests.

```bash
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
bash ../motif/fresh.sh
bash refs.sh
bash score.sh
source env.sh
python results.py
python metadata.py
python repeat.py
python -m pip install playwright==1.66.1
python view.py
```

For the reference subset latency, use rows 0, 8, 16 and so on of `reference.jsonl` (first seed of every fourth broad prompt). Convert `seconds` to milliseconds and take NumPy percentiles 50 and 95. CPU logs use the corresponding prompt indices in `latency_*.json`. The repeat diagnostic computes nearest neighbor RMS on RGB thumbnails of all 288 outputs per method.

The pinned reference is [SANA-Sprint 1.6B 1024](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96), BF16, one step with no prompt rewriting. Both suites run separately. The recorded run generated the broad set first. Each sample resets the CUDA generator to the provided seed. No generation uses a scorer or retries a low-scoring image. Recomputing scores requires the full renders. The archived logs include image hashes, prompts by index, plans, source IDs, timings, score rows, scene tests, detector boxes and map diagnostics. The comparison ZIPs contain downsampled offline galleries.
