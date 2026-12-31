# Reproduction

Use the branch with sibling experiments present. Start in `scenes/constellation66` on Linux with Python 3.10. Reruns write to the working directory. The prior Vista kit supplies the frozen foreground planner, renderer and background model. The supplied `layouts.zip` is sufficient for the new stage. No neural packages are required for training or rendering our programs.

## Verify the archived run on CPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
python -m zipfile -e logs.zip .
bash checks.sh
python visibility.py
```

The checks recompute both reports, validate the input hashes, rerender 72 cases across the four CPU variants and three prompt sets, and compare PNG digests. The clean-kit test also replays six portable programs, regenerates them from text and exercises an edit. Byte identity can depend on native library versions. The log archive stores hashes, object and pose decisions, timings, detection boxes and evaluation scores. Gallery ZIPs contain lower-resolution previews.

## Rebuild the layout bank and resample

```bash
python - <<'PY'
from urllib.request import urlretrieve
from hashlib import sha256
from pathlib import Path
urlretrieve('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip','anno.zip')
assert sha256(Path('anno.zip').read_bytes()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
PY
source env.sh
python sample.py
python ../motif/targets.py
python fit.py
python novel.py
sha256sum -c frozen.txt
```

The layout learner uses [COCO](https://cocodataset.org/#download) 2017 training annotations and captions. It discards crowd instances, areas below 0.1% of the squared longer image side and boxes narrower or shorter than six pixels. It retains up to 12 objects per image and up to 16 caption terms. No validation boxes enter the model. For novel triples the exclusion pass separately uses **all** annotated instances before filtering. It enumerates triples absent from those frames and requires two edges with at least 25 supporting layout frames each. It shuffles the pool with a fixed seed, limits each class to seven occurrences and uses four text templates. These are extra diagnostics. Training coverage of Sprint is unknown.

The broad sampler hashes the upstream [PartiPrompts](https://github.com/google-research/parti) file. It excludes earlier recorded tests and validation image IDs, exact training caption matches, near duplicates by token Jaccard against the recorded prompts, and sensitive terms. For the separate pairs it selects captions containing at least two class names or aliases. Each selected class has one non-crowd box above the area cutoff. Half have a matched person and the same unordered pair can occur at most three times. Every program sees only the prompt and seed.

## Render

```bash
source env.sh
bash benchmark.sh
for m in vista classes context guard;do python triples.py "$m";done
python pack.py
for m in vista context guard;do python latency.py "$m";done
```

The separate triples driver is the same trial loop restricted to `focus.json`. The four CPU variants in the main run rendered concurrently. The single-worker latency check uses every fourth broad prompt at seed A and checks each hash. It excludes initial loading and a warmup, includes encoding and filesystem write, and ran while the evaluator shared the host. For the corresponding Sprint sample, use the seconds column from every eighth row of `reference.jsonl` starting at row zero. The host had an RTX A5000 with 24 GiB, a 7.65-core CPU quota and a 50 GB memory limit. Allow about 45 GB of disk.

## Reference and evaluation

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
python pair.py
python results.py
python view.py
python repeat.py
bash triple.sh
python novel_results.py
python visibility.py
python metadata.py
```

The [pinned SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one step at BF16 with the same prompt strings and integer seeds. It uses a separate process, no reranking and no prompt edits. Full scoring requires full-resolution outputs. The OpenCLIP script retains an inherited action-margin column for the third suite. This column has no interpretation for triples and is ignored. The Faster R-CNN test considers the highest-confidence box for each requested label. In the broad test it is restricted to named categories also annotated in COCO validation. Its category vocabulary cannot test arbitrary objects or specific attributes.

## Post-hoc probes

These are separate options motivated by errors on the measured images. Do not use their numbers as independent confirmation.

```bash
source env.sh
bash cap.sh
bash capeval.sh
python cap_pack.py
python cap_sheet.py
python reading_test.py
bash read.sh
python read_results.py
```

The cap run regenerates every image and verifies its centers against Guard. Its exception to the size cap is a lower bound of 0.32 for any large prop in an actor scene, preserving the painter's existing depth order. The reading run checks both seeds for each edited caption and reuses the verified Guard images for unchanged text. CLIP always scores against the **original** captions. To rebuild only the corresponding reports after extracting the main logs, extract `cap_logs.zip` here and run `python cap_results.py` and `python read_results.py`. The latter uses the three focus_read JSON files in the checkout and reading_audit.json.
