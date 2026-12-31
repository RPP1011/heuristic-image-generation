# Reproduction

Use the branch with sibling experiments present. Start in `scenes/contour67` on Linux with Python 3.10. Reruns write to the working directory. The prior Vista kit supplies the frozen foreground planner, renderer and background model. The supplied `prior.zip` is sufficient for the new stage. No neural packages are required for training or rendering our programs.

## Verify the archived run on CPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
python -m zipfile -e logs.zip .
bash checks.sh
python control.py
python coverage.py
python compare.py
python audit.py
```

The checks recompute the main and isolation reports, validate the input hashes, rerender 60 cases across the five CPU variants and two prompt sets, and compare PNG digests. The clean-kit test also replays six portable programs, regenerates them from text and exercises an edit. A second working directory reproduced the replay checks, main results, geometry, coverage and isolation summaries from the packaged files. Refitting from COCO reproduced the archived silhouette bank and prompt hashes. Byte identity can depend on native library versions. The log archive stores hashes, object and pose decisions, timings, detection boxes and evaluation scores. Gallery ZIPs contain lower-resolution previews.

## Rebuild the silhouette bank and resample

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
sha256sum -c frozen.txt
```

The [COCO](https://cocodataset.org/#download) training set supplies segmentation polygons only for the new model. The learner excludes all image IDs in the existing drawing inventory. It also skips people, crowd masks, masks with area below 500 pixels, boxes shorter or narrower than nine pixels and boxes within one pixel of an image border. Each class contributes at most one instance per image, up to 640 in total per class. This exclusion only protects the drawing comparison. The prior can share training images with the pose or background stages.

The broad sampler hashes the upstream [PartiPrompts](https://github.com/google-research/parti) file. It excludes earlier recorded tests and validation image IDs, exact training caption matches, near duplicates by token Jaccard against the recorded prompts, and sensitive terms. For the separate pairs it selects captions containing at least two class names or aliases. Each selected class has one non-crowd box above the area cutoff. Half have a matched person and the same unordered pair can occur at most three times. Every program sees only the prompt and seed.

## Render

```bash
source env.sh
bash benchmark.sh
python pack.py
python isolate.py
python plates.py
for m in vista intact voted contour accent;do python latency.py "$m";done
```

The five CPU variants in the main run rendered concurrently. An initial OpenCV dtype error in Accent was fixed before scoring. The benchmark was restarted, with some overlap between attempts on unchanged methods. Use the separate single-worker timing records for comparison. They use every fourth broad prompt at seed A and check each output digest. Timings exclude initialization and one warmup, include encoding and filesystem writes and can include host contention. Sprint measures from synchronized pipeline call through PNG write for the same indices including its first image. It also logs model time. The RTX 4000 Ada host had a 7.65-core CPU quota, a 50 GB memory limit and 45 GB of disk.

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
python results.py
python view.py
python repeat.py
gpu/bin/python recognize.py
python diagnosis.py
python isolation_sheet.py
python remove.py
gpu/bin/python remove_judge.py
python control.py
gpu/bin/python plate_judge.py
python audit.py
python coverage.py
python compare.py
python metadata.py
bash checks.sh
```

The [pinned SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one step at BF16 with the same prompt strings and integer seeds. It uses a separate process, no reranking and no prompt edits. Full scoring requires full-resolution outputs. The Faster R-CNN test considers the highest-confidence box for each requested label. In the broad test it is restricted to named categories also annotated in COCO validation. Its category vocabulary cannot test arbitrary objects or specific attributes.

## Reading the evidence

- `logs.zip` contains the per-image caption ranks, similarities, aesthetic estimates, seed distances, planned layers and backgrounds, highest scoring boxes for each target, PNG hashes, reference timings and isolation records. `plate_scores.json` holds digests, score terms, ranks and guesses for the separate inventory audit. Extracting the logs and running the CPU commands above rebuilds the tables without downloading either model.
- `isolate.py` redraws exactly one non-person target when its class occurs once in the plan. It checks position, extent, color and drawing IDs against the scene log. It places the layer on flat gray (220) with no other subjects, shadows or final paper finish. The counterfactual changes all these factors at once. The detector tests class presence anywhere, so a scene hit need not identify the intended layer. The follow-up removal control rerenders Contour while deleting that layer and its shadow. It retains the pose, background, remaining layers and their drawing order. Localization compares the main detection against the clipped, transformed mask bounding box at alpha above 0.5, before occlusion.
- `plates.py` bypasses prompt parsing and renders every scored drawing unwarped at 64% extent on neutral gray. It compares the original drawn surface and a flat dark silhouette with identical alpha. A separate evaluator ranks 79 label strings using the form “a drawing of a {class}”. This is an exploratory closed-set diagnostic sensitive to class names. Evaluation outputs never enter planning, ranking or rendering.
- `compare.py` calls the previous experiment's geometry metric locally. It compares the absolute horizontal separation and signed vertical separation normalized by the larger extent, plus the log ratio of the two extents. A close pair must have both labels detected at confidence 0.5 or higher, each separation within 0.35 of the annotated value and the size ratio within a factor of two. Many compositions can fit one caption. The annotation is only one plausible arrangement.
- `results.py` reports mean differences and percentile intervals from 10,000 paired bootstrap draws over prompts, stratified by prompt source or person group where applicable. The broad detector subset is resampled without strata. `diagnosis.py` also clusters multiple objects within prompts. `audit.py` resamples classes. No multiple-testing correction is applied. Treat small changes as exploratory.
- `repeat.py` compares all within-method pairs after 32×32 area resampling on a 0–1 RGB scale. The threshold is 0.05 root mean square error. This covers near-duplicates among generated scenes. It cannot establish originality relative to a training corpus.
