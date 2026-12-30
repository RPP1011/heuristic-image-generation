# Reproduce the pose and object study

Start in `scenes/interact` on branch `experiment/pose-coupling`. Use a fresh checkout for each full rerun. Commands that refit, render or replay replace local results. The recorded host used Debian 12, Python 3.10, Chromium headless shell 156.0.8078.159 and DejaVu Sans. Browser versions and available fonts can change digests.

## Offline study

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python visibility.py
git diff -- report.json visibility.json
```

Open `interaction_studio.html` for the generator or `interaction_study.html` for the comparison. The standard-library builder reads the repository checkpoints. Use `--studio-only` to omit the gallery. The NumPy scripts recompute the reports from archived traces, detections, scores, digests, timings and plans. Run these checks before replacing timings. The [archive](archive), [previews](previews) and [extra](extra) directories contain split compressed tar files. For example, use `cat archive/*.chunk | tar tzf -`. The [layouts](layouts) chunks concatenate to a gzip-compressed JSON array. The gallery contains previews. Regenerate the original 1024-pixel draws using the commands below.

## Render and test

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0
python -m playwright install --with-deps chromium
python smoke.py
python sample.py 'A lady is riding her bike and approaching the huge castle like building.' --seed 178038776 --out bike.png
python sample.py --replay
python build.py --unpack
python validate.py
python analyze.py
```

Playwright prefers a system `chromium-headless-shell` on PATH. Minimal containers may need libatomic1. Smoke tests compare 35 exact PNG hashes across five modes, exercise pose and shape overrides, preview overlays, gallery navigation and phone width. The CLI saves a PNG and adjacent JSON program. Choose `--mode rules`, `blind`, `joint`, `snap` (default) or `frame`. Replay checks all 128 snap hashes before writing `export_ms.json`.

Validation passes only prompt and seed to the planner. It writes a local `layouts.json.gz` that takes precedence over the bundled chunks. To package it in a clean working directory use `split -b 490000 -d --additional-suffix=.chunk layouts.json.gz layouts/l` with an empty layouts directory.

## Fit from annotations

This optional stage learns the interaction operation. It reuses the earlier word, view and environment models, which are checked into the repository. The pair builder uses caption and instance annotations plus person keypoints. Raw training photos are unnecessary for this stage.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 scikit-learn==1.7.2
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python pairs.py
python learn.py
python keypoints.py
python proximity.py
sha256sum motions.json prompts.json validation.json keypoints.json
```

Recorded SHA-256 digests

```text
9f947f68fb695838628c0b46181b7c13dd12d86bb64c4285e0e8101fd4f341d1  motions.json
07c54bea643d8765e398deefb32fc09cc3459d6c55d8711c9f1ed6e0dc6a49e4  prompts.json
bb070c9ff52e5282fb6621b1dbb5c5a6d1f24405052b3465d057f5908a5f85bc  validation.json
eed8d76d78ec4b89c1b563e4522312a7102cd453135df5c633cb39207622d1ec  keypoints.json
```

Clustering can differ across numerical libraries. [Proximity](proximity.py) compares learned poses to all retained input pairs of their class, in the learner's canonical coordinates. It uses the mode IDs from the main archive. Run it again after regenerating the archive if the model changes.

## Full comparison

Use the browser dependencies above, a CUDA machine with network access, GNU split and enough disk for the weights and PNGs. The [reference installer](../reference.sh) pins the SANA-Sprint 1.6B checkpoint and creates its own virtual environment. No neural dependencies are imported by the heuristic generator. The auxiliary paired-prompt margin fields in the inherited scoring script have no meaning on this study and are ignored.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python build.py --unpack
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py > ref.log 2>&1
OMP_NUM_THREADS=1 python batch.py > render.log
(cd out && sha256sum */*.png) > hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python ../forms/detect.py
python sheets.py
mv archive archive.previous
mv previews previews.previous
mkdir archive previews
tar czf - scores.json reference_run.jsonl ref.log hashes.txt render.log traces.jsonl detections.json | split -b 490000 -d --additional-suffix=.chunk - archive/a
gzip -nc strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
python validate.py
python build.py --studio-only
sprint/bin/python time_reference.py
python sample.py --replay
python analyze.py
```

The visibility test was added after looking at the original comparison. It has its own outputs and reuses the same SANA-Sprint reference PNGs via a local directory symlink. Run this block after the main comparison.

```sh
python frame.py
(cd frame && ../sprint/bin/python ../../relations/score.py && ../sprint/bin/python ../../forms/detect.py)
python extra.py
mv extra extra.previous
mkdir extra
gzip -nc extra.tar | split -b 490000 -d --additional-suffix=.chunk - extra/e
python visibility.py
python build.py
python smoke.py
```

The runtime uses the inherited texture bank in [views](../views). The browser and CLI require neither the reference model nor access to COCO after checkout.
