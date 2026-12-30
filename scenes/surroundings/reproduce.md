# Reproduce the surroundings experiment

Use branch `experiment/surroundings`. Start in `scenes/surroundings`. The scripts write results in the working tree. For new timing runs, work from a fresh copy. The recorded machine ran Debian 12, Python 3.10.22 and Chromium headless shell 156.0.8078.159 with DejaVu Sans. HTML builds need only Python's standard library.

## Offline generation and audit

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python validate.py
python effects.py
python joint.py
python locked.py
python subjects.py
python review.py
git diff -- report.json validation_report.json joint.json effects.json locked_report.json room_report.json subjects.json
```

Open **surface_study.html** for generation, comparison previews and traces. Use **surface_studio.html** to omit comparisons. Run `python build.py --studio-only` when building only that version. The [subject review](review.py) generates **subjects.html**, which can filter all 210 class requests by detector result and the size of the planned box. Keep it beside **surface_study.html** to access credits.

The audit reads stored evidence. It needs neither COCO nor the reference weights. The archive includes the original hashes, traces and scored outputs. Run `cat archive/*.chunk | tar tzf -` to list its contents. The separate preview files contain WebP images at 256 pixels per side. Render again to regenerate PNGs.

## CLI and replay

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python -m playwright install chromium --only-shell
python sample.py 'A blue cup.' --seed 548775 --scene 'on a striped tablecloth' --out sample.png
python sample.py 'A single red apple on a wooden countertop.' --seed 1090676331 --mode directed --out first.png
python check.py
python smoke.py
(cd ../world && python build.py --studio-only)
python baseline.py
python sample.py --replay
```

Each PNG gets a matching JSON program. The default is `directed`. Modes `world`, `finish`, `predict`, `fitted` and `directed` appear in the same order as the first five gallery columns. `--scene` passes an alternative caption only to surface selection in the last three modes. The main benchmark leaves that option unset. Use `--mode rooms` to try the exploratory variant that keeps the existing interior when a wall is inferred. The replay checks all 192 Explicit image hashes and replaces export_ms.json. Playwright selects an installed chromium-headless-shell first. Exact fonts, operating system and browser builds can affect hashes.

## Node interface

Our local example used Node 24.24.0. Install the canvas implementation before going offline.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs 'A small dog on a wooden floor.' example.png 84312 fitted
node demo.cjs
```

```js
const {render} = require('./draw.cjs')
const result = await render('A blue cup.', 548775, 'directed', {
  scene: 'a brick wall and a wooden table'
})
```

The last snippet runs inside an async function. The result has a PNG buffer and a program object. Node and Chromium use different canvas implementations. The comparison uses Chromium.

## Refit and evaluate the material selector

The published surface.json contains two labels per training frame packed as `13 * base + back`, with zero for missing labels. The frame index comes from the previous [layout fit](../frames/fit.py). The run rebuilt the index, verifying its compressed SHA-256 as `f575b2182ff8035ddbe30db59f0e0cf6d36459be421514b9c4e8348ee789f973`. A checkout already includes the correct index.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=https://s3.amazonaws.com/images.cocodataset.org/annotations
curl -fSL "$base/annotations_trainval2017.zip" -o anno.zip
curl -fSL "$base/panoptic_annotations_trainval2017.zip" -o masks.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
echo 'c05f76d2129b6b561eb70efe16e7006df62f73fb92889132d373b9d90e31a370  masks.zip' | sha256sum -c -
python prompts.py
echo '2525a6d42824b3f0376d5a84b3d4b59d180f1a13bdbca3679bc03805fa02f345  prompts.json' | sha256sum -c -
python extract.py
echo '71fe2fbdd8b632341b093fd9564596c1bdc730ff6b8ff9fa678006d49611b4e3  surface.json' | sha256sum -c -
python build.py --unpack
node validate.cjs
python validate.py
git diff --exit-code -- predictions.json validation_report.json
```

The mask fit uses six worker processes for training and two for validation. The JS evaluation used Node 18.20.4. It calls the surface selector with a stub for the object planner. The previous renderer's setting is evaluated directly from its language model. Rows in predictions.json start with the validation image ID, followed by pairs of surface and backdrop indices for the target, most frequent class, previous predictor, independent estimates, compatibility correction and final learned policy. One-based IDs refer to the ordered base and back arrays in surface.json. The audit uses 5,000 image bootstrap replicates.

## Full image comparison

Install the Python packages listed above and use a CUDA host for the external reference and evaluators. Start with the supplied checkpoint and prompts. The scripts use the pinned reference revision and PyTorch builds in [reference.sh](../reference.sh). The gallery download step must recover the same source images for a comparable similarity screen.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build.py --studio-only
python build.py --unpack
python gallery.py
git diff --exit-code -- gallery.json
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py >ref.log 2>&1
bash run.sh >run.log 2>&1
for d in archive previews; do mv "$d" "$d.previous"; done
bash measure.sh >bench.log 2>&1
python effects.py
python joint.py
(cd ../world && python build.py --studio-only)
python baseline.py
python locked.py --render
python locked.py --score
python locked.py
python room.py --render
python room.py --score
python room.py
```

Batch generation uses up to three independent browser processes. Its individual times are incidental. The timed replays run sequentially in fresh processes and verify PNG hashes. Compare hashes.txt with the original in archive.previous to verify that a fresh run also agrees with the published version. The external scorer emits a two-way margin on indices 0 through 39. Only 0 through 31 form genuine pairs and enter the paired metrics. The locked experiment passes the main subject alone to the foreground planner and the original full caption to surface prediction. It scores against the original 96 captions. The repeated reference scores in this diagnostic are ignored.

The separate [room test](room.py) was added after inspecting the primary metrics. It reproduces the foreground and world parameters for changed cases, copies unchanged Explicit PNGs and verifies the hash differences before reporting metrics. It runs a new scoring pass. Both the locked-text field and this exploratory option were added after primary rendering. Neither is used to construct the five primary generation conditions.

## Optional human assessment

After regenerating the PNGs, `python blind.py review --seed 294731` creates a full-resolution randomized ballot for Explicit versus SANA-Sprint. Keep review.key.json separate. Open review/index.html, vote and export the responses. Run `python blind.py review --score votes.json`. The ballot hides method names, though style may reveal them. No human ratings are included.
