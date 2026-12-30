# Reproduce the contour study

Run from `scenes/grammar` on `experiment/contour-grammar` in a fresh checkout. Use a copy when regenerating data as scripts replace reports, weights and timing logs. The recorded system used Debian 12, Python 3.10.22, Node 18.20.4, Chromium headless shell 156.0.8078.159, DejaVu Sans and GNU utilities.

## Build locally and check archived results

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python checks.py
git diff -- report.json checks.json
```

The standard-library builder writes a 6.8 MiB offline generator and a 21 MiB study with the earlier model, all 768 previews, scores, detections and programs. Use `--studio-only` to skip the larger file. [Archive](archive), [previews](previews) and [checkpoint](checkpoint) are gzip-compressed tar streams split into consecutive chunks. Inspect with `cat archive/*.chunk | tar tzf -`. The archive includes SHA-256 hashes for full PNGs. [Isolated results](isolated_scores.json.gz) contain 1,185 scored records and assignments. The post-hoc axis test has its own [programs](axis.json.gz) and [detections](axis_detections.json).

## Render, inspect and verify

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m playwright install chromium --only-shell
python sample.py 'A cat to the left of a backpack on the floor near a window, in soft light.' --seed 859789755 --out cat.png
python smoke.py
python sample.py --replay
```

The CLI uses a system `chromium-headless-shell` if present and falls back to Playwright's browser. Fonts, browser and platform can affect byte comparisons. Smoke tests cover 28 hashes, surface controls, shape edits, overlays, gallery and phone width. Replay requires all 128 learned-region hashes to match before replacing export_ms.json. Use `--mode nearest`, `--mode local` or `--mode fixed` to try controls.

## Refit from the included geometry

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 scikit-learn==1.7.2
python build.py --unpack
python fit.py
sha256sum model_fit.json
```

Expected model hash is `9edadfe9042d480723ea80f7430deb8172be0e134ffc39a202cc241ffce15b0f`. The command calls Node to reconstruct training examples. It uses the previous [pattern checkpoint](../glyphs/README.md). No images, validation labels or neural weights are needed. Tree fits may vary across versions.

## Rebuild prompts and outlines from COCO annotations

```sh
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '0c4a7672f90a55aa07f7eb88d6da19f62c2cc5de412335f1b6dfb5cee9ee6ec3  prompts.json' | sha256sum -c -
python -m pip install requests pillow==12.3.0 opencv-python-headless==5.1.0.95
python build.py --unpack
python shapes.py
python fit.py
sha256sum train.json val.json geometry.json model_fit.json
mv checkpoint checkpoint.previous
mkdir checkpoint
tar czf - train.json val.json geometry.json model_fit.json | split -b 490000 -d --additional-suffix=.chunk - checkpoint/c
gzip -nc costs.json > costs.json.gz
```

Recorded hashes for the first three files follow.

```text
6f7d13f886dc2cc05d0c0ffe3b35df6f86bbcc287c0f56455f58c5b7d8997bbc  train.json
ea01c7f48cee8e39df2ca3c380a4ece9bf2d9f5728557f3bb66c2e67b9edad44  val.json
ffef2ae9dd878132d506c2676ff4cd8cbd499eb77d143a427dbd6d90789aec96  geometry.json
```

## Full image comparison

Use a CUDA host with network access, space for reference weights and images, NumPy and the browser dependencies above. [The installer](../reference.sh) pins SANA-Sprint and creates an isolated environment for the reference and judges. The inherited scoring script has auxiliary margin fields for its original set of 40 paired prompts. This analysis ignores those fields and uses the actual 32 controlled prompts.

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
python isolate.py
sprint/bin/python judge_isolated.py
python sheets.py
mv archive archive.previous
mv previews previews.previous
mkdir archive previews
tar czf - scores.json reference_run.jsonl ref.log hashes.txt render.log traces.jsonl detections.json | split -b 490000 -d --additional-suffix=.chunk - archive/a
gzip -nc strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
```

Run the replays sequentially without other scoring or rendering jobs. The auxiliary axis run uses the same detector and changes only the expected batch count. It never enters the primary results.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build.py
OMP_NUM_THREADS=2 sprint/bin/python time_reference.py
python sample.py --replay
python axis.py
OMP_NUM_THREADS=2 sprint/bin/python axis.py --judge
python analyze.py
python checks.py
python smoke.py
```

Internal inference and batch browser timings have different boundaries. The comparison uses the prompt-to-PNG logs [export_ms.json](export_ms.json) and [reference_ms.json](reference_ms.json).
