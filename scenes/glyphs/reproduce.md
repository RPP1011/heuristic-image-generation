# Reproduce the pattern study

Use `scenes/glyphs` on `experiment/shared-patterns` as the working directory. Use a fresh checkout for full runs as fitting, scoring and replay replace local results. The recorded environment used Python 3.10.22 on Debian 12, Chromium headless shell 156.0.8078.159, DejaVu Sans and GNU utilities. Fonts and browser versions can affect PNG hashes.

## Build and recompute the reports

```sh
python build.py
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python checks.py
python -c 'import audit; audit.report()'
git diff -- report.json objects.json reuse.json
```

The standard-library builder writes `pattern_studio.html` and `pattern_study.html`. The first file omits the photo strips and study images. The second adds the previous renderer, 896 thumbnails, scores, detections and programs. Use `--studio-only` to skip the latter. The browser needs no network or server. The reports use archived results. Run the checks before replacing the timing logs to recover the published figures.

[Archive](archive), [extension](extension) and [previews](previews) are gzip-compressed tar files split into ordered chunks. For example, use `cat archive/*.chunk | tar tzf -`. The extension contains the exploratory first-source direction run including its isolated scores. The [pattern checkpoint](checkpoint) contains gzip-compressed JSON in the same chunk format. [The patch measurements](patches.json.gz) include nearest correlations for each eligible location, rounded to four decimals. Regenerate the full PNGs using the commands below.

## CLI and offline browser tests

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m playwright install --with-deps chromium
python smoke.py
python sample.py 'A cat to the left of a backpack on the floor near a window.' --seed 399729744 --out cat.png
python sample.py --replay
```

Playwright prefers a system `chromium-headless-shell` on PATH. Minimal containers may require libatomic1. CLI modes are `sample` (default), `vote`, `tone`, `shuffle` and `primary`. The sample writes both PNG and JSON. Smoke checks compare 35 PNG digests across five modes and cover the absence of photo strips, surface scales, shape controls, overlays, gallery and phone width. Replay checks all 128 sampled outputs against benchmark hashes before recording local times.

## Refit the pattern library

No downloads of original source photographs are required. [The earlier bank](../views/README.md) already includes the registered surfaces used for fitting. The browser dependencies and SANA-Sprint are unnecessary for this step.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 scikit-learn==1.7.2
python build.py --unpack
python learn.py
sha256sum views.json glyphs.json
mv checkpoint checkpoint.previous
mkdir checkpoint
gzip -nc glyphs.json | split -b 490000 -d --additional-suffix=.chunk - checkpoint/g
python checks.py
python build.py --studio-only
```

The recorded digests were

```text
3b3f8a9dec12a32212cabc4ca2670d46f824e8815dbca3e525bcac11af546552  views.json
c642b092a5c60621438724175e830bb81e39ca528556dda8020de234e416e6f4  glyphs.json
```

Machine arithmetic can affect k-means. Use the published checkpoint for byte-level comparisons. The support checks validate the current model. Recognition scores refer to the archived renders until you regenerate those as well.

## Regenerate the prompt set

The included prompts suffice for rendering. To rebuild them from COCO captions run

```sh
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '1983228eb7f041a79028d17660cc24968d449e032ada2fb91d7a395c698eb489  prompts.json' | sha256sum -c -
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

The first-source control was evaluated separately after the main comparison. It references the original SANA-Sprint PNG directory via a symlink. Keep the primary run in its own directory so it does not alter the original comparison.

```sh
python primary.py
python isolate_primary.py
(cd primary && ../sprint/bin/python ../../relations/score.py && ../sprint/bin/python ../../forms/detect.py && ../sprint/bin/python ../judge_primary.py)
python extra.py
mv extension extension.previous
mkdir extension
gzip -nc extension.tar | split -b 490000 -d --additional-suffix=.chunk - extension/x
python audit.py
python build.py
python smoke.py
sprint/bin/python time_reference.py
python sample.py --replay
python analyze.py
python checks.py
```

Time the two replays sequentially with no other render or scoring jobs running. Do not compare the internal browser draw times to GPU inference times as their boundaries differ. The final report uses the prompt-to-PNG replay logs.
