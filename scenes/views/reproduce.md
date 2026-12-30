# Reproduce view selection

Start each section from `scenes/views` on `experiment/view-selection`. Use a disposable checkout for full reruns as they replace reports, timings and archives. The recorded host used Debian 12, Python 3.10.22, Chromium headless shell 156.0.8078.159, DejaVu Sans and GNU utilities. Browser versions, fonts and hardware can affect hashes.

## Offline build and checks

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python checks.py
git diff -- report.json checks.json
```

The builder needs only Python and this repository. Open `view_studio.html` for the generator or `view_study.html` to inspect all six arms. Pass `--studio-only` to skip the study edition. The last three commands recompute the main metrics, source and layout assertions, timing summaries and image-cluster bootstrap from archived measurements. Run before overwriting the timing logs. The [archive](archive) is a gzip-compressed tar split into ordered chunks. To view the contents run `cat archive/*.chunk | tar tzf -`. It includes hashes, program traces, scores, detections, the patch audit and run logs. Full-size draws can be regenerated with the commands below.

## Browser and CLI tests

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0
python -m playwright install --with-deps chromium
python smoke.py
python sample.py 'A dog to the left of a horse in an open pasture.' --seed 626299133 --out dog.png
python sample.py --replay
python build.py --unpack
python audit.py
```

Playwright prefers `chromium-headless-shell` on PATH. Minimal containers may need libatomic1. The sample writes a PNG and adjacent JSON program. Use `--mode typical`, `contrast`, `transfer` (default) or `single`. The smoke test compares 28 PNG hashes, exercises controls and checks gallery and phone layouts. Replay checks all 128 transfer hashes before saving local export timings. The audit checks registered sources in canonical coordinates. Run `python batch.py > render.log` for all 640 heuristic drawings, including the legacy renderer.

## Refit the view bank or rerun validation masks

The shipped checkpoint is sufficient for the main experiment. To repeat just the mask evaluation, unpack it, obtain the annotations and skip the refit block. The fitting code imports the existing [mask utilities](../forms/fit.py) and [registration](../quilt/register.py).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 requests==2.34.2 pillow==12.3.0
python build.py --unpack
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '584c248b75647d932cab131989424011fbad899ba1c5afbb82f5d4c48f8d9a3b  prompts.json' | sha256sum -c -
```

Optional refit with network access for COCO photos and Flickr metadata

```sh
python learn.py
mv checkpoint checkpoint.previous
mkdir checkpoint
tar czf - views.json credits.json | split -b 490000 -d --additional-suffix=.chunk - checkpoint/c
gzip -nc ranking.json > ranking.json.gz
python build.py --studio-only
```

If `ranking.json` exists the learner reuses it. A clean checkout contains only the compressed copy. The actual contributing images and credit coverage depend on availability. Source digests are in the unpacked `credits.json`. Use the original checkpoint for exact published replays.

```sh
python masks.py
gzip -nc mask_predictions.json > mask_predictions.json.gz
python checks.py
```

## Head-to-head generation and independent judges

Use a fresh checkout with the browser dependencies above, NumPy, a CUDA host, network access and space for the weights. The [installer](../reference.sh) creates a separate environment for the pinned SANA-Sprint model and external evaluation. The reference runs at one step, 1024 × 1024, bfloat16. Do not mix heuristic and reference dependencies. The inherited scoring script's auxiliary margin fields assume 40 paired prompts and are ignored here. The actual boundary is 32.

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
python audit.py
python sheets.py
mv archive archive.previous
mv previews previews.previous
mkdir archive previews
gzip -nc strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
tar czf - scores.json reference_run.jsonl ref.log hashes.txt render.log traces.jsonl detections.json audit.json | split -b 490000 -d --additional-suffix=.chunk - archive/a
python analyze.py
python build.py
python smoke.py
python sample.py --replay
sprint/bin/python time_reference.py
python checks.py
```

## Additional tests

Run after unpacking with the above environments installed. The isolation test renders all three views of each non-person class on gray for five methods. The retest renders transfer on the [previous prompts](../grounding/prompts.json) and reuses that study's frozen comparator scores.

```sh
python isolate.py
sprint/bin/python judge_isolated.py
python repeat.py
(cd retest && ../sprint/bin/python ../../forms/detect.py)
sprint/bin/python judge_repeat.py
```

Per-draw results are in [isolated_scores.json.gz](isolated_scores.json.gz) and [retest.json.gz](retest.json.gz).
