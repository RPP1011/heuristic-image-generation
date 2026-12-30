# Reproduce the region study

Use a fresh checkout of branch `experiment/regions` and work from `scenes/regions`. The full commands overwrite measurements, so run them in a disposable checkout. The recorded run used Debian 12, Python 3.10.22, Chromium headless shell 156.0.8078.159 and DejaVu Sans.

## Build and audit without a GPU

```sh
python build.py
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python composition.py
python containment.py
python recognition.py
git diff -- report.json composition.json containment.json recognition.json
```

Only the standard library is needed to build the HTML. Open **region_study.html** to browse all seven methods or **region_studio.html** for generation only. Pass `--studio-only` to skip the gallery. The four Python reports read saved scores, detections, image hashes, object programs, source credits and timings. Inspect the raw tables with `cat archive/*.chunk | tar tzf -`.

## CLI and browser checks

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python -m playwright install chromium --only-shell
python sample.py 'A blue eyed dog panting as he walks by.' --seed 442461653 --mode detail --out first.png
python smoke.py
python sample.py --replay
```

Each draw also exports a JSON program. The CLI defaults to `detail`. Other modes are `contact`, `grid`, `regions`, `remix` and `source`. Playwright prefers an installed chromium-headless-shell. The replay checks all 192 detail PNGs before writing export_ms.json. Fonts, platform or browser version can change PNG bytes.

## Refit locally

This uses the existing aligned photographs, masks and source records in the views and structure checkpoints. No downloads, GPU, evaluators or language processing are needed for the fit.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -std=c++17 -fPIC -shared ward.cpp -o ward.so
python learn.py
cat checkpoint/*.chunk | sha256sum
python containment.py
```

Our compressed checkpoint SHA-256 was `76536d857419a52b520ef8ef1c3c714644e5383c79d4926ccd5fc257711108d3`. Different numerical or image libraries can change assignments or encoding.

## Recreate the prompt manifest

The supplied prompts.json is sufficient to render. To verify how we sampled it from [COCO](https://cocodataset.org/) and earlier manifests, run these commands from the same directory.

```sh
set -e
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '4551c1530e052c03627aa49d81ac0df028c1ce69846c8582db672322252427d2  prompts.json' | sha256sum -c -
```

## Full comparison

Use a CUDA machine for the independent reference and scoring scripts. The [installer](../reference.sh) pins the reference revision and dependencies. Downloading the source gallery for the similarity check is separate from running the generator. Check that gallery.json has the same source IDs as the published run, since images may become unavailable.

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
bash measure.sh
python composition.py
python objects.py
sprint/bin/python score_objects.py
python recognition.py
python object_sheet.py
```

All systems get the same captions and seeds. The legacy scorer also emits fields for pairs among the first 40 prompts. We ignore them because the prompts here are independent. The timed replays run sequentially and verify hashes before writing their results. To check byte identity against the published set, keep the original checkout and compare its archived hashes.txt against the new one.

## Optional blind review

After regenerating matching files, run `python blind.py review --seed 294731`. Open **review/index.html** and export the votes. Keep the adjacent key separate. Use `python blind.py review --score votes.json` to summarize visual quality and prompt adherence for detail versus reference. The ballot hides system names and randomizes sides. Styles may identify the systems. Ties count as half. No human votes were used in these results.
