# Reproduce the furniture study

Use a fresh checkout of branch `experiment/furniture` and work from `scenes/furniture`. The full commands overwrite measurements, so run them in a disposable checkout. The recorded run used Debian 12, Python 3.10.22, Chromium headless shell 156.0.8078.159 and DejaVu Sans.

## Build and audit without a GPU

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python material_report.py
git diff -- report.json materials.json
```

Only the standard library is needed to build the HTML. Open **furniture_study.html** to browse all six main methods or **furniture_studio.html** for generation only. Pass `--studio-only` to skip the gallery. The two Python reports read saved scores, detections, image hashes, object programs, source credits and timings. Inspect the raw tables with `cat archive/*.chunk | tar tzf -` and `cat materials/archive/*.chunk | tar tzf -`.

## CLI and browser checks

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python -m playwright install chromium --only-shell
python sample.py 'A dish of food and a drink sitting on a table.' --seed 162378077 --mode fitted --out first.png
python smoke.py
python raster.py
python atlas.py
python sample.py --replay
```

The CLI prefers an installed `chromium-headless-shell`. Each draw also exports a JSON program. The default is `contact`. Options include `solid`, `pooled`, `fitted`, `distinct`, `flat`, `block` and `transfer`. The replay checks all 192 **fitted** PNGs before writing export_ms.json. Different fonts, browser versions or platforms can change the bytes.

## Fit without any photographs

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '6550adf84b4b84ab6e17af600f97649de72ec65e21408cd4effd614991580b33  prompts.json' | sha256sum -c -
python learn.py
sha256sum furniture.json
python probe.py
python raster.py
python atlas.py
```

The [COCO](https://cocodataset.org/) annotations supply training polygons, validation polygons and captions. An exact refit here produced `d2547d635b939701d4d3273d2b1db78572d3dec2a336ed6d070ad39c4543f1a4`. Floating-point and rasterization libraries can affect the fit. The inherited renderer still uses earlier photo-derived assets. The fit itself uses geometry and category labels only.

## Full comparison

Use a CUDA host for the external reference and evaluators. The generator never imports them. The gallery script verifies the training images used for source comparisons. Their availability may change. The archived audit requires no downloads.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build.py --studio-only
python build.py --unpack
python gallery.py
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py >ref.log 2>&1
bash run.sh >run.log 2>&1
for d in archive previews materials/archive; do mv "$d" "$d.previous"; done
bash measure.sh
bash materials.sh
python material_sheet.py
python analyze.py
python material_report.py
```

The [installer](../reference.sh) pins the reference revision and package versions. Batch scripts use the same captions and seeds for all methods. The auxiliary material run links the original reference images and checks their hashes. The legacy scoring tool writes pair fields for its first 40 prompts. These prompts are independent, so both analyses ignore those fields. Time the replays sequentially on an otherwise idle machine. Resource values are sampled during the main runs.

## Optional blind review

After regenerating matching files, run `python blind.py review --seed 294731`. Open **review/index.html** and export the votes. Keep the adjacent key separate. Use `python blind.py review --score votes.json` to summarize visual quality and prompt adherence for fitted versus reference. The ballot hides system names and randomizes sides. Styles may identify the systems. Ties count as half. No human votes were used in these results.
