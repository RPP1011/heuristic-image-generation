# Reproduce the binding study

Use a fresh checkout of branch `experiment/binding` and work from `scenes/binding`. The full commands overwrite measurements, so run them in a disposable checkout. The recorded run used Debian 12, Python 3.10.22, Chromium headless shell 156.0.8078.159 and DejaVu Sans.

## Build and audit without a GPU

```sh
python build.py
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
git diff -- report.json
```

Only the standard library is needed to build the HTML. Open **binding_study.html** to browse all five methods or **binding_studio.html** for generation only. Pass `--studio-only` to skip the gallery. The Python report reads saved scores, detections, image hashes, object programs, source credits and timings. Inspect the raw tables with `cat archive/*.chunk | tar tzf -`.

## CLI and browser checks

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python -m playwright install chromium --only-shell
python sample.py 'A red bottle with a blue label on a kitchen counter.' --seed 605419617 --mode joint --out first.png
python probe.py
python smoke.py
(cd ../regions && python build.py --studio-only)
python baseline.py
python sample.py --replay
```

Each draw also exports a JSON program. The CLI defaults to `joint`. Other modes are `detail`, `scope` and `seat`. Playwright prefers an installed chromium-headless-shell. The replay checks all 192 combined PNGs before writing export_ms.json. Fonts, platform or browser version can change PNG bytes.

## Node without a browser

The optional Node bundle uses the same JavaScript and model as the studio with a different canvas implementation. It produces a PNG and JSON record. Install the pinned canvas package in the checkout before going offline. We used Node 24.24.0.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs 'A laptop with a green keyboard and a yellow screen.' sample.png 90210 joint
```

Use `const {render}=require('./draw.cjs')` and `await render(text, seed, mode)` in a long-lived Node process to get `{png,program}`. The browser and Node outputs can differ in fonts and rasterization. The benchmark uses Chromium throughout.

## Recreate the prompt manifest

The supplied prompts.json is sufficient to render. To verify how we sampled it from [COCO](https://cocodataset.org/) and earlier manifests, run these commands from the same directory.

```sh
set -e
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '82ac3f7f6eed3bae3b3057c1c089a80056c6d23e1a1597a079045123257a4a9d  prompts.json' | sha256sum -c -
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
python isolate.py
sprint/bin/python isolate.py --score
python views_test.py
sprint/bin/python views_test.py --score
python probe.py
(cd ../regions && python build.py --studio-only)
python baseline.py
```

All systems get the same captions and seeds. The legacy scorer also emits fields for pairs among the first 40 prompts. Only the first 32 are genuine swaps. The audit ignores the other eight pair fields. The timed replays run sequentially and verify hashes before writing their results. To check byte identity against the published set, keep the original checkout and compare its archived hashes.txt against the new one.

## Optional blind review

After regenerating matching files, run `python blind.py review --seed 294731`. Open **review/index.html** and export the votes. Keep the adjacent key separate. Use `python blind.py review --score votes.json` to summarize visual quality and prompt adherence for the combined renderer versus the reference. The ballot hides system names and randomizes sides. Styles may identify the systems. Ties count as half. No human votes were used in these results.
