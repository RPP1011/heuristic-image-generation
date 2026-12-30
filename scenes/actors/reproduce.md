# Reproduce the actor study

Use a fresh checkout of branch `experiment/actors` and work from `scenes/actors`. The full commands overwrite measurements, so run them in a disposable checkout. The recorded run used Debian 12, Python 3.10.22, Chromium headless shell 156.0.8078.159 and DejaVu Sans.

## Build and audit without a GPU

```sh
python build.py
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python audit.py
python ceiling.py
git diff -- report.json audit.json ceiling.json
```

Only the standard library is needed to build the HTML. Open **actor_study.html** to browse all eight methods or **actor_studio.html** for generation only. Pass `--studio-only` to skip the gallery. The Python report reads saved scores, detections, image hashes, object programs, source credits and timings. Inspect the raw tables with `cat archive/*.chunk | tar tzf -`.

## CLI and browser checks

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python -m playwright install chromium --only-shell
python sample.py 'A man in a blue dress shirt and tie sitting in an office chair.' --seed 475736886 --mode actors --out first.png
python smoke.py
(cd ../binding && python build.py --studio-only)
python baseline.py
python sample.py --replay
```

Each draw also exports a JSON program. The CLI defaults to `actors`. Other modes are `joint`, `pose`, `scale`, `coupled`, `material` and `context`. Playwright prefers an installed chromium-headless-shell. The replay checks all 192 combined PNGs before writing export_ms.json. Fonts, platform or browser version can change PNG bytes.

## Node without a browser

The optional Node bundle uses the same JavaScript and model as the studio with a different canvas implementation. It produces a PNG and JSON record. Install the pinned canvas package in the checkout before going offline. We used Node 24.24.0.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs 'A man sitting on a wooden chair.' sample.png 23453 actors
```

Use `const {render}=require('./draw.cjs')` and `await render(text, seed, mode)` in a long-lived Node process to get `{png,program}`. The browser and Node outputs can differ in fonts and rasterization. The benchmark uses Chromium throughout.

## Recreate the prompt manifest

The supplied prompts.json is sufficient to render. To verify how we sampled it from [COCO](https://cocodataset.org/) and earlier manifests, run these commands from the same directory.

```sh
set -e
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '13d1e226afc35600eca1c353b9d32a7ab524acdaa420c1b634fe138d721df376  prompts.json' | sha256sum -c -
```

## Refit the people and word counts

Skip this step to use the supplied checkpoint. With anno.zip in place and the packages above installed, run

```sh
python learn.py
cat checkpoint/*.chunk | sha256sum
python words.py
git diff --exit-code -- actor_credits.json anchors.json words.json
```

The compressed checkpoint fingerprint was `02ea3ea469f9da7dc0cbbbd8573934bb06c93348aafee77cbc44d58c7fbcb90e`. Compression and image encoders can vary by build. The script uses COCO train2017 keypoints, segments and captions. It fetches 120 candidates, checks the selected originals against the saved credit manifest and retains 94 with author and URL. Keep the manifest for reproduction. Without it the script queries attribution again and availability can change. The other object, layout and motion models are inherited from earlier experiments.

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
python audit.py
python ceiling.py
(cd ../binding && python build.py --studio-only)
python baseline.py
```

All systems get the same captions and seeds. Ignore the legacy scorer's swap fields. These prompts are independent. The original run added `context` after inspecting 12 previews, ran detection separately for it, merged the records and rescored the full set. The archived run.log covers the initial six heuristic arms. The supplied run.sh does all seven in one pass. The timed replays run sequentially and verify hashes before writing their results. To check byte identity against the published set, keep the original checkout and compare its archived hashes.txt against the new one.

## Optional blind review

After regenerating matching files, run `python blind.py review --seed 294731`. Open **review/index.html** and export the votes. Keep the adjacent key separate. Use `python blind.py review --score votes.json` to summarize visual quality and prompt adherence for the combined renderer versus the reference. The ballot hides system names and randomizes sides. Styles may identify the systems. Ties count as half. No human votes were used in these results.
