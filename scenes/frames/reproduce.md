# Reproduce the scene planning study

Use a fresh checkout of branch `experiment/frames` and work from `scenes/frames`. The full comparison, CLI replays and index rebuild overwrite measurements, so run them in a disposable checkout. The recorded run used Debian 12, Python 3.10.22, Chromium headless shell 156.0.8078.159 and DejaVu Sans.

## Build and audit without a GPU

```sh
python build.py
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python inventory.py
python layers.py
git diff -- report.json inventory.json layers.json
```

Only the standard library is needed to build the HTML. Open **frame_study.html** to browse all seven methods or **frame_studio.html** for generation only. Pass `--studio-only` to skip the gallery. The Python report reads saved scores, detections, image hashes, object programs, source credits and timings. Inspect the raw tables with `cat archive/*.chunk | tar tzf -`.

## CLI and browser checks

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python -m playwright install chromium --only-shell
python sample.py 'a living room with couches a tv and fireplace' --seed 2059484540 --mode frames --out first.png
python sample.py 'A boy is riding a skateboard on a wall.' --seed 314 --mode supplied --spec 'person | ride | skateboard' --out second.png
python check.py
python smoke.py
(cd ../binding && python build.py --studio-only)
python baseline.py
python sample.py --replay
```

Each draw also exports a JSON program. The CLI defaults to `frames`. Other text-only modes are `joint`, `layout` and `roles`. The `supplied` and `guided` controls take an extra `--spec` argument, which is never used in automatic modes. Playwright prefers an installed chromium-headless-shell. The replay checks all 192 combined PNGs before writing export_ms.json. Fonts, platform or browser version can change PNG bytes.

## Node without a browser

The optional Node bundle uses the same JavaScript and model as the studio with a different canvas implementation. It produces a PNG and JSON record. Install the pinned canvas package in the checkout before going offline. We used Node 24.24.0.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs 'A man sitting on a wooden chair.' sample.png 23453 frames
```

Use `const {render}=require('./draw.cjs')` and `await render(text, seed, mode)` in a long-lived Node process to get `{png,program}`. The browser and Node outputs can differ in fonts and rasterization. The benchmark uses Chromium throughout.

## Recreate the prompt manifest

The supplied prompts.json is sufficient to render. To verify how we sampled it from [COCO](https://cocodataset.org/) and earlier manifests, run these commands from the same directory.

```sh
set -e
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '6ad0ecb01f35aaaab0b8766da1b26c2049ec59c1be41f614b57facf215787139  prompts.json' | sha256sum -c -
```

## Rebuild the index and audit the planner

The checkpoint rebuild only needs anno.zip, Python and the inherited list of category names. The separate plan-only check uses Node (18.20.4 in this run), without canvas or any renderer dependency.

```sh
python fit.py
cat checkpoint/f*.chunk | sha256sum
python build.py --studio-only
python inventory.py --generate
git diff -- inventory.json
```

The gzip stream had SHA-256 `f575b2182ff8035ddbe30db59f0e0cf6d36459be421514b9c4e8348ee789f973` in this environment. Compression may vary. The decompressed index contains category names, sorted words and bigrams, scene rows and inverted postings. Each scene starts with a COCO training ID followed by groups of five integers (category index, center x, center y, width, height). Coordinates are in 255ths of the image size. The upper bits of a posting select the scene row. The two low bits give the number of agreeing captions minus one, clipped at three.

The supplied inventory.json.gz contains prompts, seeds, predicted boxes and validation annotations. The Node process receives only text and seed. The Python process scores plans after inference. No training pixels are needed for the new index. Fitting the inherited object library is a separate task documented in earlier experiments.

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
python layers.py --render
python layers.py --score
python layers.py
(cd ../binding && python build.py --studio-only)
python baseline.py
```

All systems get the same captions and seeds. Only the two manual controls also receive plans.json entries. Ignore the legacy scorer's swap fields. These prompts are independent. The layer diagnostic checks each foreground record against traces.jsonl and uses the same prompt order throughout. To recover the gray versus permuted difference directly, subtract their top-1 indicators for each key in layer_scores.json, average within each pair of seeds, then call `analyze.summary` on the 96 differences. The layer diagnostic was added after reviewing the changes in object lists. The viewer vocabulary panel was corrected after the initial render. Replays on the corrected page matched all combined PNGs. It is separate from the primary comparison and never supplies candidates to the planner. The timed replays run sequentially and verify hashes before writing their results. To check byte identity against the published set, keep the original checkout and compare its archived hashes.txt against the new one.

## Optional blind review

After regenerating matching files, run `python blind.py review --seed 294731`. Open **review/index.html** and export the votes. Keep the adjacent key separate. Use `python blind.py review --score votes.json` to summarize visual quality and prompt adherence for the combined renderer versus the reference. The ballot hides system names and randomizes sides. Styles may identify the systems. Ties count as half. No human votes were used in these results.
