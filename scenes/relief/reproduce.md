# Reproduce the relief experiment

Use branch `experiment/relief`. Start in `scenes/relief`. The scripts write results in the working tree. For new timing runs, work from a fresh copy. The recorded machine ran Debian 12, Python 3.10.22 and Chromium headless shell 156.0.8078.159 with DejaVu Sans. HTML builds need only Python's standard library.

## Offline generation and audit

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python local_color.py
python stable.py
python joint.py
python subjects.py
python review.py
git diff -- report.json joint.json color_report.json stable_report.json subjects.json
```

Open **relief_study.html** for generation, comparison previews and traces. Use **relief_studio.html** to omit comparisons. Run `python build.py --studio-only` when building only that version. The [subject review](review.py) generates **subjects.html**, which can filter class requests by detector result and the size of the planned box. Keep it beside **relief_study.html** to access credits.

The audit reads stored evidence. It needs neither COCO nor the reference weights. The archive includes the original hashes, traces and scored outputs. Run `cat archive/*.chunk | tar tzf -` to list its contents. The separate preview files contain WebP images at 256 pixels per side. Render again to regenerate PNGs.

## CLI and replay

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python -m playwright install chromium --only-shell
python sample.py 'A blue cup.' --seed 548775 --scene 'on a striped tablecloth' --out sample.png
python sample.py 'A close view of a red apple on a ceramic plate.' --seed 1514659526 --mode joint --out first.png
python check.py
python smoke.py
(cd ../surroundings && python build.py --studio-only)
python baseline.py
python sample.py --replay
```

Each PNG gets a matching JSON program. The default is `joint`. Select `--mode stable` for the exploratory late color binding option. Use `directed`, `tone`, `grain`, `relief` or `joint` in gallery order. `--scene` overrides the setting description. The replay checks all 192 Combined hashes and replaces export_ms.json. Playwright selects an installed chromium-headless-shell first. Exact fonts, operating system and browser builds can affect hashes.

## Node interface

Our local example used Node 24.24.0. Install the canvas implementation before going offline.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs 'A small dog on a wooden floor.' example.png 84312 joint
```

```js
const {render} = require('./draw.cjs')
const result = await render('A blue cup.', 548775, 'joint', {
  grain: 0.8, relief: 1.25,
  scene: 'a brick wall and a wooden table'
})
```

The last snippet runs inside an async function. Both finish controls accept values from 0 to 2. The result has a PNG buffer and a program object. Node and Chromium use different canvas implementations. The comparison uses Chromium.

## Freeze the comparison

The layout index was rebuilt in the experiment and its packed digest verified. No further training is required. The previous [surface selector](../surroundings/reproduce.md) and its checkpoint are unchanged. To verify the text split, download the original annotations and regenerate the captions. The prompt script checks an existing manifest for exact equality before writing.

```sh
set -e
cat ../frames/checkpoint/f*.chunk | sha256sum
# f575b2182ff8035ddbe30db59f0e0cf6d36459be421514b9c4e8348ee789f973
base=https://s3.amazonaws.com/images.cocodataset.org/annotations
curl -fSL "$base/annotations_trainval2017.zip" -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '8daf2e1ad1cd25112b6db52bda302db2243a830492063d7f48d8817f2dbd03bb  prompts.json' | sha256sum -c -
```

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
sprint/bin/python local_color.py --extract
python stable.py --render
python stable.py --score
python stable.py
python contrasts.py
(cd ../surroundings && python build.py --studio-only)
python baseline.py
cat archive.previous/*.chunk | tar xzOf - hashes.txt | cmp - hashes.txt
```

Batch generation uses up to three independent browsers. The sequential timing runs in measure.sh repeat all 192 draws per system and verify hashes. Exact reproduction can depend on browser, CPU and CUDA versions. The shared scorer emits margins for indices 0 through 39. Only indices 0 through 31 form genuine pairs. The local color test reuses the same detector in the same batch sequence for those images and verifies the score of each retained mask before extracting pixels. Run it separately from the timing passes.

The [stable intervention](stable.py) uses only the first 32 prompts and verifies equality of the two plans after removing the applied color, rendered foreground hash and light-change statistic. The tone levels, opacity hashes, sources and original prompts after color removal must agree within each pair. The scoring stage includes the same reference images to reuse the existing scorer and retains only the stable results. [The example sheet](contrasts.py) independently regenerates eight of these images and checks their digests.

## Optional human assessment

After regenerating the PNGs, `python blind.py review --seed 294731` creates a full-resolution randomized ballot for Combined versus SANA-Sprint. Keep review.key.json separate. Open review/index.html, vote and export the responses. Run `python blind.py review --score votes.json`. The ballot hides method names, though style may reveal them. No human ratings are included.
