# Reproduce the layout study

Check out `experiment/syntax` in RPP1011/Heuristic-Learning. Use a fresh working tree in `scenes/syntax` with the adjacent [stroke](../strokes/), [assembly](../assembly/), [surface](../clay/), [contact](../grip/) and [drawing](../ink/) directories intact. Replays overwrite measurements. The benchmark used Linux, Python 3.10, Chromium Headless Shell 156.0.8078.159 and DejaVu fonts.

## Generate locally

Download [syntax_studio.zip](syntax_studio.zip) and open the extracted HTML offline. To rebuild it or get the larger comparison gallery, use standard Python.

```sh
python build.py
python pack.py
```

Open **syntax_study.html** for the two-seed gallery of 96 prompts. Use `python build.py --studio-only` for only the standalone editor. The studio SHA-256 is `1597109fee41936645c5834f77a2de99caf15e9c86f48dd0ff5d24c227b81298`. The gallery SHA-256 is `9ffe5dc6f0fb46b31f9c20432de815f66d43f2636a85aadd45bde8dd973ae252`.

For Node 18 or newer, build the standalone CommonJS module. Pixel encoding can differ from the browser's.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs 'A red teapot above a blue chair and beside a yellow tree' sample.png 9471 compose
```

```js
const {render} = require('./draw.cjs')
const {png,program} = render('A blue bird below a red umbrella',124,'compose',{strength:1})
console.log(program.plan.layout)
```

Choose `scene`, `strip`, `pair`, `link` or `compose`. Programs expose selected drawing IDs and every layout constraint. A prompt outside the layout grammar uses the previous engine.

## Recompute reports on CPU

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python sensitivity.py
python broad.py report
git diff --exit-code -- report.json
cat archive/*.chunk | tar tzf -
```

The archive contains 960 heuristic traces, 1,152 score rows, 1,152 PNG digests and reference logs. The report reads committed time, pixel and encoder measurements. The sensitivity report reads the separate threshold results. Recomputing pixel measurements requires the full images.

## Refit and test

```sh
set -e
python -m pip install ijson playwright==1.66.1 psutil==7.2.2 opencv-python-headless==5.1.0.95
python coco.py
python fit.py
python prompts.py
git diff --exit-code -- layout.json prompts.json
python build.py
# If the Debian chromium-headless-shell binary is missing
python -m playwright install chromium --only-shell
python sample.py 'A red frog to the left of a blue banana on a plain white background.' --seed 1582405250 --out test.png
python smoke.py
python sample.py --replay
```

The annotation download checks the public COCO archive against its published object digest. The fit reads only training annotations. Prior checkpoints are reused unchanged. See [the earlier guide](../ink/reproduce.md) to rebuild them. Browser versions and operating systems can affect PNG hashes.

## Regenerate benchmarks

Install a CUDA environment for the separate reference and scoring processes. The [setup script](../reference.sh) pins NVIDIA SANA-Sprint 1.6B 1024px revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`. The [runner](../context/reference_run.py) uses one BF16 step and one image per seed. The scorer uses OpenCLIP ViT-B/32 with OpenAI weights and a separate LAION linear aesthetic head. The renderer has no access to these weights or scores.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py >ref.log 2>&1
for d in archive previews; do mv "$d" "$d.previous"; done
bash run.sh >run.log 2>&1
bash measure.sh >bench.log 2>&1
cat archive.previous/*.chunk | tar xzOf - hashes.txt | cmp - hashes.txt
python sensitivity.py --measure
python broad.py select
python broad.py render
sprint/bin/python broad.py reference
sprint/bin/python broad.py score
python extra.py
```

The initial render may run three workers. Reported times use separate sequential replays after loading. The [generalization test](broad.py) verifies the PartiPrompts TSV checksum and excludes the preceding study's 48 rows. Its committed scores identify zero-based rows after the header. Run `python blind.py review` after generating the main images for a random-order 192-pair inspection. Keep the key separate. After exporting votes, use `python blind.py review --score votes.json`. The published measurements include no reviewer votes.
