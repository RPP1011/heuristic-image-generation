# Reproduce the Fusion study

Check out `experiment/fusion` in RPP1011/Heuristic-Learning. Use a fresh working tree in `scenes/fusion` with the adjacent [stroke](../strokes/), [assembly](../assembly/), [surface](../clay/), [contact](../grip/), [drawing](../ink/) and [layout](../syntax/) directories intact. Replays overwrite measurements. The benchmark used Linux, Python 3.10, Chromium Headless Shell 156.0.8078.159 and DejaVu fonts.

## Generate locally

Download [fusion_studio.zip](fusion_studio.zip) and open the extracted HTML offline. To rebuild it or get the larger comparison gallery, use standard Python.

```sh
python build.py
python pack.py
python explore.py
```

Run `python tint.py build` to generate the separate **tint_studio.html** follow-up from the full editor. Open **fusion_lab.html** to view predicted panel labels and regenerate luma examples live. Open **fusion_study.html** for the two-seed gallery of 96 prompts. Use `python build.py --studio-only` for only the standalone editor. The lab SHA-256 is `66b6362eedaf5e5c00166beedc0040ff5006c6084accdb530c73c71ac263d31c`. The studio SHA-256 is `6bd51a232316be89d66b7c975c89698399f27358e7893349fc4d02b55aa39d2e`. The gallery SHA-256 is `35a6c34222d399a13d2c7a51b1de440fb548c1c8fa0706225b2c4b5986514c3b`.

For Node 18 or newer, build the standalone CommonJS module. Pixel encoding can differ from the browser's.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs 'A red airplane above a blue chair and beside a yellow truck' sample.png 9471 fusion
```

```js
const {render} = require('./draw.cjs')
const {png,program} = render('A blue bird below a red umbrella',124,'fusion',{strength:1})
console.log(program.plan.objects.map(o => o.photo))
```

Choose `compose`, `mask`, `mean`, `natural` or `fusion`. Each rendered photograph layer includes attribution in the exported program. Retain that JSON and credit the sources if sharing an image.

## Recompute reports on CPU

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python sensitivity.py
python broad.py report
python attribution.py
python tint.py report
git diff --exit-code -- report.json
cat archive/*.chunk | tar tzf -
```

The archive contains 960 heuristic traces, 1,152 score rows, 1,152 PNG digests and reference logs. The report reads committed time, pixel and encoder measurements. The sensitivity report reads the separate threshold results. Recomputing pixel measurements requires the full images.

## Refit and test

```sh
set -e
python -m pip install requests scipy==1.15.3 playwright==1.66.1 psutil==7.2.2 opencv-python-headless==5.1.0.95
python coco.py
python replay_fit.py
python prompts.py
git diff --exit-code -- prompts.json fields/ sources.json
python build.py
# If the Debian chromium-headless-shell binary is missing
python -m playwright install chromium --only-shell
python sample.py 'A red bird to the left of a blue bed on a plain white background.' --seed 664249973 --out test.png
python smoke.py
python sample.py --replay
```

The annotation download checks the public COCO archive against its published object digest. The pinned replay checks all 336 source photo digests and reconstructs each quantized field. It requires access to COCO training images, or their cached originals in `cache/`. Floating point differences across machines can break exact comparisons. For a fresh selection run `python fit.py` in a new checkout with an empty `fields/` directory. This selects shapes from train2017, discards images without Flickr attribution and writes a new checkpoint. Source availability and metadata may change. Prior checkpoints are reused unchanged. See [the earlier guide](../ink/reproduce.md) to rebuild them. Browser versions and operating systems can affect PNG hashes.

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
sprint/bin/python attribution.py --measure
python broad.py select
python broad.py render
sprint/bin/python broad.py reference
sprint/bin/python broad.py score
python extra.py
python tint.py render
sprint/bin/python tint.py score
python explore.py --test
```

The initial render may run three workers. Reported times use separate sequential replays after loading. The [generalization test](broad.py) verifies the PartiPrompts TSV checksum and excludes the 96 rows from Ink and Syntax. Its committed scores identify zero-based rows after the header. Run `python blind.py review` after generating the main images for a random-order 192-pair inspection. Keep the key separate. After exporting votes, use `python blind.py review --score votes.json`. The published measurements include no reviewer votes.
