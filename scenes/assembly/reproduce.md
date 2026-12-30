# Reproducing the part transfer experiment

Use a checkout of `experiment/assembly` and work in `scenes/assembly`. Keep the adjacent [strokes experiment](../strokes/) in place. It supplies the source sketches in compiled form, the WordNet license and the base rasterizer. All commands below assume this working directory.

## Build offline

Python 3.10 and the standard library are sufficient to fit the part rules and build both HTML files.

```sh
python prompts.py
python fit.py
python build.py
git diff --exit-code -- parts.json prompts.json
```

Open **assembly_studio.html** for the generator or **assembly_study.html** for the generator with archived comparisons. Use `python build.py --studio-only` to skip the archive. The base engine is adapted at build time to expose literal program selection, the color palette and optional colored strokes. The fit does not read prompts or scores.

## Generate and inspect programs from Node

Tested on Node 24.24.0. Node and Chromium can rasterize the same plan differently. All benchmark PNGs use Chromium.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs "A yellow apple with rabbit ears and a smiling face" sample.png 9471 contact
node coverage.cjs
git diff --exit-code -- coverage.json
```

```js
const {render} = require('./draw.cjs')
const {png,program} = render('A red teapot with two wheels',1826183232)
console.log(program.plan.objects.map(o=>[o.name,o.strokeIDs,o.rule,o.correction]))
```

The output includes the host, followed by one or two layers per part. The selected donor and its drawing IDs, learned box, pen movements, translation, scaling and color are recorded. The same compiled file also exports `run` for the plan alone and `draw` for rendering an edited plan. The coverage test counts correct literal name selection and valid plans across the whole catalog. It does not measure the quality of the output.

## Recompute the published report on CPU

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install numpy==2.2.6 pillow==12.3.0 opencv-python-headless==5.1.0.95
python geometry.py
python analyze.py
python roles.py
git diff --exit-code -- report.json geometry.json
cat archive/*.chunk | tar tzf -
```

This reads the original score records, pixel measurements, nearest neighbors and timings. The archive also contains all 960 heuristic plans, the reference timing log and 1,152 SHA-256 hashes. The previews are 256 px WebP images. Original PNGs can be regenerated with the commands below.

## Browser CLI and replay

The measured system used Debian Bookworm, Python 3.10 and system chromium-headless-shell 156.0.8078.159 with fonts-dejavu-core. Playwright uses the system executable when available. Browser builds, OS and fonts may affect byte comparisons.

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m playwright install chromium --only-shell
python sample.py "An illustration of a red teapot with two wheels." --seed 1826183232 --out sample.png
python smoke.py
python sample.py --replay
```

The last command checks 192 hashes and replaces export_ms.json with local timings. Both CLIs support `prior`, `body`, `loose`, `fixed` and `contact`. Use a fresh checkout or a separate worktree to keep your own timings and reports separate.

## Regenerate all images and scores

Use a Linux CUDA host with a 24 GB GPU for the external reference and scorer. Install system packages for Chromium, fonts, OpenGL and GLib. Install the CPU dependencies above. To fully refit the older 345-category library, see [the previous reproduction guide](../strokes/reproduce.md). The comparison below uses the committed library and fetches the original sketch vectors for nearest-neighbor checks only.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install requests
(cd ../strokes && python fetch.py)
python prompts.py
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py >ref.log 2>&1
for d in archive previews; do mv "$d" "$d.previous"; done
bash run.sh >run.log 2>&1
bash measure.sh >bench.log 2>&1
cat archive.previous/*.chunk | tar xzOf - hashes.txt | cmp - hashes.txt
```

[Reference setup](../reference.sh) pins NVIDIA SANA-Sprint 1.6B 1024px revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`. The [reference runner](../context/reference_run.py) uses one step and BF16. CUDA inference can vary by hardware and software version. Batch export runs three heuristic workers. The two timed replays run serially, one image per call. The scorer runs in its own environment after generation. No scores select seeds, donors or output images.

To collect human ratings, run `python blind.py review --seed 86721` after generating all PNGs. Keep review.key.json separate from the review directory. Open review/index.html, export the completed votes, then run `python blind.py review --score votes.json`. The pictures can reveal their source by style. No human judgments are included in this report.
