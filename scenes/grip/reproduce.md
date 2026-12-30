# Reproducing the grip study

Use branch `experiment/grip` in `scenes/grip` on Linux with Python 3.10. Keep the neighboring [stroke](../strokes/), [assembly](../assembly/) and [pose](../clay/) directories. Run experiments in a clean working copy because replays overwrite measurements.

## Generate locally

The HTML build uses only the Python standard library and the checked-in models. Open **grip_study.html** locally for the interactive controls, code traces and all 192 comparison strips. For the editor alone use **grip_studio.html**. Neither needs a network connection.

```sh
python build.py
# Or just the editor
python build.py --studio-only
```

For server use with Node 24, build the CommonJS module. Canvas implementations may return slightly different pixels.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs "A woman with an umbrella" sample.png 2004918416 cut
```

```js
const {render} = require('./draw.cjs')
const {png,program} = render('A man with a tennis racket',37,'cut',{
  strength:0.7,light:225,depth:1.1
})
console.log(program.plan.selection)
```

Both command lines support `posed`, `boxes`, `snap`, `cut` and `native`. The last mode reuses both contours from one source for comparison.

## Recompute from archived traces

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python geometry.py
python analyze.py
git diff --exit-code -- geometry.json report.json
cat archive/*.chunk | tar tzf -
```

This checks 960 heuristic traces and 1,152 scores and digests. It remeasures contact geometry from the programs. It uses stored timing and pixel measurements. Recreating the latter needs full-size images. The archive includes reference logs. The site uses compressed thumbnails only for review.

## Browser checks

The measurement system used the Python 3.10 Bookworm container with Debian chromium-headless-shell 156.0.8078.159 and fonts-dejavu-core. The driver prefers the system executable. If it is absent, install the Playwright Chromium shell. Browser builds, fonts and operating systems may change PNG digests.

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95
python -m playwright install chromium --only-shell
python sample.py "A woman twirling a floral print parasol umbrella." --seed 2004918416 --out sample.png
python smoke.py
python sample.py --replay
```

## Refit from annotations

The models can run directly from the published checkpoints. To refit, download the [COCO 2017 annotation archive](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip). No photographs are read. To regenerate the prior pose catalog first, run `python learn_pose.py` in [clay](../clay/) with a copy of anno.zip there. For the earlier sketch and part fitting steps see the [assembly guide](../assembly/reproduce.md).

```sh
set -e
python -m pip install ijson
curl -fL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
python prompts.py
python fit.py
python validate_links.py
git diff --exit-code -- prompts.json outlines rules.json links.json
```

## Full reference and evaluation

The reference and external scoring need CUDA. The reference uses the [pinned setup](../reference.sh) and [one-step BF16 runner](../context/reference_run.py) for NVIDIA SANA-Sprint 1.6B 1024px revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`. OpenCLIP ViT-B/32 with OpenAI weights and the LAION linear aesthetic head run in a separate process. No scorer output is passed back into image generation.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python prompts.py
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py >ref.log 2>&1
for d in archive previews; do mv "$d" "$d.previous"; done
bash run.sh >run.log 2>&1
bash measure.sh >bench.log 2>&1
python time_contact.py
cat archive.previous/*.chunk | tar xzOf - hashes.txt | cmp - hashes.txt
```

The last line checks exact reproducibility against the posted images. Different GPU models and software versions may give different results. The timed replays use sequential prompts and use a batch size of one, after the model is loaded. The initial export can run up to three heuristic workers. Do not compare concurrent export times directly to the sequential replay. The additional contact-only replay here originally overlapped the pixel-distance analysis on CPU for part of its run.

After generating the PNGs, use `python blind.py review --seed 86721` and keep review.key.json separate. Review 192 pairs at review/index.html, export the votes and run `python blind.py review --score votes.json`. Style may reveal the source. No votes are included.
