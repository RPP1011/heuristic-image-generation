# Reproducibility guide

Use branch `experiment/clay` and work in `scenes/clay`. Keep the adjacent [stroke library](../strokes/) and [assembly study](../assembly/) in place. These commands assume Linux and Python 3.10. Start with a fresh working tree for each rerun. Replays overwrite timing logs.

## Offline generators

The HTML builders require only the standard library. No weights, API keys or image services are needed.

```sh
python prompts.py
python build.py
python actor.py build
```

Open **clay_study.html** for the surface experiment and all 288 comparison strips or **pose_studio.html** for the human extension. The smaller **clay_studio.html** omits comparisons. Use `python build.py --studio-only` to skip reading the archive.

The main generator also runs in Node. Tested locally with Node 24.24.0. The Canvas implementation can give slightly different pixels from Chromium.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs "A red teapot with wheels" sample.png 1826183232 structure
```

```js
const {render} = require('./draw.cjs')
const {png,program} = render('A pear with a blue handle',37,'clay',{
  depth:1.1,light:225,variation:0.8
})
console.log(program.plan.objects.map(o=>[o.name,o.finish,o.strokeIDs]))
```

Both CLIs accept `contact`, `hollow`, `structure`, `light` and `clay`. The optional actor experiment uses its own browser interface and does not change these five modes.

## Recompute the summaries without a GPU

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6
python analyze.py
python compare.py
python external.py report
python actor.py report
git diff --exit-code -- report.json external/report.json people/report.json
cat archive/*.chunk | tar tzf -
```

The main archive includes PNG digests, 1,440 heuristic program traces, 1,728 score records, reference timings and the reference run log. The additional studies store image hashes and scores in their own directories. Comparisons use full-size outputs. WebP strips and contact sheets are reduced previews. The separate [pixel](pixels.json) and [color](binding.json) records are inputs to the main summary. Regenerating those measurements requires the images.

## Browser checks

The measurement system used the Python 3.10 Bookworm container with Debian chromium-headless-shell 156.0.8078.159 and fonts-dejavu-core. The driver prefers the system executable. If it is absent, install the Playwright Chromium shell. Browser builds, fonts and operating systems may change PNG digests.

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95
python -m playwright install chromium --only-shell
python sample.py "An illustration of a red teapot with two wheels." --seed 1826183232 --mode clay --out sample.png
python smoke.py
python test_actor.py
python sample.py --replay
```

## Regenerate the main study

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
cat archive.previous/*.chunk | tar xzOf - hashes.txt | cmp - hashes.txt
```

The last line checks exact reproducibility against the posted images. Different GPU models and software versions may give different results. The two timed replays are sequential and use a batch size of one, after the model is loaded. The initial export can run up to three heuristic workers. Do not compare the concurrent export timings directly to the sequential replay.

For a blinded review, use `python blind.py review --seed 86721` after generating all main-study PNGs. Keep review.key.json separate. Review the 288 pairs at review/index.html and export the completed ballot. Run `python blind.py review --score votes.json`. Style can make the sources recognizable. The results here contain no human votes.

## Independent COCO caption studies

The [COCO 2017 annotation archive](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) supplies training keypoints, bounding boxes and captions, and validation captions for testing. No COCO photographs are required. The scripts check that the generated prompt manifests exactly match the committed versions.

```sh
set -e
python -m pip install ijson
curl -fL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
python external.py select
python select_people.py
python learn_pose.py
git diff --exit-code -- poses.json
python actor.py build
python external.py render
python coverage.py
python actor.py render
python audit.py
for tool in external.py actor.py; do
    python "$tool" reference
    sprint/bin/python "$tool" score
    python "$tool" report
    python "$tool" sheet
done
```

Run the main study first to have the reference weights, aesthetic.pth and scoring environment available. Use the committed poses.json to skip the pose refit. To refit the 345-subject sketch library and part geometry, follow the [assembly guide](../assembly/reproduce.md). No photo annotations from those earlier image-based experiments are read by the sketch renderer.
