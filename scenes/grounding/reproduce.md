# Reproduce scene planning and evaluation

Run from `scenes/grounding` in a fresh checkout of `experiment/scene-grounding`. The recorded environment was Python 3.10 on Debian 12 with Chromium headless shell 156.0.8078.159, DejaVu Sans and Node.js 18. Browser versions and installed fonts can affect PNG hashes.

## Offline build and measurements

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python checks.py
```

The standard-library builder uses the supplied weights, the previous texture checkpoint and earlier scene models. Open `ground_studio.html` in a browser. Use `python build.py --studio-only` to skip the gallery. The complete `ground_study.html` includes the 768 WebP previews at 256 pixels per tile, program traces, detections and ranks.

[Analysis](analyze.py) checks the scene settings and matched texture choices and recomputes the report. [Checks](checks.py) reads the published timing logs and calculates paired validation intervals and label agreement for the random captions. Run checks before replacing timing logs to recover the published figures.

## Run local tests and render

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0
python -m playwright install --with-deps chromium
python smoke.py
python sample.py 'A cat to the left of a dog on a grassy lawn.' --seed 957867265 --out cat.png
python sample.py --replay
python build.py --unpack
python batch.py > final.log
```

The Playwright scripts prefer chromium-headless-shell on PATH. Minimal Debian containers may need libatomic1 for the Playwright driver. The CLI accepts `--mode original`, `words`, `layout`, `combined` or `selective`. It writes a PNG and adjacent JSON record. The batch creates five sets of 128 PNGs and `traces.jsonl`. The benchmark distributes hashes and thumbnails rather than full-size PNGs.

Smoke tests cover 35 exact image hashes, shape and view controls, the bounding box overlay, selective suppression, gallery navigation and phone width. Replay verifies all 128 selective PNGs and records local times in `export_ms.json`.

To rerun the 4,998-caption planner evaluation with the shipped weights and labels, first unpack with the command above, then run

```sh
python -c "import gzip,json; a=json.load(gzip.open('objects.json.gz')); json.dump([{k:r[k] for k in ('id','image','text','labels')} for r in a],open('validation.json','w'))"
node validate.js
gzip -nc objects.json > objects.json.gz
python checks.py
```

## Refit the caption evidence

Only this step needs the COCO training annotations. It uses no image pixels. The first three captions encountered per training image are retained for fitting or calibration. Image IDs divisible by 13 go to calibration. Classifiers use binary unigrams and bigrams seen in at least 25 fitting documents. Each uses ten passes of averaged stochastic gradient descent with log loss and L2 regularization. The quantized coefficients are exported to JSON.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2 ijson==3.6.0
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python fit.py
python prompts.py
echo '2f14ec755dbc359bdc180c78f379a3bd50c9e0978a9f76c9ce6bfe14e885681c  prompts.json' | sha256sum -c -
python build.py --unpack
node validate.js
gzip -nc objects.json > objects.json.gz
python build.py --studio-only
```

The archived [weights](evidence.json) have SHA-256 `adc946f87c5edc58fe095bd1408f7303c2810b9503fc841fdaec0f88c7c6db14`. Different numerical libraries can affect the refit. [Prompt selection](prompts.py) also reads the previous eight studies' prompt files to exclude exact normalized matches.

## Rebuild the full comparison

Use the browser dependencies and a CUDA host with network access and space for external weights. Start with a clean output directory. [The reference installer](../reference.sh) pins SANA-Sprint and creates a separate virtual environment. The judges run on completed PNGs. The inherited scoring script includes auxiliary margin fields for the first 40 prompts. Only the first 32 here are pairs, and the analysis ignores those margin fields.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python build.py --unpack
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py > ref.log 2>&1
OMP_NUM_THREADS=1 python batch.py > final.log
(cd out && sha256sum */*.png) > hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python ../forms/detect.py
python sheets.py
mv previews previews.previous
mv archive archive.previous
mkdir previews archive
gzip -nc strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
tar czf - scores.json reference_run.jsonl ref.log hashes.txt final.log traces.jsonl detections.json | split -b 490000 -d --additional-suffix=.chunk - archive/a
python analyze.py
python build.py
python smoke.py
python sample.py --replay
sprint/bin/python time_reference.py
python checks.py
```

The packaged archive uses GNU split. Concatenate its chunks in lexical order to read the gzip-compressed tar file. The published generation log includes a comparison with an earlier run. Four images changed on prompt 48 when alias handling was narrowed to adjacent terms. We regenerated the heuristic batch and scored the final images. The subsequent studio and reference replays use the final digests and run separately on the same host.
