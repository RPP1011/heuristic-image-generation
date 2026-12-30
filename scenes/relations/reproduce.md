# Reproduction

Run all commands in this directory. Use a fresh checkout so that new experiments do not overwrite previous results. The offline HTML can be built with Python 3.10+ using only its standard library.

```sh
python build.py
```

Open `relation_studio.html`. Precomputed assets include the geometry model, renderer checkpoints in the adjacent directories, WebP strips packed under previews, and results.tgz with original scores and traces. To rerun the analysis and replay the decisions using Node 20+ without any browser, GPU or training set:

```sh
python -m pip install numpy==2.2.6
python analyze.py
python sensitivity.py
python extra.py
python unpack.py
tar xOf results.tgz traces.jsonl | node check.cjs
```

For the CLI install the image and browser dependencies. The measured run used a system Chromium headless shell build 156.0.8078.159, DejaVu Sans, Python 3.10.22 and Linux. A Playwright-managed Chromium also works, with possible rasterization differences.

```sh
python -m pip install playwright==1.66.1 pillow==12.3.0 psutil==7.2.2 ijson==3.6.0
python -m playwright install chromium
python sample.py "A cat sleeping inside a suitcase" --seed 618243 --out scene.png
```

Use --mode flat, learned, rules, plan or legacy. The default is plan. A JSON program with source credits accompanies the image.

## New fit and comparison

The trainer verifies the downloaded annotation hash and caches the extracted records as relations.jsonl. Remove that cache to change the vocabulary. The prompt builder uses the COCO captions archive to filter exact duplicates. Its controlled labels are only consumed during analysis. The study used a separate GPU environment for each external model family. In the following commands, the large reference and detector downloads require internet access.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python learn.py
curl -fsSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
python prompts.py
sha256sum prompts.json
python batch.py
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python ../context/reference_run.py
bash ../evaluator.sh
bash ../prepare_judge.sh
judge/bin/python detect.py
sprint/bin/python score.py
python analyze.py --local
python sheets.py
```

Expected prompt checksum: `e5942bdfd99b08924645f9e204ce3fd257fe2d49a7bb1009ff3756a93a09510f`. The recorded run finished reference generation before CPU rendering. External judges ran afterward. The reference script pins the checkpoint revision. Detector hashes, software versions and GPU runtime logs are in results.tgz.

To replace the recorded comparison with a fresh one in that checkout, rebuild the archive and previews first. The diagnostic script and viewer read the archive. The UI test also needs the fresh full-resolution PNGs.

```sh
tar czf results.tgz reference_run.jsonl scores.json detections.json traces.jsonl
mv previews previews.previous
mkdir previews
tar czf - sheets | split -b 590000 -d --additional-suffix=.chunk - previews/p
python sensitivity.py
python extra.py
python build.py
python check.py
```
