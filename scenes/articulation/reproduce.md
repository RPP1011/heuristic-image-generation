# Reproduce the pose experiment

Run commands from this directory. A fresh checkout contains the fitted data, all preview strips, hashes for the 672 PNGs, scores, detector measurements and 560 programs. To build the studio, only Python 3.10+ and its standard library are required.

```sh
python build.py
```

For numerical analysis and deterministic replay, use Python with NumPy and Node 20 or later. The checker compares each program with the archived version including its pose, layout, appearance and object contacts. It also exercises all 13 overrides.

```sh
pip install numpy==2.2.6
python analyze.py
python ../relations/unpack.py
tar xOf results.tgz traces.jsonl | node check.cjs
```

For command-line PNG and JSON export and offline UI testing, install Chromium. The recorded run used Linux, Python 3.10.22, Chromium headless shell 156.0.8078.159 and DejaVu Sans. The scripts use the system chromium-headless-shell if installed, falling back to Playwright's browser.

```sh
pip install playwright==1.66.1 pillow==12.3.0 psutil==7.2.2
python -m playwright install chromium
python smoke.py
python sample.py "A person riding a bicycle" --seed 790 --out scene.png
```

The available modes are plan, blind, action, distinct and contact. Keep the JSON alongside the image to preserve attribution for any adapted photo fragments.

## Fit and evaluate again

Use a fresh working copy. These steps require network access, storage for the external models and a CUDA GPU for the reference and scoring processes. First fit the pose atlas from [COCO annotations](https://cocodataset.org/#download). Only annotations enter this fit. The frozen [surface model](../surface_parts) and [layout model](../relations) have their own training procedures. The scripts below expect the unpacked files from the replay step.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pip install scikit-learn==1.7.2
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip" | sha256sum -c -
python fit.py
python contrast.py
python prompts.py
echo "8690e37b71287fba693e0692c75e89c5a484b32dcab719bfc269f3622001f36a  prompts.json" | sha256sum -c -
```

The generator alone needs only the unpacked renderer, atlas, geometry, Playwright and psutil. Run the following steps sequentially to keep reference rendering and external image evaluation isolated. The shell script pins the reference model revision. For the measured run, the reference and scoring processes used two OpenMP threads.

```sh
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
OMP_NUM_THREADS=2 sprint/bin/python -u ../context/reference_run.py > run.log 2>&1
python batch.py > batch.log
OMP_NUM_THREADS=2 sprint/bin/python contact_test.py
OMP_NUM_THREADS=2 sprint/bin/python ../relations/score.py
python sheets.py
(cd out && sha256sum */*.png) > hashes.txt
sha256sum ~/.cache/torch/hub/checkpoints/*.pth > weights.txt
```

To analyze this new run, replace the recorded results and strips in the working copy. Timing, rasterization, KMeans implementation details and GPU kernels can change across systems. The archived scores remain usable without reproducing individual pixels.

```sh
tar czf results.tgz traces.jsonl scores.json contacts.json reference_run.jsonl hashes.txt weights.txt batch.log run.log validation.json
mv previews previews.previous
mkdir previews
tar czf - sheets | split -b 580000 -d --additional-suffix=.chunk - previews/p
python analyze.py
tar xOf results.tgz traces.jsonl | node check.cjs
python build.py
python smoke.py
```
