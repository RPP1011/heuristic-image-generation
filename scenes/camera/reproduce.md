# Reproducing the camera comparison

Work from `scenes/camera` in a fresh checkout of `experiment/camera`. Regeneration replaces measurements, so run those commands in a disposable checkout. The study used Debian 12, Python 3.10.22 and chromium-headless-shell 156.0.8078.159 with DejaVu Sans.

## Offline use

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python natural.py
git diff -- report.json natural.json
```

The standard library is sufficient to build both HTML pages. Open **camera_studio.html** to run locally, or **camera_study.html** to add the comparison browser. Pass `--studio-only` for just the generator. Run the following for CLI access and browser checks.

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m playwright install chromium --only-shell
python sample.py 'A close up of a blue bicycle on a quiet road, filling the frame.' --seed 1610418123 --out bike.png
python smoke.py
python sample.py --replay
```

Modes are `camera` (default), `scale`, `category` and `fixed`. The CLI uses a system chromium-headless-shell when available. Replay verifies the 192 caption-framed PNG digests before replacing export_ms.json. Other browsers, fonts or platforms may produce different bytes. The [archive](archive) and [previews](previews) are gzip-compressed tar files split into ordered chunks. Inspect with `cat archive/*.chunk | tar tzf -`. [framing.json](framing.json) is the regression checkpoint. Inherited dependencies are read from their own experiment directories.

## Refit the model

Use the [COCO](https://cocodataset.org/) train and validation images' caption and instance annotations. The renderer has no access to the validation boxes. The analysis of class-conditioned error omits all 32 natural test image IDs before measuring error on the remaining validation examples. Every source photo for the novelty audit comes from train2017.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install ijson==3.6.0 scikit-learn==1.7.2
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo 'ebb4b324256193bcd56cf7ac1e00e7a5c628178270157e32ed19ce58ef0f8157  prompts.json' | sha256sum -c -
python learn.py
python natural.py --extract
sha256sum framing.json
```

The fitted checkpoint digest is `565b76f4c08d8c8bd22a24df6b41b77889915c3c32b52dbc6463e7e7c0cb62f5`. Floating-point libraries can affect the final rounded digits. The NumPy version is pinned above.

## Full comparison

Use a CUDA host with room for the external reference model. The [installer](../reference.sh) creates an isolated environment. Only the reference and scoring stages require neural models. The photo gallery fetches train2017 files and retains only originals matching the source hashes. For an exact offline analysis use the recorded similarity results. The legacy scoring script computes pair fields for the first 40 prompts. Analysis ignores the eight unrelated entries. Only the first 32 prompts are framing pairs.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m pip install pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python build.py --unpack
python gallery.py
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py > ref.log 2>&1
OMP_NUM_THREADS=1 python -u batch.py > render.log
(cd out && sha256sum */*.png) > hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python detect.py
sprint/bin/python similarity.py
OMP_NUM_THREADS=1 python probe.py
sprint/bin/python -c "from detect import main; main('probe','directed.json',64)"
python sheets.py
for d in archive previews; do mv "$d" "$d.previous"; mkdir "$d"; done
gzip -nc strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
tar czf - scores.json reference_run.jsonl ref.log hashes.txt render.log traces.jsonl detections.json | split -b 490000 -d --additional-suffix=.chunk - archive/a
python build.py
python smoke.py
export OMP_NUM_THREADS=1
sprint/bin/python time_reference.py
python sample.py --replay
python analyze.py
python natural.py
```

Run the two timed replays sequentially on an otherwise idle host. The study compares warmed prompt-to-PNG latency, including transfer to Python, excluding disk writes and loading. Different PNG encoders and devices affect the result. The main render logs have different timing boundaries.

## Explicit command probe

The [probe script](probe.py) reruns the 32 controlled captions at their two original seeds with the optional [command interpreter](direct.js). It saves the edited boxes and hashes separately. The 64 additional draws only enter the geometry tables. They do not enter caption retrieval, diversity, aesthetics, novelty or timed comparisons. Use the framing dropdown in the viewer to try this mode.

## Optional independent review

After regenerating matching PNGs, run `python blind.py review --seed 294731`. This creates a randomized 192-pair review at full resolution. Keep the adjacent key separate. Open review/index.html and export the votes when complete. Score with `python blind.py review --score votes.json`. Visual quality and adherence are separate votes, with ties worth half. The tool hides method names, though styles may reveal the systems. No human ratings are reported.
