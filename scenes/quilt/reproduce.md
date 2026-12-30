# Reproduction guide

Use a fresh checkout of `experiment/texture-assembly`. Work in `scenes/quilt` for every command below. The measured environment ran Python 3.10 on Debian 12, Chromium headless shell 156.0.8078.159 and DejaVu Sans. A browser or font change can alter PNG hashes.

## Build offline

```sh
python build.py
```

Python's standard library builds `quilt_studio.html` and `quilt_study.html`. Use `--studio-only` to skip the gallery. The builder reads the prior vector, relation, articulation, setting and form models in the same checkout. Checkpoint chunks store stripped outlines, masked and aligned donor textures, registration scores and credits.

## Inspect measurements and regenerate

```sh
python -m pip install numpy==2.2.6 playwright==1.66.1 psutil==7.2.2 pillow==12.3.0
python -m playwright install --with-deps chromium
python analyze.py
python diagnose.py
python smoke.py
python sample.py 'A cat napping on a rug near the sofa.' --seed 764945484 --out cat.png
python sample.py --replay
```

Scripts prefer an installed `chromium-headless-shell` on PATH. A minimal Debian container also needs libatomic1 for the Playwright driver. The CLI accepts `--mode scale`, `foreign`, `average` or `nearest`. Each writes a PNG and adjacent JSON program. An unrecognized subject can leave only the setting.

- [Analysis](analyze.py) checks the 1,152 entries and verifies settings, keys, poses, boxes and deformation parameters agree across the eight heuristic variants. It recomputes [report.json](report.json) from the [measurement archive](archive).
- [Diagnostics](diagnose.py) reads archived detections and timing logs. It compares planned and detected left/right relations and reports latency percentiles. Run it before replacing either set of timing measurements to recover the published numbers.
- [Smoke tests](smoke.py) check 28 byte-exact images across four methods, source separation, controls, gallery and phone width. The separate CLI replay verifies all 128 scale images and writes local times to `export_ms.json`.
- [Preview chunks](previews) contain 128 strips of nine 256 px WebP thumbnails. For raw records, concatenate `archive/*.chunk` in lexical order and open the result as a gzip-compressed tar file. It contains hashes, per-image programs, scores, detected boxes, timing and source audit data. Full-size benchmark PNGs are generated locally.

To regenerate all eight heuristic methods and the source audit from the checkpoint, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python build.py --unpack --photo
python batch.py > render.log
python audit.py
```

The first four variants run on a page without the original RGB bank. A new page receives those photos for the remaining four controls. The separate source audit needs both sets of images. The studio never receives the original texture bank.

## Refit the registration model

This optional step needs public training photos and the COCO annotation archive. The previous [form checkpoint](../forms) supplies the anchor views.

```sh
python -m pip install requests opencv-python-headless==5.1.0.95
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python build.py --unpack --photo
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '0e2844f2a23e5b0812758198de65000ca518f1140fa4fd065e6cab7f6859f34c  prompts.json' | sha256sum -c -
python separate.py
python register.py
mv checkpoint checkpoint.previous
mkdir checkpoint
tar czf - outlines.json registered.json foreign.json | split -b 490000 -d --additional-suffix=.chunk - checkpoint/c
python build.py --studio-only
```

Changes in image availability, attribution services and OpenCV builds may affect the refit. The supplied checkpoint preserves donor hashes, annotation IDs, flips and alignment measurements. The packaging commands use GNU split.

## Full head-to-head run

Use the browser dependencies above plus a CUDA machine and space for the external weights. The [pinned reference setup](../reference.sh) downloads SANA-Sprint into an isolated virtual environment. Only the reference and external judges require neural models. The commands assume a clean `out/` directory.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python build.py --unpack --photo
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py > ref.log 2>&1
OMP_NUM_THREADS=1 python batch.py > render.log
(cd out && sha256sum */*.png) > hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python ../forms/detect.py
python audit.py
python sheets.py
mv previews previews.previous
mv archive archive.previous
mkdir previews archive
gzip -nc strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
tar czf - scores.json reference_run.jsonl ref.log hashes.txt render.log traces.jsonl detections.json audit.json | split -b 490000 -d --additional-suffix=.chunk - archive/a
python analyze.py
python build.py
python smoke.py
python sample.py --replay
sprint/bin/python time_reference.py
python diagnose.py
```

Keep both timing replays sequential on the same host. The reference synchronizes CUDA before timing and before PNG encoding. Both replays reject any mismatch with the image digests from the current local archive. The published run reused the frozen reference images while adding two variants. It checked that every earlier PNG was unchanged.
