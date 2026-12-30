# Reproducing the scenery comparison

Work from `scenes/scenery` in a fresh checkout of `experiment/scenery`. Regeneration replaces measurements, so run those commands in a disposable checkout. The study used Debian 12, Python 3.10.22 and chromium-headless-shell 156.0.8078.159 with DejaVu Sans.

## Offline use

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python control.py
python framing.py
git diff -- report.json control.json framing.json
```

The standard library is sufficient to build both HTML pages. Open **scenery_studio.html** to run locally, or **scenery_study.html** to add the comparison browser. Pass `--studio-only` for just the generator. Run the following for CLI access and browser checks.

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m playwright install chromium --only-shell
python sample.py 'A red bicycle beside a sandy beach.' --seed 1564462719 --out bike.png
python smoke.py
python sample.py --replay
```

Modes are `seam` (default), `hard`, `unconditioned` and `vector`. The CLI uses a system chromium-headless-shell when available. Replay verifies the 192 stitched PNG digests before replacing export_ms.json. Other browsers, fonts or platforms may produce different bytes. The [checkpoint](checkpoint), [archive](archive) and [previews](previews) are gzip-compressed tar files split into ordered chunks. Inspect with `cat archive/*.chunk | tar tzf -`. The checkpoint contains the WebP regions, descriptors and source information. Inherited dependencies are read from their own experiment directories.

## Refit the scenery bank

The selection stage uses [COCO train2017](https://cocodataset.org/) and Flickr metadata. It excludes the previous foreground texture sources. Image availability and attribution responses can change. For an exact replay use the checked-in checkpoint. The inherited [caption model](../settings) and [part atlas](../structure) are held fixed.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install opencv-python-headless==5.1.0.95 requests==2.34.2 pillow==12.3.0 scikit-learn==1.7.2
base=https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations
curl -fSL "$base/annotations_trainval2017.zip" -o anno.zip
curl -fSL "$base/panoptic_annotations_trainval2017.zip" -o masks.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
echo 'c05f76d2129b6b561eb70efe16e7006df62f73fb92889132d373b9d90e31a370  masks.zip' | sha256sum -c -
python prompts.py
echo 'f5689017549c3f30ce08b954aad6f99011766b9c72058d477b5d8b1d00b7bc07  prompts.json' | sha256sum -c -
python build.py --unpack
python harvest.py
mv checkpoint checkpoint.previous
mkdir checkpoint
tar czf - bands.json | split -b 490000 -d --additional-suffix=.chunk - checkpoint/s
```

## Full comparison

Use a CUDA host with room for the external reference model. The [installer](../reference.sh) creates an isolated environment. Only the reference and scoring stages require neural models. The legacy scoring script computes pair fields for the first 40 prompts. Analysis ignores the eight unrelated entries. Only the first 32 prompts are setting pairs.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m pip install pillow==12.3.0
python build.py --unpack
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py > ref.log 2>&1
OMP_NUM_THREADS=1 python -u batch.py > render.log
(cd out && sha256sum */*.png) > hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python detect.py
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
python framing.py
```

Run the two timed replays sequentially on an otherwise idle host. The study compares warmed prompt-to-PNG latency, including transfer to Python, excluding disk writes and loading. Different PNG encoders and devices affect the result. The main render logs have different timing boundaries.

## Foreground removal control

Run this after building the archive, with the same models and dependencies. It disables objects, occlusion links and human contact handling after planning. No foreground pixels are painted. The independent score script uses the same text, preprocessing and embedding model as the main evaluation. The aggregate check confirms the exact triple of background sources for every image.

```sh
python empty.py
OMP_NUM_THREADS=2 sprint/bin/python empty_score.py
python control.py
```

## Optional independent review

After regenerating matching PNGs, run `python blind.py review --seed 294731`. This creates a randomized 192-pair review at full resolution. Keep the adjacent key separate. Open review/index.html and export the votes when complete. Score with `python blind.py review --score votes.json`. Visual quality and adherence are separate votes, with ties worth half. The tool hides method names, though styles may reveal the systems. No human ratings are reported.
