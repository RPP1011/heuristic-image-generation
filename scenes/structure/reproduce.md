# Reproduction

Use a fresh checkout of `experiment/part-structure` with `scenes/structure` as the current directory. Run fits or scoring in a disposable copy because they replace local results. The recorded host used Python 3.10.22, Debian 12, Chromium headless shell 156.0.8078.159, DejaVu Sans and GNU utilities.

## Offline generator and verification

```sh
python build.py
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python checks.py
python boundaries.py
git diff -- checks.json report.json boundaries.json
```

The Python standard library suffices to build both HTML files. Open **part_studio.html** locally to generate and edit images. **part_study.html** adds the comparison sets. The final PNG sensitivity analysis also requires the regenerated color images. The commands above use the recorded measurements. They do not call the reference or judges. Use `--studio-only` to skip building the comparison viewer.

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m playwright install chromium --only-shell
python sample.py 'A bicycle with red wheels and a blue saddle.' --seed 80650391 --out bike.png
python smoke.py
python reuse.py
python sample.py --replay
```

Use `--mode predicted` (default), `annotated`, `blind`, `whole` or `native`. The script uses a system chromium-headless-shell if available. Browser builds, platforms and fonts can affect hashes. Replay checks all 128 predicted PNGs before replacing export_ms.json.

[Checkpoint](checkpoint), [archive](archive), [scene strips](previews) and [color strips](pairs) are gzip-compressed tar streams split into ordered chunks. Inspect with `cat archive/*.chunk | tar tzf -`. The archive includes validation observations, image hashes, scene programs, reference logs, detector outputs and scores. The checkpoint contains the compiled layouts and part-specific texture fields with source records. No original photographs are needed for inference or evaluation replay.

## Refit

The following uses [PACO-LVIS](https://github.com/facebookresearch/paco) and [COCO](https://cocodataset.org/) annotations. The selection stage downloads individual COCO train images and queries Flickr for credit metadata. It uses only license IDs 4 and 5 as texture sources. The annotation files are pinned by digest. The image services can change or fail. For the exact study use the published checkpoint.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install opencv-python-headless==5.1.0.95 requests==2.34.2 pycocotools==2.0.11
curl -fSL https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip -o paco.zip
echo '02ac4edb22c251e07853e6231d69aec3fad0a180f03de2f8c880650322debc80  paco.zip' | sha256sum -c -
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo '0265087baf4dce1f53fb5c698fb2bb8c13d58d17169db2c7aed8a71878bb8df4  prompts.json' | sha256sum -c -
python colors.py
python build.py --unpack
python select_views.py
python predict.py
python atlas.py
sha256sum selection.json atlas_parts.json validation.json
mv checkpoint checkpoint.previous
mkdir checkpoint
tar czf - atlas_parts.json source_info.json | split -b 490000 -d --additional-suffix=.chunk - checkpoint/t
```

Recorded digests

```text
ce1525d02db9b5fc185b1d7b2aab708bcb42a405ccace182160a878ed38411bc  selection.json
2a73cdeb824b5fb48c8fccda6f7900804a810de8b40914821d0664a0d112d6d5  atlas_parts.json
66e6b369270cf115685ce33330a46b7b5662a8be118f452168d6d08c4361ba2f  validation.json
```

## Regenerate all comparison images

Use a CUDA host with room for reference weights and images. The [installer](../reference.sh) creates an isolated environment for SANA-Sprint and the external judges. The generator runs from the ordinary Python environment. Only use the original 32 paired prompts for the main direction measurement. The scoring script also calculates legacy pair fields for eight unrelated captions. They are ignored. In the color set, every adjacent pair is a genuine reversal.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python build.py --unpack
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py > ref.log 2>&1
(cd colors && ln -s ../sprint-weight sprint-weight && ../sprint/bin/python -u ../../context/reference_run.py)
OMP_NUM_THREADS=1 python -u batch.py > render.log
OMP_NUM_THREADS=1 python paint.py
(cd out && sha256sum */*.png) > hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python ../forms/detect.py
(cd colors && sha256sum out/*/*.png > hashes.txt && ../sprint/bin/python ../../relations/score.py)
python sheets.py
for d in archive previews pairs; do mv "$d" "$d.previous"; mkdir "$d"; done
gzip -nc strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
gzip -nc colors.tar | split -b 490000 -d --additional-suffix=.chunk - pairs/p
# If using the shipped model, recover the unchanged validation observations.
test -s validation.json || cat archive.previous/*.chunk | tar xzf - validation.json
tar czf - scores.json reference_run.jsonl ref.log hashes.txt render.log traces.jsonl detections.json validation.json colors/{hashes.txt,reference_run.jsonl,traces.jsonl,scores.json} | split -b 490000 -d --additional-suffix=.chunk - archive/a
python build.py
python smoke.py
sprint/bin/python time_reference.py
OMP_NUM_THREADS=1 python sample.py --replay
python analyze.py
python checks.py
python boundaries.py
python changes.py
```

Run timing replays sequentially with no competing generation or scoring jobs. Internal batch timings have different boundaries. Use [export_ms.json](export_ms.json) and [reference_ms.json](reference_ms.json) for the comparison through PNG export.

## Optional blinded comparison

After regenerating the matching full-resolution PNGs, make a fresh review folder and keep the adjacent key separate.

```sh
python blind.py review --seed 294731
python blind.py review --score votes.json
```

The first command checks each image digest, shuffles the 128 prompt and seed combinations and randomly assigns predicted parts and the reference to left and right. Open `review/index.html` offline. It records separate choices on visual quality and prompt adherence. Either image can be enlarged. Votes remain in memory until exported. The second command uses the key to score a completed export. A tie counts as half a win. The 95% bootstrap intervals resample noun pairs and natural captions separately. This controls displayed labels, though styles can identify the systems. It is a per-ballot tool and does not estimate inter-rater reliability. No human votes are included.
