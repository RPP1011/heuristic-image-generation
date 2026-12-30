# Reproducing support and table experiments

Work from `scenes/support` in a fresh checkout of `experiment/support`. Regeneration replaces measurements, so run those commands in a disposable checkout. The study used Debian 12, Python 3.10.22 and chromium-headless-shell 156.0.8078.159 with DejaVu Sans.

## Offline use

```sh
python build.py
python -m pip install numpy==2.2.6
python analyze.py
python coverage.py > coverage.json
python table_report.py > tables.json
python confirm_report.py > confirm.json
git diff -- report.json coverage.json tables.json confirm.json
```

Python 3.10 or later with the standard library is sufficient to build both HTML pages. Open **support_studio.html** to run locally, or **support_study.html** to add the comparison browser. Pass `--studio-only` for just the generator. Run the following for CLI access and browser checks.

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m playwright install chromium --only-shell
python sample.py 'A laptop on a dining table in soft afternoon light.' --seed 2127238798 --out laptop.png --mode seat
python smoke.py
python sample.py --replay
```

Modes are `contact` (default), `snap`, `boxes`, `camera`, `solid` and `seat`. The CLI uses a system chromium-headless-shell when available. Replay verifies the 192 contact PNG digests before replacing export_ms.json. Other browsers, fonts or platforms may produce different bytes. The [archive](archive) and [previews](previews) are gzip-compressed tar files split into ordered chunks. Inspect with `cat archive/*.chunk | tar tzf -`. [supports.json](supports.json) contains placement statistics, fabric textures and credits. Inherited dependencies are read from their own experiment directories.

## Refit the model

The caption and panoptic annotations come from [COCO](https://cocodataset.org/). The fit uses train2017. Rebuilding the fabric library downloads selected training photographs and attempts to retrieve attribution metadata. Source availability may change the selected photographs or author records. The archived checkpoint avoids those dependencies.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip -o masks.zip
echo 'c05f76d2129b6b561eb70efe16e7006df62f73fb92889132d373b9d90e31a370  masks.zip' | sha256sum -c -
python prompts.py
echo 'd23a784817fbd15e3f9c43b537f902ed050cc8a7cff3cb14a6ee8d0545e8328b  prompts.json' | sha256sum -c -
python learn.py
python extra.py
echo 'bd24873937ea6bdd7b30929b59759b8a3ce7ab73d7f6ce3a60448aceef4773a6  observed/prompts.json' | sha256sum -c -
sha256sum supports.json
```

The fitted checkpoint digest is `6323238642712841c3806e40a7f03305cf3aa1cc49dd748845ba1858426a5c7c`. Floating-point libraries can affect the final rounded digits. The NumPy version is pinned above.

## Full comparison

Use a CUDA host with room for the external reference model. The [installer](../reference.sh) creates an isolated environment. Only the reference and scoring stages require neural models. The photo gallery fetches train2017 files and retains only originals matching the source hashes. For an exact offline analysis use the recorded similarity results. The legacy scoring script computes pair fields for the first 40 prompts. Analysis ignores the eight unrelated entries. Only the first 32 prompts are relation pairs. Ignore pair fields in the remaining studies. The confirmation run needs anno.zip above even if you skip fitting.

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
python layers.py
OMP_NUM_THREADS=1 python batch.py --observed
(
 cd observed
 ln -s ../sprint-weight sprint-weight
 ln -s ../aesthetic.pth aesthetic.pth
 ../sprint/bin/python -u ../../context/reference_run.py >ref.log 2>&1
 (cd out && sha256sum */*.png) >hashes.txt
 ../sprint/bin/python ../../relations/score.py
 ../sprint/bin/python ../detect.py
)
python sheets.py
for d in archive previews observed/archive tables/archive tables/observed/archive confirm/archive; do mv "$d" "$d.previous"; mkdir "$d"; done
gzip -nc strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
tar czf - scores.json reference_run.jsonl ref.log hashes.txt render.log traces.jsonl detections.json contacts.json | split -b 490000 -d --additional-suffix=.chunk - archive/a
mkdir -p observed/archive; tar czf - -C observed scores.json reference_run.jsonl ref.log hashes.txt traces.jsonl detections.json contacts.json |split -b490000 -d --additional-suffix=.chunk - observed/archive/r
python build.py
python smoke.py
export OMP_NUM_THREADS=1
sprint/bin/python time_reference.py
python sample.py --replay
python analyze.py
python coverage.py > coverage.json
bash tables.sh
python table_sheet.py
python table_report.py > tables.json
bash confirm.sh
python confirm_sheet.py
python confirm_report.py > confirm.json
```

Run the two timed replays sequentially on an otherwise idle host. The study compares warmed prompt-to-PNG latency, including transfer to Python, excluding disk writes and loading. Different PNG encoders and devices affect the result. The main render logs have different timing boundaries.

The two table checks rerender from the standalone HTML. The exploratory run links the previously generated SANA-Sprint images for evaluation. Confirmation regenerates the fresh prompts and verifies them against the committed list before running all four methods. Its prompt file SHA-256 is `92e6a34dda1e535ea7a47ba44b8e4c33c9f9940cd752fbc2d7fcca1f769b89f5`. The main, supplemental and confirmation sets each have their own candidate caption pool.

## Optional independent review

After regenerating matching PNGs, run `python blind.py review --seed 294731`. This creates a randomized 192-pair review at full resolution. Keep the adjacent key separate. Open review/index.html and export the votes when complete. Score with `python blind.py review --score votes.json`. Visual quality and adherence are separate votes, with ties worth half. The tool hides method names, though styles may reveal the systems. No human ratings are reported.
