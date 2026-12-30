# Reproduce the tone study

Use a fresh checkout of `experiment/tone-layers`. Run all commands from `scenes/levels`. The studio build uses only Python's standard library. The browser performs generation offline. The test environment used Linux, Python 3.10.22, Chromium headless shell 156.0.8078.159 and DejaVu Sans.

## Build and inspect

```sh
python build.py
```

Open `tone_studio.html` for generation or `tone_study.html` for the benchmark gallery. Use `python build.py --studio-only` to skip loading the measurements and thumbnails. The studio reads the checkpoint chunks, earlier scene models and JavaScript in this checkout. No network connection or external judge is required.

## Verify the archived scores and render again

```sh
python -m pip install numpy==2.2.6 playwright==1.66.1 psutil==7.2.2 pillow==12.3.0
python -m playwright install chromium
python analyze.py
python smoke.py
python sample.py 'A cat resting on the kitchen floor.' --seed 1102980268 --out cat.png
python sample.py --replay
python build.py --unpack --photo
python audit.py
python batch.py > rerun.log
```

The [study archive](study.tgz) contains the full-resolution image hashes, scene programs, timings, reference log, per-draw scores, detections and source correlation matrices. Preview chunks contain 128 WebP strips at 256 pixels per tile. Full-size PNGs are regenerated on demand. The scripts use chromium-headless-shell on PATH or fall back to Playwright's browser. PNG hashes can change with browser versions, rasterizers and fonts.

- `analyze.py` checks counts and shared object plans, then rebuilds [report.json](report.json).
- `smoke.py` verifies 35 exact hashes across five modes, shape controls, view selection, palette transfer, band count, gallery navigation and narrow-screen layout.
- `sample.py --replay` checks all 128 twelve-color outputs and replaces [export_ms.json](export_ms.json) with local timings after loading the studio. It transfers PNG and program to Python before stopping the clock.
- `--unpack --photo` unpacks the additional RGB bank for the photo control and audit only. The batch generates the five non-photo variants in an offline page without that bank. Only the sixth variant loads it. The six sets of images go under `out/`, with programs in `traces.jsonl`.

## Rebuild foreground paths and class ramps

Use the existing [forms checkpoint](../forms/README.md) and the included per-object quantile summaries. This does not require fetching training photos again.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install requests opencv-python-headless==5.1.0.95
python build.py --unpack --photo
gzip -dc donors.json.gz > donors.json
python trace_levels.py
python compile_colors.py
```

To regenerate the frozen prompt selection and palette summaries from the original data, run the following additional commands. The download step needs access to COCO training photos. Missing images or changes in libraries can change the results. The archived donor IDs, SHA-256 digests and summaries document the measured sample.

```sh
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo 'b3a494653b761c5b4a084b9b9dc131ffa6317e1ae421ea84757e63c314f1e2e1  prompts.json' | sha256sum -c -
python palettes.py
python compile_colors.py
gzip -nc donors.json > donors.json.gz
```

To build a studio from the regenerated parameters, use GNU tar and split.

```sh
mv checkpoint checkpoint.previous
mkdir checkpoint
tar czf - contours.json colors.json sources.json | split -b 490000 -d --additional-suffix=.chunk - checkpoint/c
python build.py --studio-only
```

## Reproduce the full comparison

The pinned [SANA-Sprint setup](../reference.sh) and external judges need CUDA, internet access and disk for weights. The measured pod used a 16 GB RTX 2000 Ada. [The reference](../context/reference_run.py) runs one bfloat16 step at 1024 × 1024. Neither its weights nor the judging models are loaded by the generator. Run the following after installing the browser dependencies above.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python build.py --unpack --photo
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py > ref.log 2>&1
python batch.py > rerun.log
(cd out && sha256sum */*.png) > hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python ../forms/detect.py
python audit.py
python sheets.py
```

Keep `out/` limited to the seven method subdirectories for hashing. Rebuild the archive and gallery after scoring.

```sh
mv previews previews.previous
mkdir previews
gzip -n -c strips.tar | split -b 490000 -d --additional-suffix=.chunk - previews/p
tar czf study.tgz scores.json reference_run.jsonl ref.log hashes.txt rerun.log traces.jsonl detections.json audit.json
python analyze.py
python build.py
python smoke.py
python sample.py --replay
```

The measured run repeated the heuristic batch and scoring after a fix to the shuffle control. The final check preserves all opaque RGB counts before warping. The frozen one-step reference images were reused. See [the results and limitations](README.md) for the evaluation protocol.
