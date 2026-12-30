# Reproduce the shared lighting and ground study

Use a fresh checkout of branch `experiment/world` and work from `scenes/world`. The full comparison, CLI replays and model refit overwrite measurements, so run them in a disposable checkout. The recorded run used Debian 12, Python 3.10.22, Chromium headless shell 156.0.8078.159 and DejaVu Sans.

## Build and audit without a GPU

```sh
python build.py
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python subjects.py
python review.py
python counter.py
python ablate.py
python factor.py
git diff -- report.json subjects.json intervention_report.json profile_report.json factored_report.json
```

Only the standard library is needed to build the HTML. Open **world_study.html** to browse all six methods or **world_studio.html** for generation only. Pass `--studio-only` to skip the gallery. Open **subjects.html** alongside the study to filter detector misses by class and planned size. The Python report reads saved scores, detections, image hashes, object programs, source credits and timings. Inspect the raw tables with `cat archive/*.chunk | tar tzf -`.

## CLI and browser checks

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0 opencv-python-headless==5.1.0.95 requests==2.34.2
python -m playwright install chromium --only-shell
python sample.py 'A bicycle leaning against a brick wall on a quiet street in bright daylight.' --seed 1547755993 --mode world --out first.png
python check.py
python smoke.py
(cd ../frames && python build.py --studio-only)
python baseline.py
python sample.py --replay
```

Each draw also exports a JSON program. The CLI defaults to `world`. Other modes are `frames`, `light`, `stage`, `plane` and the exploratory `factored` policy. For the latter, pass `--mode factored` in Python or `factored` as the final Node argument. Playwright prefers an installed chromium-headless-shell. The replay checks all 192 combined PNGs before writing export_ms.json. Fonts, platform or browser version can change PNG bytes.

## Node without a browser

The optional Node bundle uses the same JavaScript and model as the studio with a different canvas implementation. It produces a PNG and JSON record. Install the pinned canvas package in the checkout before going offline. We used Node 24.24.0.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs 'A man sitting on a wooden chair.' sample.png 23453 world
```

Use `const {render}=require('./draw.cjs')` and `await render(text, seed, mode)` in a long-lived Node process to get `{png,program}`. The browser and Node outputs can differ in fonts and rasterization. The benchmark uses Chromium throughout.

## Recreate the prompt manifest

The supplied prompts.json is sufficient to render. To verify how we sampled it from [COCO](https://cocodataset.org/) and earlier manifests, run these commands from the same directory.

```sh
set -e
curl -fSL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python prompts.py
echo 'ff17c7c9bf1486be250d2607346d549d640b8686d8706d7c07d110165739b590  prompts.json' | sha256sum -c -
```

## Refit the lighting and geometry

This step requires annotation data from the previous section and network access for COCO train2017 photos. The generator itself uses the checked-in parameters.

```sh
python learn.py
git diff --exit-code -- world_model.json statistics.json
```

[learn.py](learn.py) constructs class-level support priors from same-category boxes. The lighting fit groups captions using time and weather words. It restricts training images to COCO license codes 4 and 5 and samples up to 128 per condition by caption agreement and seeded tie-breaking. All 512 were available for this run. The saved statistics hold IDs, file checksums and numeric summaries. Keep this file for a checked refit. Different Pillow builds may produce slight differences. [analyze.py](analyze.py) verifies all four lighting profiles from those summaries offline.

We used the inherited [scene planner](../frames) without refitting its parameters. The benchmark machine regenerated its checkpoint using `../frames/fit.py` and the same anno.zip. The compressed fingerprint was `f575b2182ff8035ddbe30db59f0e0cf6d36459be421514b9c4e8348ee789f973`. A fresh checkout already has this index.

## Full comparison

Use a CUDA machine for the independent reference and scoring scripts. The [installer](../reference.sh) pins the reference revision and dependencies. Downloading the source gallery for the similarity check is separate from running the generator. Check that gallery.json has the same source IDs as the published run, since images may become unavailable.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build.py --studio-only
python build.py --unpack
python gallery.py
git diff --exit-code -- gallery.json
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py >ref.log 2>&1
bash run.sh >run.log 2>&1
for d in archive previews; do mv "$d" "$d.previous"; done
bash measure.sh
python subjects.py
python counter.py --render
python counter.py --score
python counter.py
python ablate.py --render
python ablate.py --score
python ablate.py
python factor.py --render
python factor.py --score
python factor.py
(cd ../frames && python build.py --studio-only)
python baseline.py
```

All systems receive the same text, dimensions and integer seed in the primary study. The external scorer writes a two-caption margin for the first 40 prompts. Only indices 0 through 31 are matched pairs. Other margins are ignored. The counterfactual script separately removes time phrases and sets the browser's lighting control. Its scorer reads the original 96 prompts. The auxiliary reference records in that script do not enter its report. Run the ablation only after counter.py has created interventions.json. It compares normal profiles with pooled or paired-opposite profiles. Two more conditions fix the rule branch at day while retaining either the selected or pooled profile. Its constant condition requires identical PNG hashes across each pair. These exploratory runs share the same 16 subjects.

The additional policy in [factor.py](factor.py) runs on the original 96 texts. A heuristic separates lighting words before the existing planner sees them. We added this option after seeing layout drift in the main study and before running the timed replays. Keep this exploratory result separate from the five primary generation policies.

The timed replays run sequentially and verify hashes before writing their results. To check byte identity against the published set, keep the original checkout and compare its archived hashes.txt against the new one.

## Optional blind review

After regenerating matching files, run `python blind.py review --seed 294731`. Open **review/index.html** and export the votes. Keep the adjacent key separate. Use `python blind.py review --score votes.json` to summarize visual quality and prompt adherence for the combined renderer versus the reference. The ballot hides system names and randomizes sides. Styles may identify the systems. Ties count as half. No human votes were used in these results.
