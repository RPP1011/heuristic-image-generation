# Reproduce Habitat

Use a fresh checkout of [experiment/habitat](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/habitat) and work in `scenes/habitat`. Keep the sibling folders. The scripts write to the working directory. Re-running benchmarks replaces reports.

## Generate offline

Extract [habitat_studio.zip](habitat_studio.zip) and open the HTML locally in a modern browser. The same editor, an offline benchmark gallery and an expanded view of the patches and the paired test build from the committed files with Python 3.10 and its standard library.

```sh
python build.py
python pack.py
python explore.py
```

For the editor alone use `python build.py --studio-only`. Only the expanded lab and study include the external comparison previews. The gallery stores 256 px previews per method. New drawings are 1024 × 1024.

| File | SHA-256 on the benchmark host |
|---|---|
| habitat_studio.html | `41a7c2f34c8fefb602484ef2f983f3f267465b0458659a60c3ad0e7106fe5bbd` |
| habitat_study.html | `f6aeba5dd3981dca667433e175b7ffc383e51fd15ad9b343f7da6430f6d53a44` |
| habitat_lab.html | `9c01734c3961fcca48b98c75224f9e2cffec47d130c4c96530a54ba6ca281425` |

The Node 18 version uses a different canvas backend, so its PNG encoding and edges may differ from Chromium.

```sh
python emit_node.py
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
node draw.cjs 'A dog with a beach in the background.' node.png 123
```

```js
const {render} = require('./draw.cjs')
const {png, program} = render('A truck with a beach in the background.', 169198545,
  'habitat', {place: 'kitchen', sceneSeed: 7, showGrid: true})
console.log(program.plan.background.sources)
```

Modes are `inlay`, `blind`, `tone`, `patch` and `habitat`. Use `solo: true` for the backdrop alone. Keep exported program credits with shared images.

## Audit the reported measurements on CPU

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python broad.py report
python audit.py report
python cues.py report
python dispatch.py report
python -c "import json; print(len({r['key'] for r in json.load(open('dispatch.json')) if r['method'] in ('habitat','inlay') and r['rank']==1}))"
git diff --exit-code -- report.json
cat archive/*.chunk | tar tzf -
```

Exact floating-point aggregation assumes the tested environment. The archive contains 960 heuristic programs, measurements, reference logs and 1,152 PNG hashes. This step checks stored measurements. To recompute pixels and scores use the procedures below.

## Refit and replay

The benchmark used Python 3.10.22, Debian, DejaVu fonts and Chromium Headless Shell 156.0.8078.159. Install a compatible Chromium shell or use Playwright’s bundled headless Chromium. Other builds may give different PNG hashes.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install requests playwright==1.66.1 psutil==7.2.2 opencv-python-headless==5.1.0.95
# Only needed when chromium-headless-shell is absent
python -m playwright install chromium --only-shell
python sample.py 'A truck with a beach in the background.' --seed 169198545 --out test.png
python dispatch.py sample 'A blue bicycle near a lake' --seed 9471 --out auto.png
python smoke.py
python explore.py --test
python sample.py --replay
```

The optional refit reads COCO train2017 captions and instance annotations. It queries photo credits via Flickr oEmbed and downloads candidate images. Live availability and credits can change the selected photos. Check the diff before replacing the frozen bank. The validation captions in the annotation ZIP are used only in prompt selection.

```sh
python coco.py
python prompts.py
python dispatch.py select
python fit.py
git diff --exit-code -- prompts.json holdout.json sources.json plates/
python build.py
```

## Regenerate the comparisons

The [setup script](../reference.sh) pins SANA-Sprint 1.6B 1024px revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`. The [runner](../context/reference_run.py) uses one BF16 step. OpenCLIP ViT-B/32 with OpenAI weights and a separate LAION aesthetic head are external evaluators. Neither enters the generator. Use a CUDA machine for this section.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py >ref.log 2>&1
for d in archive previews; do mv "$d" "$d.previous"; done
bash run.sh >run.log 2>&1
bash measure.sh >bench.log 2>&1
cat archive.previous/*.chunk | tar xzOf - hashes.txt | cmp - hashes.txt
python audit.py render
sprint/bin/python audit.py score
python explore.py --test
python broad.py select
python broad.py render
sprint/bin/python broad.py reference
sprint/bin/python broad.py score
python extra.py
python cues.py render
sprint/bin/python cues.py score
# Use the frozen holdout without downloading annotations
mkdir -p gate
cp holdout.json gate/prompts.json
python dispatch.py render
sprint/bin/python dispatch.py reference
sprint/bin/python dispatch.py score
python dispatch.py report
```

The primary render uses three heuristic workers. Timings use separate sequential replays after loading. The [PartiPrompts check](broad.py) verifies a pinned TSV checksum and excludes rows used by Ink, Syntax, Fusion and Inlay. The saved IDs are zero-based after the header. The [holdout test](dispatch.py) stores COCO caption IDs in the row field. Its switching policy chooses one of two deterministic renders using only the prompt.

For randomized full-resolution human review, run `python blind.py review` after rendering the main set. Keep the generated key separate. To analyze a ballot run `python blind.py review --score votes.json`. No human votes entered the reported results.
