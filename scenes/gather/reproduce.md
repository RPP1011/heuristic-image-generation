# Reproduce Gather

Start in `scenes/gather` on [experiment/gather](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/gather). Keep sibling experiment folders. The scripts write locally, so use a fresh checkout for regeneration.

## Generate without downloading weights or images

Extract [gather_studio.zip](gather_studio.zip) and open the HTML. The complete editable lab, including the benchmark gallery, builds from committed files with Python 3.10 and the standard library.

```sh
python build.py
python pack.py
python explore.py
```

Use `python build.py --studio-only` for the generator alone. The study and lab additionally contain the benchmark scores and 256 px previews of the original 1024 px renders. The lab includes the interactive member editor, the repair and close framing options and visibility measurements. It starts in Gather mode. The white-edged dot indicates the selected member and does not appear in PNG exports.

| File | SHA-256 on the benchmark host |
|---|---|
| gather_studio.html | `6e7071c36e5257addcb38d3491b34397c06bea351753470651118e8f74d5e959` |
| gather_study.html | `efc2ba464f04dfeb2af85181882d0f33563133f93bf0512f6989732ab56761db` |
| gather_lab.html | `4c6167e5c3093ee3f51cb6ed6c8f4918a56cd01fc48ba73d000820259d610d2e` |

The Node 18 interface uses a different canvas backend. PNG output can differ from Chromium.

```sh
python emit_node.py
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
node draw.cjs 'Four zebras with a field in the background.' node.png 9471
```

```js
const {render} = require('./draw.cjs')
const {png, program} = render('Four zebras with a field in the background.', 9471,
  'gather', {groupSeed: 9, separation: 0.8, count: 5})
console.log(program.plan.cluster)
```

Node and the regular studio support `habitat`, `grid`, `pooled`, `raw` and `gather`. Keep exported credits with shared images.

## Audit saved results on CPU

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python geometry.py report
python visible.py report
python positions.py report
python focus.py report
python broad.py report
python unseen.py report
python repair.py report
git diff --exit-code -- report.json
cat archive/*.chunk | tar tzf -
```

The archive includes 960 heuristic programs, reference logs, 1,152 full-resolution PNG hashes and individual machine scores. Exact floating-point aggregation assumes the tested environment. The CPU reports reconstruct published statistics from the archived measurements.

## Refit and replay

The test used Python 3.10.22, Debian, DejaVu fonts, Node and Chromium Headless Shell 156.0.8078.159. Other browser builds may give different PNG hashes. The renderer loads the frozen checkpoint, so the annotation download and refit are optional.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install requests playwright==1.66.1 psutil==7.2.2 opencv-python-headless==5.1.0.95
# Only needed when chromium-headless-shell is absent
python -m playwright install chromium --only-shell
python sample.py 'Two backpacks.' --seed 945750539 --out test.png
python smoke.py
python explore.py --test
python sample.py --replay
python coco.py
python fit.py
python prompts.py
python unseen.py select
python geometry.py measure
git diff --exit-code -- groups.json geometry.json prompts.json holdout.json
```

The [fit](fit.py) reads train2017 instances. The geometry audit alone reads validation boxes. The other selection scripts use captions and exclude previous evaluation image IDs as listed in the scripts.

## Regenerate the comparisons

The [setup script](../reference.sh) pins SANA-Sprint 1.6B 1024px revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`. The [reference runner](../context/reference_run.py) uses one BF16 step. OpenCLIP ViT-B/32 with OpenAI weights and a separate LAION aesthetic head score images offline after generation. These separate processes require CUDA. No scores or neural features enter the generator.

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
python visible.py measure
python positions.py render
sprint/bin/python positions.py score
python focus.py render
sprint/bin/python focus.py score
python explore.py --test
python broad.py select
python broad.py render
sprint/bin/python broad.py reference
sprint/bin/python broad.py score
python extra.py
python example.py
mkdir -p gate
cp holdout.json gate/prompts.json
python repair.py decide
python unseen.py render
sprint/bin/python unseen.py reference
sprint/bin/python unseen.py score
python unseen.py report
python repair.py report
```

The primary batch uses three CPU workers. Throughput timings come from separate sequential batch-one replays. The [PartiPrompts test](broad.py) verifies a pinned TSV digest and excludes rows used in Ink, Syntax, Fusion, Inlay and Habitat. Its stored IDs are zero-based after the header. The [natural replication](unseen.py) stores COCO caption IDs in the row field.

For randomized full-resolution human review, run `python blind.py review` after regenerating the main images. Keep the generated key separate. Score an exported ballot with `python blind.py review --score votes.json`. No human preference votes entered these measurements.
