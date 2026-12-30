# Reproduce Anchor

Start in `scenes/anchor` on [experiment/anchor](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/anchor). Keep the sibling folders. Use a fresh checkout for regeneration because the scripts write locally.

## Offline generator

Extract [anchor_studio.zip](anchor_studio.zip) and open the HTML, or build it from committed files. Building the interactive browser interfaces takes only Python 3.10 and the standard library.

```sh
python build.py
python pack.py
python lab.py
```

Use `python build.py --studio-only` to skip the comparison archive. The study includes all 1,152 scores and previews at 256 px. The lab extends the study with a 480 px texture band and a switch to prefer explicit names. The lab starts with aligned detail. The primary evaluation uses the studio, which contains no prompts or previews from the test manifest.

| File | SHA-256 on benchmark host |
|---|---|
| anchor_studio.html | `3dd9eb7d418c0aacb5f962b7add75c8f9184d3d784c90463c66474a5c41574af` |
| anchor_study.html | `691ea81e2259de46286419f6145eabb90f206d1cb3abc62ac9f5c940db6a96ab` |
| anchor_lab.html | `26248fe57ddfafe5e02aec95eb7b867a1c3314cdadc1c630f1fd3208a41a064d` |

The Node 18 interface uses a different canvas backend. Its PNG output can differ from Chromium.

```sh
python emit_node.py
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
node draw.cjs 'A bicycle with a road in the background.' node.png 9471
```

```js
const {render} = require('./draw.cjs')
const {png, program} = render('A bicycle with a road in the background.', 9471,
  'anchor', {move: 0.5, cast: 0.8, bounce: 1})
console.log(program.plan.integration)
```

Both the studio and Node support `gather`, `site`, `shadow`, `light` and `anchor`. Preserve the program and source credits with shared outputs.

## Check archived measurements on CPU

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python ground.py report
python texture.py report
python literal.py report
python reuse.py report
python presence.py report
python inventory.py
git diff --exit-code -- report.json
cat archive/*.chunk | tar tzf -
```

The archive includes 960 heuristic programs, reference logs, 1,152 full-resolution PNG hashes and scores. The supplemental JSON files contain per-image measurements and hashes. Use the tested environment for exact floating-point aggregation and image hashes.

## Replay and optionally refit

The test used Python 3.10.22, Debian, DejaVu fonts and Chromium Headless Shell 156.0.8078.159. Other browser builds can produce different PNG digests.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install requests playwright==1.66.1 psutil==7.2.2 opencv-python-headless==5.1.0.95 scipy==1.15.3
# If chromium-headless-shell is missing
python -m playwright install chromium --only-shell
python sample.py 'Cat in front of a laptop looking up from the screen' --seed 1722104853 --out test.png
python smoke.py
python test_lab.py
python sample.py --replay
```

The following downloads COCO annotations and reconstructs both learned tables and supplemental data. Use a fresh checkout. The texture builder downloads only the 160 listed [source photos](../habitat/sources.json) and checks their SHA-256 digests. The validation set supplies placement test cases and evaluation targets only.

```sh
python coco.py
python panoptic.py
python prompts.py
python fit.py
python ground.py measure
python detail.py
python presence.py targets
git diff --exit-code -- prompts.json targets.json surfaces.json.gz sites.json.gz detail
```

## Repeat the GPU comparison

The [setup](../reference.sh) pins SANA-Sprint 1.6B 1024px revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`. The [runner](../context/reference_run.py) uses one BF16 step. The evaluation environment used PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124 and diffusers 0.35.2. The OpenAI CLIP weights, LAION aesthetic head and Faster R-CNN run only in external evaluation processes.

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
python lab.py --studio-only
python texture.py render
sprint/bin/python texture.py score
python texture.py report
python literal.py render
sprint/bin/python literal.py score
python literal.py report
python example.py
# Requires the verified photo cache created by detail.py
python reuse.py measure
sprint/bin/python presence.py measure
```

The primary batch uses three CPU workers. The timed passes in measure.sh run one image at a time sequentially. These are latency measurements after loading. Hash checks include PNG encoding. Byte-level identity across different hardware or browser builds is not guaranteed.

For randomized full-resolution review, run `python blind.py review` after regenerating the main images. Keep the generated key separate. Score a complete exported ballot with `python blind.py review --score votes.json`. No human votes entered the published results.
