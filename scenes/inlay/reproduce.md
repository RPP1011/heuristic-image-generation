# Reproduce Inlay

Use a fresh checkout of the [experiment/inlay branch](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/inlay). Work inside `scenes/inlay` with the preceding scene experiments intact. Scripts write into the working directory. Rerunning benchmarks replaces reports.

## Run without downloading photographs or GPU weights

Extract [inlay_studio.zip](inlay_studio.zip) and open the HTML in a browser. To build the same editor, frozen study and interactive lab from source, use Python 3.10 with the standard library.

```sh
python build.py
python pack.py
python explore.py
```

Use `python build.py --studio-only` for the editor alone. The editor contains the inference data and code. The study adds 1,152 archived previews and retrieval scores. The lab adds color and grayscale panel predictions plus direct region selection. The previews are 256 px reductions of the original 1024 px images.

| Output | SHA-256 on the benchmark host |
|---|---|
| inlay_studio.html | `c90a37da5f0584776ecebcd319f8b9c05dbc6c7ad0e5defe79a00a2d19a104b6` |
| inlay_study.html | `a33ee870bc9fa1cef83986de78cb1c1c09c92c5494fd851278920536fcb72581` |
| inlay_lab.html | `51951376962c62fb151c1584480f83fd3e77cc9f7315175d944a486068a3a31a` |

For a Node 18 build and an exhaustive test on the logical tiles before filtering, run the following. Node image encoding may differ from Chromium.

```sh
node intervene.cjs
git diff --exit-code -- edits.json
python emit_node.py
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
node draw.cjs 'A red oven to the left of a blue dog' node.png 331515399 inlay
```

```js
const {render} = require('./draw.cjs')
const {png, program} = render('A red airplane above a blue bicycle', 123, 'inlay',
  {view: 0, region: 6, alternate: true, invert: false, amount: 0.9})
console.log(program.plan.objects[0].regions.ops[6])
```

View and region indices are zero-based in JavaScript. Available modes are `fusion`, `natural`, `grain`, `wash` and `inlay`. The region controls affect the first fitted layer. Keep exported source credits with shared images.

## Audit the published results on CPU

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python mix.py
python sensitivity.py
python attribution.py
python gray.py
python broad.py report
python flip.py report
git diff --exit-code -- report.json mix.json
cat archive/*.chunk | tar tzf -
```

These reports use committed measurements. Exact report matching assumes the benchmark environment. On a second host the only numerical difference was 5.6 × 10⁻¹⁷ in the average tint strength. The archive contains 960 heuristic programs, reference logs, scores and PNG digests. No neural runtime is used in generation or this audit.

## Refit and render

The fit reads only the frozen [Fusion manifest](../fusion/sources.json), its [base fields](../fusion/fields/), COCO train2017 annotations and 336 hash-checked photos. The public annotation ZIP also contains validation captions, read separately for prompt selection. The benchmark used Python 3.10, Debian, DejaVu fonts and Chromium Headless Shell 156.0.8078.159. Other libraries or CPU architectures can produce rounding differences.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install requests scipy==1.15.3 playwright==1.66.1 psutil==7.2.2 opencv-python-headless==5.1.0.95
python coco.py
python fit.py
python prompts.py
git diff --exit-code -- prompts.json regions/
python build.py
# When chromium-headless-shell is absent
python -m playwright install chromium --only-shell
python sample.py 'A red oven to the left of a blue dog on a plain white background.' --seed 331515399 --out test.png
python smoke.py
python explore.py --test
python sample.py --replay
```

If a photo has become unavailable, the cached original under `cache/` must match the digest. The fitted model still builds offline without the cache.

## Regenerate full benchmarks

The [setup script](../reference.sh) pins SANA-Sprint 1.6B 1024px revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`. The [runner](../context/reference_run.py) uses one BF16 step and one image per seed. OpenCLIP ViT-B/32 with OpenAI weights and a separate LAION aesthetic head are external evaluators. They are never inputs to the renderer.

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
python mix.py
python sensitivity.py --measure
sprint/bin/python attribution.py --measure
sprint/bin/python gray.py --measure
python explore.py --test
python broad.py select
python broad.py render
sprint/bin/python broad.py reference
sprint/bin/python broad.py score
python extra.py
python flip.py select
python flip.py render
sprint/bin/python flip.py reference
sprint/bin/python flip.py measure
python contact.py
```

The initial heuristic render uses three workers. Timings use separate sequential replays after loading. The [generalization test](broad.py) verifies a pinned PartiPrompts TSV checksum and excludes the rows from Ink, Syntax and Fusion. Its records identify zero-based rows after the header. The [color reversal test](flip.py) reuses only the first seed and changes the two color words.

For randomized full-resolution human review, run `python blind.py review` after rendering. Keep the generated key separate. To analyze an exported ballot, run `python blind.py review --score votes.json`. No human votes enter the reported results.
