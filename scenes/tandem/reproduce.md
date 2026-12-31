# Reproduce Tandem

Use [experiment/tandem](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/tandem) with the sibling directories present. Work from `scenes/tandem` in a disposable checkout. The study scripts write local files.

## Offline editor and CLI

Extract [tandem.zip](tandem.zip) and open `tandem.html` in a modern browser. The bundle includes the planner, source maps and rendering code. The primary build needs only the Python standard library. The optional Prototype builder imports the fitting dependencies even when using the committed fit.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build.py
python -m pip install numpy==2.2.6 scipy==1.15.3 opencv-python-headless==5.1.0.95
python prototype.py
sha256sum tandem.html prototype.html
```

| HTML | SHA-256 |
|---|---|
| tandem.html | `aab4695a5eea0b2c81bd08148d7e7a7e6f4c9f977deda7f5d7d4fbc1de6edfd6` |
| prototype.html | `710fab8edda936ea015dd7648c66ecef01dd55fea3e63686020d949bcd341f3b` |

[build.py](build.py) checks the parent editor's hash before extending it. [Tailor](../tailor/reproduce.md) documents its assets. [prototype.py](prototype.py) adds another policy to the second editor. Both use the joint-fitted Tailor figure by default. Use the **Scene plan** control for policy comparisons.

The measured system used Python 3.10 on Debian 12, Chromium Headless Shell 156.0.8078.159, libatomic1 and DejaVu fonts. If no `chromium-headless-shell` executable is on PATH, install a compatible shell using `python -m playwright install chromium --only-shell`. Exact PNG hashes can depend on installed fonts and browser version.

```sh
python -m pip install pillow==12.3.0 playwright==1.66.1 psutil==7.2.2
python sample.py 'A man riding a bicycle on the street.' --seed 874 --out drawing.png
python sample.py 'A woman sitting on a bench in a park.' --style prototype --out park.png
python test.py
python examples.py
```

The CLI writes a PNG and a JSON trace. Choose `tailor`, `apart`, `tandem` or `prototype`. [Browser tests](test.py) cover 12 independent replays of the parent, the slider, reset, three controls and a phone-sized viewport. [Example archive](example.zip) includes the full 1024 px bicycle scene and program.

## Recompute statistics with no GPU

```sh
python final.py
python analysis.py
python contrast.py
git diff --exit-code -- final.json analysis.json transfer.json contrast.json
```

The broad set uses the prefix `fresh` and [holdout.json](holdout.json). The controlled set uses `focus` and the additional COCO set uses `natural`. Each image key is the zero-based prompt index followed by the zero-based seed index. Hash records contain SHA-256 and an indicator of whether the interaction planner ran. The reference and original baseline have indicator zero. Time records store elapsed milliseconds, host RSS and peak CUDA allocated bytes. Reference JSONL files include synchronized time before PNG export.

[final.py](final.py) reads the stored thumbnail statistics. Use `--pixels` after generating full PNGs to recompute them. [analysis.py](analysis.py) checks the controlled variants for identical source IDs, scale and orientation and uses individual CLIP scores, boxes and mask distances. It writes the natural transfer report when those detections exist. [contrast.py](contrast.py) reads the additional evidence in `extra/`. [report.py](report.py) implements the clustered bootstrap.

The following cross-tabulation counts pairs passing both spacing tests and getting the caption assignment right. The first axis is spacing success and the second is a strict assignment win. Ties count as zero here. Both methods below have no assignment ties.

```sh
python - <<'PY'
from collections import Counter
from report import read
gap = read('proximity')
for m in ['tandem','reference']:
    margin = {r['key']:r['action_margin'] for r in read('focus_scores') if r['method']==m}
    counts = Counter()
    for i in range(0,96,2):
        for j in [0,1]:
            u,v = f'{i:02d}-{j}',f'{i+1:02d}-{j}'
            a,b = [gap[m+'/'+k]['distance'] for k in (u,v)]
            passed = a is not None and a <= .03 and b is not None and b > .03
            counts[passed, margin[u]+margin[v] > 0] += 1
    print(m,counts)
PY
```

### Compare program sources with detections

The following Node.js command recovers foreground category names by looking up source image IDs. It refuses ambiguous or unknown sources. Each observation represents one target category for one image. The broad targets are limited to the annotated subset.

```sh
node <<'JS'
function audit(read) {
  const assets = read('../fusion/sources')
  const category = new Map()
  for (const [name, views] of Object.entries(assets))
    for (const v of views) for (const a of v.sources) {
      if (category.has(a.image) && category.get(a.image) !== name) throw Error('ambiguous')
      category.set(a.image, name)
    }
  const result = {}
  for (const set of ['fresh','natural','focus']) {
    const traces = read(set+'_trace').tandem
    const checks = read(set+(set==='fresh' ? '_presence' : '_boxes'))
    const groups = result[set] = {}
    for (const [key, row] of Object.entries(traces)) {
      const seen = new Set(row.photos.map(id => category.get(id)))
      if (seen.has(undefined)) throw Error('unknown image')
      if (row.actors.length) seen.add('person')
      for (const [name, value] of Object.entries(checks['tandem/'+key] || {})) {
        const score = Array.isArray(value) ? value[0] : value
        const tag = name==='person' ? (seen.has(name) ? 'actor' : 'no actor') :
          seen.has(name) ? 'object field' : name in assets ? 'unused class' : 'outside bank'
        const group = groups[tag] ??= {n:0, detected:0, misses:{}}
        group.n++
        if (score >= .5) group.detected++
        else group.misses[name] = 1 + (group.misses[name] || 0)
      }
    }
  }
  return result
}
const fs = require('node:fs')
console.log(JSON.stringify(audit(f=>JSON.parse(fs.readFileSync(f+'.json','utf8'))),null,2))
JS
```

## Refit and reconstruct manifests

```sh
python ../anchor/coco.py
python fit.py
python build.py
python prototype.py --fit
python holdout.py
python targets.py
python focus.py
python natural.py
git diff --exit-code -- model.json centers.json holdout.json fresh_targets.json focus.json natural.json
```

The fit uses COCO train2017 keypoints, segmentation annotations and captions. Only the supplemental fit reads rendering masks. Its training pass checks that the original model is unchanged. [Exclusions](exclude.json) extend the previous experiment with its two evaluation sets. The samplers exclude earlier prompt text and COCO image IDs. The natural COCO prompts and controlled texts are screened for exact training-caption matches. These checks apply to our fits. SANA-Sprint's training overlap is unknown.

| Manifest | SHA-256 |
|---|---|
| holdout.json | `a2096520ca19a082d3a917dc747080a935742103de815ce064937ef15782edd3` |
| focus.json | `f7e30227c08485a2133df64b18e447157ae91be34e23499cb7dd0f3e78ddabee` |
| natural.json | `47bcb8f9f3bf150aa5bd0e00e2c7ec092d279d53f3722fff0834158a0020a427` |

## Regenerate the comparisons

SANA-Sprint and all neural evaluators use a separate environment. [fresh.sh](fresh.sh) pins the SANA-Sprint revision and inference dependencies. The following commands regenerate the contrasts sequentially.

```sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash fresh.sh
gpu/bin/python -u reference.py
gpu/bin/python -u reference.py --focus
bash run.sh
bash outside.sh
python gallery.py
python check_review.py
python variant.py
bash variant.sh
python alts.py
```

On the measured host the two broad timing workloads ran separately. Focused CPU rendering with three workers ran concurrently with focused reference inference. To repeat that scheduling, launch `python -u trial.py --focus >focus-running.log 2>&1 &` alongside the second reference. The driver waits for this log if present. Use a clean checkout without a stale log. Additional CPU rendering overlapped neural scoring after the broad runs. Use only broad timings for comparisons. Source and measurement checks run throughout generation.

[gallery.py](gallery.py) verifies 1,632 PNG hashes and packages 240 px previews. [alts.py](alts.py) verifies the 288 exploratory renders and their Tandem counterparts before generating preview sheets. Regenerate original PNGs locally for full-resolution comparisons.

## Label-hidden paired review

```sh
python review.py --seed 740325
# Use this after regenerating the broad PNGs to study the original resolution
python review.py --seed 740325 --full
# Open review.html, save your ratings, then supply the exported path
python review.py --tally votes-740325.json
```

The interface hides labels and balances the sides within each corpus. It shows two seeds per method for each broad prompt and scores quality, description, composition and useful variation separately. Styles and source inspection can reveal identity. Give each reviewer a different seed. Keep preview and full-size reviews separate. The tally splits ties and omits skipped or missing items. The UI smoke test uses a temporary download that it discards. No human votes are included.