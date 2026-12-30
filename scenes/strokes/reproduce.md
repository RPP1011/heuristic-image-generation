# Reproducing the stroke study

Use a fresh checkout of branch `experiment/strokes` and work in `scenes/strokes`. The base generator, extended generator and study viewer can all be built offline with the Python standard library. The run used the python:3.10-bookworm image with Debian chromium-headless-shell and fonts-dejavu-core.

## Existing evidence

```sh
python build.py
python audit.py
python -m pip install numpy==2.2.6 pillow==12.3.0
python analyze.py
python held.py
git diff --exit-code -- audit.json report.json
```

Open **stroke_studio.html** for the restricted model. **stroke_extended.html** adds 24 shape libraries under the With examples option. **stroke_study.html** also embeds reduced images, scores and source credits. `python build.py --studio-only` skips the evidence bundle.

The [manifest](prompts.json) is generated without any images, labels from scoring models or evaluation results. `python prompts.py` checks it against the authored captions and deterministic seed sequence. The compressed archive contains full-size PNG digests, heuristic program traces for every sample and evaluator records. List them with `cat archive/*.chunk | tar tzf -`. The [comparison sheet](held.jpg) is derived from the stored 256 px thumbnails. Use the CLI to reproduce full-size outputs.

## Browser CLI

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m playwright install chromium --only-shell
python sample.py "A blue butterfly above a pink flower" --seed 9471 --out sample.png
python sample.py "A gray owl on cream paper." --seed 7 --mode support --out owl.png
python smoke.py
python sample.py --replay
```

The CLI writes an attribution and program JSON beside each PNG. The four modes are `direct`, `chords`, `transfer` and `support`. Only support loads the extra shapes. The replay command checks all 192 transfer hashes and writes new timings. Use the same Chromium, OS and fonts for byte comparisons. The harness uses a system chromium-headless-shell when installed.

## Node API

The local test used Node 24.24.0. The canvas implementation can differ from Chromium, which was used for the benchmark.

```sh
npm install --no-save --no-package-lock @napi-rs/canvas@0.1.100
python emit_node.py
node draw.cjs "A purple butterfly above a pink flower" sample.png 9471 transfer
python emit_node.py --extend
node draw.cjs "A green owl" owl.png 9 support
```

```js
const {render, curves} = require('./draw.cjs')
const {png, program} = render('A sailboat', 12, 'transfer', {
  path: 0, arc: 0, bend: 12, width: 4.5, variation: 0.7
})
console.log(curves[12], program.plan.objects[0].ops[0])
```

The API uses zero-based indices. Only the first object's selected segment changes. Unsupported adjectives can be ignored or interpreted as nouns.

## Refit from vectors

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install scipy==1.15.3 scikit-learn==1.7.2 opencv-python-headless==5.1.0.95 requests==2.34.2
python fetch.py
python lexicon.py
python fit.py
python fit.py --extend
python audit.py
git diff --exit-code -- checkpoint data_hashes.json WORDNET_LICENSE audit.json
bash check_refit.sh
```

The fetcher takes the first 192 drawings per category from [simplified Quick, Draw! vectors](https://github.com/googlecreativelab/quickdraw-dataset). It reads just the initial bytes of each file. It keeps stroke coordinates only, ignoring recognition flags and player metadata. It downloads [Princeton WordNet 3.0 from the NLTK distribution](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip). The [input manifest](data_hashes.json) pins normalized coordinate files and the dictionary by digest. A changed source causes verification to fail. Fitting uses a Linux process pool and a CPU. Hashes may depend on numerical libraries and compression versions.

The final command works in a new temporary directory. It exposes only the 321 allowed sketch files and the dictionary, refits the restricted programs and compares their bytes with the original checkpoint. The extended shape fit is a separate process that loads the frozen alphabet.

## Rerun the comparison

Regeneration needs a Linux CUDA machine for SANA-Sprint and external scoring. The CPU generator has no dependency on those packages. The prior studio must be built from the parent experiment. The pinned reference weight revision and setup are in [reference.sh](../reference.sh). Keep the sketch files from the refit section for the geometric reuse check.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd ../relief && python build.py --studio-only)
echo '5989caf14a96e488e014e532779aa9dd998e529521cd49cd298877d15821d828  ../relief/relief_studio.html' | sha256sum -c -
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py >ref.log 2>&1
for d in archive previews; do mv "$d" "$d.previous"; done
bash run.sh >run.log 2>&1
bash measure.sh >bench.log 2>&1
python held.py
cat archive.previous/*.chunk | tar xzOf - hashes.txt | cmp - hashes.txt
```

Batch exports use up to three workers. The reported replays run sequentially with batch size one and check every output hash. Scores use OpenCLIP ViT-B/32 with the OpenAI weights and the LAION linear aesthetic predictor. The [scoring code](score.py) runs in a different process and receives the PNGs only after generation. It uses the list of prompts and targets to evaluate those images. No evaluator output selects seeds or samples.

For a blinded human comparison, run `python blind.py review --seed 86721` after regenerating the PNGs. Keep review.key.json separate, review the 192 pairs at review/index.html and export votes. Use `python blind.py review --score votes.json` to summarize them. Style can reveal which method generated a picture. No human votes are part of the posted results.
