# Reproduce Cast

Check out [experiment/cast](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/cast) including the sibling experiments. Run the commands in `scenes/cast`. Regenerating data writes local files.

## Offline studio and sample

Extract [cast.zip](cast.zip) and open the HTML. A rebuild uses Python's standard library, [model.json](model.json), [cast.js](cast.js) and the verified [Perch studio](../perch/perch.zip). The full-size [example](example.zip) includes the program and photo credits.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build.py
sha256sum cast.html
```

The expected HTML digest is `c6a6fb41d9bfc81fe380529ff38d0c7f496f17e9019ed29be0b89230ed288c43`. The host used Python 3.10, Debian, DejaVu fonts and Chromium Headless Shell 156.0.8078.159. Exact PNG hashes may vary with fonts and browser version.

```sh
python -m pip install numpy==2.2.6 scipy==1.15.3 pillow==12.3.0 opencv-python-headless==5.1.0.95 playwright==1.66.1 psutil==7.2.2
# When chromium-headless-shell is missing from PATH
python -m playwright install chromium --only-shell
python sample.py "A dog is sitting down in a backseat." --seed 874 --out drawing.png
python test.py
python examples.py
```

The CLI writes a PNG and JSON program. The default is `--style cast`. Try `perch`, `quality` and `best` for the other policies. The UI test replays eleven prompts against an independent copy of Perch and tests all six manual overrides, reset, role reversal and mobile layout.

## Check the archived evidence on CPU

```sh
python final.py
python analysis.py
python coverage.py
python validate.py
python isolated.py
git diff --exit-code -- final.json analysis.json coverage.json
```

The broad study has prefix `fresh` and the category study has prefix `focus`. Keys are zero-based prompt and seed indices. Trace items are arrays of category, baseline slot, resulting slot and COCO image ID. In these records slots are zero-based. The UI presents them as 1 through 6. Hash records hold SHA-256 and the number of affected layers eligible for selection, zero for SANA-Sprint. The time records give wall milliseconds, host RSS bytes and peak CUDA allocation. Raw detections, per-image CLIP scores, reference JSONL logs and selection records are included.

## Refit and regenerate prompts

```sh
python ../anchor/coco.py
python fit.py
python validate.py --measure
python holdout.py
python targets.py
python focus.py
python build.py
git diff --exit-code -- model.json validation.json holdout.json fresh_targets.json focus.json
```

[Training](fit.py) uses only COCO train2017 annotations and captions. [Validation](validate.py) refits the same model while recording cue predictions for COCO validation masks, and asserts that model bytes do not change. The silhouette diagnostic can use validation images also represented by captions in the generation study. Its labels never go into the selector. [Perch](../perch/reproduce.md) and [Clarity](../clarity/reproduce.md) document the underlying image representations and source fits.

[Exclusions](exclude.json) include the previous Perch study. The new broad manifest SHA-256 is `970e8398c8e34abf8e23d41f6ed5b492f414e87f0fb7b41beee6fa7dac1fc432`. COCO image IDs are disjoint between the new studies, and both exclude exact train-caption matches. The [focused sampler](focus.py) uses a randomized round robin over single category names appearing in both text and annotations. Each prompt gets one designated target, even if several objects are mentioned.

## Full 1024 × 1024 comparison

Use the built studio and committed manifests. The neural evaluation environment is separate from rendering.

```sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash fresh.sh
gpu/bin/python -u reference.py
gpu/bin/python -u reference.py --focus
bash run.sh
python coverage.py
python gallery.py
```

The reference revision and primary dependencies are pinned in [fresh.sh](fresh.sh). The reference uses one inference step, BF16 and synchronized CUDA timing. A clean run regenerates both studies sequentially. On the measured host only the three-worker focused render overlapped reference inference for that same subset. The broad reference and heuristic benchmark ran separately. To repeat the overlap, after the first reference finishes run `python -u trial.py --focus >focus-running.log 2>&1 &` while starting the second reference. The driver waits for completion if that log exists. Remove a stale log before a fresh run. Use broad-set timings for speed comparisons.

[Trial](trial.py) checks input plans, scene transforms, reference hashes, fixed placement and exact equivalence when the slot stays unchanged. [Gallery](gallery.py) verifies all 1,536 PNG hashes before downsampling. The gallery contains previews. Full PNGs beyond the supplied example require local regeneration.
