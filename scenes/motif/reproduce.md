# Reproducing Motif and Press

Use the [experiment/motif branch](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/motif). Run commands from `scenes/motif` in a fresh checkout. The full rerun overwrites measurements, so keep original results in Git. The CPU workflow does not use the reference environment.

## Offline replay

Use Linux with Python 3.10. Archives containing HTML open locally after extraction. Extract [gallery.zip](gallery.zip) and [confirm.zip](confirm.zip) into different folders. Both contain a file named `gallery.html`. The HTML files in Git are unpopulated templates. [studio.zip](studio.zip) contains the populated vector editor.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python -m zipfile -e examples.zip examples
python draw.py --replay examples/example-1-press.json --out again.png
cmp again.png examples/example-1-press.png
python draw.py --replay examples/example-0-motif.json --out other.png
cmp other.png examples/example-0-motif.png
```

The examples contain both programs and PNGs for development prompts 0, 1 and 79. The script loads [motif.zip](motif.zip) directly, plus [press.zip](press.zip) for Press. It needs [selected.json](selected.json), [contributors.json](contributors.json) and [sources.json](sources.json) to attach credits.

Check the frozen hashes from the repository directory. The prompt digest in the freeze record refers to the confirmation manifest. Regenerate the two CPU arms without downloading photos. For a quick test, replace the prompt loop with `for r in rows[:2]:`. Different numeric backends, OpenCV or compression libraries may change byte-level hashes.

```bash
sed 's@  holdout.json$@  confirm/holdout.json@' confirm/frozen.txt | sha256sum -c -
python - <<'PY'
from draw import model, get_db, read, program, picture, sha
from pathlib import Path
db, archive = model(), get_db()
rows, hashes = read('confirm/holdout'), read('confirm/fresh_hashes')
for engine in ('motif', 'press'):
    dest = Path('confirm/fresh', engine)
    dest.mkdir(parents=True, exist_ok=True)
    for r in rows:
        for j, seed in enumerate(r['seeds']):
            k = f"{r['index']:02d}-{j}"
            p = program(db, archive, r['text'], seed, engine)
            data = picture(db, archive, p)
            assert sha(data) == hashes[engine][k][0], (engine, k)
            (dest / (k + '.png')).write_bytes(data)
    print(engine, 'verified', 2 * len(rows))
PY
```

We verified two byte-identical example replays and six confirmation hashes from a clean copy without training photos. The original benchmark also checked output hashes when joining results and producing previews.

## Recalculate the reports

The archived measurements and NumPy are sufficient. These commands do not rescore images.

```bash
python results.py
python panel_report.py
git diff --exit-code -- results.json panels.json
```

[results.py](results.py) combines the initial eight arms, three additional arms under [more](more) and three independently run confirmation arms under [confirm](confirm). Keys such as `03-1` refer to zero-based prompt 3 and its second seed. Time arrays record milliseconds, peak host RSS in bytes and allocated CUDA bytes. Interval triples record point estimate, lower and upper 95% limits. [panel_report.py](panel_report.py) verifies the ordered layer and template IDs before aggregating [nouns.json](nouns.json).

### Planner split

This uses identical image keys for all methods, including SANA-Sprint. The group comes only from the shared heuristic planner. A direct match can still be a parsing error.

```bash
python - <<'PY'
from report import read
from collections import Counter

for prefix in ['', 'confirm/']:
    programs = read(prefix + 'programs')
    scores = read(prefix + 'fresh_scores')
    if not prefix:
        scores += read('more/fresh_scores')
    for method in ('motif', 'press', 'cut', 'reference'):
        total, hits = Counter(), Counter()
        for row in scores:
            if row['method'] != method:
                continue
            layers = programs[row['key']]['layers']
            group = 'empty' if not layers else 'fallback' if layers[0]['word'] is None else 'direct'
            total[group] += 1
            hits[group] += int(row['rank'] == 1)
        if total:
            print(prefix or 'development', method, {g: (hits[g], total[g]) for g in total})
PY
```

## Label-hidden review

```bash
python review.py --seed 740328
# Open review.html, rate images, then save and tally the ballot.
python review.py --tally votes-740328.json
```

The default uses 208 px previews from [confirm.zip](confirm.zip). After regenerating the three sets of confirmation PNGs, run `python review.py --seed 740328 --full` for the 1024 px comparison. The page balances Press and SANA-Sprint sides within each corpus, shuffles prompts and shows both seeds for each method. Use a distinct seed per reviewer. Keep the two resolutions separate. Ties split credit and skipped questions are excluded. The style can reveal the method. The browser test checks interactions and discards its temporary file.

## Refit from COCO

This section and the rest of the guide require network access. A complete run needs temporary storage for the annotation archive, photo cache, model weights, environments and thousands of PNGs. Use a clean working directory with no stale logs or cached results. Keep the thread settings from the first step.

```bash
python -m pip install scipy==1.15.3 pillow==12.3.0 requests==2.32.5 playwright==1.66.1
python ../anchor/coco.py
python holdout.py
python targets.py
python plan.py
python catalog.py
python catalog.py --replay
python fit.py
python press.py
python acquire.py
sed 's@  holdout.json$@  confirm/holdout.json@' confirm/frozen.txt | sha256sum -c -
```

The annotation download produces `anno.zip`. [holdout.py](holdout.py) pins the PartiPrompts TSV digest and uses seed 821470. [confirm.py](confirm.py) later samples with seed 13579113. It excludes previously listed image IDs, prompt rows, text matches and token-set Jaccard overlap of at least 0.8 with previously used prompts or other selected prompts. It screens specified words, caps prompt length at 350 characters and checks for exact overlap with train captions. These checks do not establish semantic independence or exclude overlap with the reference model's training data.

The refit reuses the recorded selection, checks source hashes and rebuilds the checkpoints. The last acquisition step fetches the development Cut control's images. Source availability can change. For a new selection in a separate checkout, `python catalog.py --discover` and `python acquire.py --live` consult available attribution records and write new manifests. Changing those manifests invalidates direct replay. If refitting differs across numerical environments, use the committed archives for the original comparison.

## Reference, ablations and scoring

The measured machine had an AMD EPYC 7702 and an NVIDIA RTX A4000 with 16 GB of memory. Keep the CPU shell active. Invoke the separate GPU environment only as shown. [fresh.sh](fresh.sh) pins the Hugging Face snapshot to `19683c58b7ea290e55cedd8950ae1d86ada7ef96` and installs Diffusers 0.35.2, Transformers 4.56.2, Accelerate 1.10.1 and Hugging Face Hub 0.35.3. Some transitive packages and evaluator downloads are resolved at install time.

```bash
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash fresh.sh
gpu/bin/python -u reference.py
bash generate.sh
bash score.sh
bash plates.sh
bash more.sh
python audit.py
bash confirm.sh
python results.py
python isolate.py
gpu/bin/python nouns.py
python panel_report.py
```

[reference.py](reference.py) synchronizes CUDA, times the pipeline and records the time through PNG save separately. [generate.sh](generate.sh) isolates Motif with its model and manifest, then generates Cut and development variants. [plates.sh](plates.sh) runs the three contour variants in their own directory. Some development arms ran concurrently, so use the sequential confirmation measurements for timing comparisons. [confirm.sh](confirm.sh) copies the two models and renderer files, checks the new prompt list, writes the freeze record, renders both CPU methods and the one-step reference, then evaluates all three.

[targets.py](targets.py) intersects category names and aliases with non-crowd validation annotations. [judge.py](judge.py) uses a frozen OpenAI ViT-B/32 via OpenCLIP, the hash-checked LAION linear head and torchvision Faster R-CNN ResNet50 FPN V2. [reuse.py](reuse.py) checks proximity to the union of the two credited caches. [audit.py](audit.py) checks overlap within object groups and against Cut's selected donors. [isolate.py](isolate.py) renders each layer with its long edge scaled to 260 px on a 320 px neutral tile. [nouns.py](nouns.py) scores these images with three text templates per label. All neural work is confined to reference generation and evaluation. No model scores feed the draw function.

## Rebuild the examples and offline pages

Install DejaVu fonts and Chromium headless shell on the system path as `chromium-headless-shell`. The browser checks ran with Chromium 156.0.8078.159.

```bash
python panel_sheet.py
python pack.py
python studio.py
python gallery.py
python gallery.py --confirm
python check_review.py
```

These steps require the rendered files from the preceding section. They check image digests, exercise the pages offline and test SVG export. The committed galleries contain all 2,688 scene previews. The full-size PNGs are regenerated locally except for the six examples.
