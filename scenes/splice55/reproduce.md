# Reproduce experiment 55

Work from `scenes/splice55` in a checkout of [experiment/splice55](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/splice55). Use Bash on Linux with Python 3.10. Keep the neighboring [motif](../motif) and [anchor](../anchor) directories. The refit and benchmark overwrite measured files. Use a disposable checkout for those.

## Offline checks

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash smoke.sh
```

[env.sh](env.sh) links the previous models and credits, sets thread counts and joins the three byte segments of `atlas.zip` if absent. Its SHA-256 is recorded in [frozen.txt](frozen.txt). [smoke.sh](smoke.sh) checks hashes and archives, regenerates all five full-size examples from their prompts, verifies program replay, edits the donor order and requested split, and recomputes two reports. This passed from a clean copy without the training cache, network downloads or evaluator weights. Numerical backends or PNG libraries may affect byte equality.

[examples.zip](examples.zip) contains the first applicable single explicit subject, group, WordNet change and learned layout on distinct prompts, with both baseline and Stage for the word case. Keys in [pack.py](pack.py) and the archive index use zero-based prompt and seed indices. To regenerate the Stage pair example and change its second layer, run

```bash
python draw_scene.py --case 42 --engine stage --out pair.png
python draw_scene.py --replay pair.json --layer 1 --position .74 .54 --size .27 --out moved.png
```

[splice_plans.json](splice_plans.json), [words_plans.json](words_plans.json) and [stage_plans.json](stage_plans.json) record sampled parameters. Coordinates and extents are fractions of the canvas. The ordered donor annotation IDs index the archive. Reflection applies to the second donor before registration. The interface records 96 boundary positions on a 96 × 96 grid. Axis x gives horizontal position for each row. Axis y gives vertical position for each column. The inherited shape, surface and coefficient arrays describe the prior model's latent sample. Splice uses the donor IDs, pose, share and tint for the foreground. It does not use the prior's appearance weights to bound source reuse.

## Statistics without a GPU

```bash
source env.sh
python results.py
python panel_report.py
python ownership.py
git diff --exit-code -- results.json panels.json ownership.json
```

[results.py](results.py) reads archived measurements. [panel_report.py](panel_report.py) checks object and source IDs against the earlier plans. [ownership.py](ownership.py) reruns local comparisons from the texture archive. It evaluates every valid interior pixel with a 9 × 9 neighborhood fully inside the combined mask and averages the per-object fractions. Source comparisons use the warped and color-corrected RGB data before pose, requested tint and rendering on the background. Blend, Straight and Splice have their own output masks.

Interval triples give the point estimate and 2.5th and 97.5th percentiles from 10,000 paired bootstrap draws with seed 202651. Resampling groups both seeds and all targets for a prompt. Full-set estimates stratify by corpus. The detector subset contains only COCO captions. The candidate list stays fixed. These intervals do not cover other datasets or training runs.

### Conditional caption check

This post hoc check reports counts for each method's own fully detected subset, then for the same 64 images per method where Splice and SANA-Sprint both meet the criterion.

```bash
source env.sh
python - <<'PY'
from report import read
scores = {(r['method'],r['key']):r['rank'] for r in read('fresh_scores')}
presence = read('fresh_presence')
methods = ['press','splice','straight','reference']
def complete(m,k):
    return min(presence[m+'/'+k].values()) >= .5
keys = sorted(t.split('/')[1] for t in presence if t.startswith('splice/'))
shared = [k for k in keys if complete('splice',k) and complete('reference',k)]
for m in methods:
    own = [k for k in keys if complete(m,k)]
    for group in [own,shared]:
        print(m, sum(scores[m,k]==1 for k in group), 'of', len(group))
PY
```

## Refit on CPU

The following requires network access to COCO and the NLTK data repository. The existing photo manifest pins image IDs, hashes and [credits](../motif/sources.json). Future availability of these files is outside the experiment. The online refit is unnecessary for ordinary generation.

```bash
source env.sh
python -m pip install scipy==1.15.3 pillow==12.3.0 requests==2.32.5 nltk==3.9.2 playwright==1.66.1
bash train.sh
python bank.py
python lexicon.py
python position.py
sha256sum -c frozen.txt
```

[train.sh](train.sh) checks the COCO annotations, rebuilds training groups and fetches the previously selected training images. It refits and verifies both prior archives. The new atlas contains WebP appearances and PNG masks at 192 × 192 plus pair scores. [lexicon.py](lexicon.py) compiles 11,527 noun-to-category mappings under its sense filters from WordNet 3.0. A first-sense choice can still be wrong in context. [position.py](position.py) estimates pair offsets and log size ratios from the largest annotated instance of each class in each eligible image.

## Full reference and evaluator runs

Use a separate CUDA Python environment. The measured host had a 20 GB RTX 4000 Ada and an AMD EPYC 7352. Allow space for several GB of generated images, environments, photo cache and reference weights. Start in the same CPU shell as above after the refit. The first script below that downloads the model lives in the previous experiment. The local script of the same name runs this benchmark.

```bash
source env.sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash ../motif/fresh.sh
bash panel.sh
bash fresh.sh
python results.py
python ownership.py
python pack.py
```

The [model downloader](../motif/fresh.sh) pins SANA-Sprint revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`, Diffusers 0.35.2, Transformers 4.56.2, Accelerate 1.10.1 and Hugging Face Hub 0.35.3. Some transitive dependencies and evaluator downloads resolve at install time. [reference.py](../motif/reference.py) synchronizes CUDA and logs model time and time including PNG save separately.

[panel.sh](panel.sh) runs the previous 270 planned layers from 88 prompts through six renderers. Each object is normalized to a 260 px long edge on a 320 px gray canvas. [nouns.py](nouns.py) compares each to 80 noun labels using three fixed text templates. The 48 represented classes have unequal frequency. [panels.json](panels.json) includes per-class counts and macro averages.

[fresh.sh](fresh.sh) records code and checkpoint hashes before [sample.py](sample.py) selects 96 prompts with seed 600937. It excludes previous text, row and image IDs, filters token-set Jaccard overlap of 0.8 or higher with previous and already selected prompts, checks exact training-caption overlap, restricts length to 350 characters and screens specific words. It verifies an existing manifest on rerun. These checks cannot rule out semantic duplicates or training overlap with the reference.

The reference, Press, Splice and Stage render serially. The remaining four CPU variants run concurrently. [join.py](join.py) verifies all 1,536 PNG hashes before [judge.py](../motif/judge.py) and [reuse.py](reuse.py) run. [Time arrays](fresh_time.json) hold milliseconds, peak process RSS in bytes and peak allocated PyTorch CUDA bytes. The evaluator uses OpenAI ViT-B/32 through OpenCLIP, a hash-checked linear aesthetic head, and torchvision Faster R-CNN ResNet50 FPN V2 COCO weights. No neural predictions select sources, layouts, seams or generation seeds.

## Browser pages and review

Install DejaVu fonts and Chromium headless shell as `chromium-headless-shell` on the system path. After generating the PNGs, run

```bash
source env.sh
python viewer.py
python gallery.py
python check_review.py
python review.py --seed 740329 --full
```

[objects.zip](objects.zip) and [gallery.zip](gallery.zip) already contain populated HTML files. The HTML in the source directory consists of templates. For the label-hidden review, open `review.html`, rate the two seeds together and save a ballot. Use a separate seed for each reviewer. Omitting `--full` uses the archived 208 px previews and works without full-size renders. Keep resolutions separate. Ties split credit. Skipped questions are excluded. Different styles can reveal method identities. No human ratings are bundled.

```bash
python review.py --tally votes-740329.json
```
