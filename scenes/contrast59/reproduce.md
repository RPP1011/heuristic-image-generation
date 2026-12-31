# Reproduce the 1024 × 1024 comparison

Use a checkout of [experiment/contrast59](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/contrast59), Linux, Bash and Python 3.10. Commands start in `scenes/contrast59`. Use a disposable checkout for refitting and scoring because the commands rewrite results and linked files.

## Offline

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash checks.sh
python draw.py --case 0 --engine whole --out red.png
python draw.py --replay red.json --layer 0 --tone blue --out blue.png
python draw.py --set natural --case 7 --engine contrast --second --out learned.png
python results.py
python surface.py
```

[env.sh](env.sh) links archived fits and joins split archives. [checks.sh](checks.sh) verifies the frozen inputs, validates image archives, tests selective recoloring, replays examples and renders four additional cases per CPU engine against the recorded hashes. It regenerates the equal-size lexicon, the summary and source-layer diagnostics, then creates a preview review page. Different OpenCV builds or CPUs can change PNG digests. The [program](draw.py) accepts `--region 4` to inspect a group without any word matching.

[results.py](results.py) works from the saved scores, hashes and logs alone. [surface.py](surface.py) uses only fitted assets and the recorded object programs. The red version of every controlled noun at each seed supplies one layer. On the 192 px normalized grid, only nonoverlapping 8 × 8 tiles fully inside both registered inputs and both outputs are eligible. Tile error is the root mean square across all channels and pixels. Detail similarity uses a blur residual with sigma 2. Each of the 96 layers contributes equally. These measures compare aligned regions before recoloring and placement. They do not measure pixel matches to the original uncropped photographs.

## Optional refit

The older [Graft instructions](../graft58/reproduce.md) describe photo selection, registration and the inherited caption learner. Use the published source manifests. A network refit depends on continued availability of the recorded photos. Full evaluation also needs the raw cache for the nearest-photo search.

```bash
python -m pip install requests==2.32.5 scipy==1.15.3 pillow==12.3.0 playwright==1.66.1
(
  cd ../splice55
  source env.sh
  bash train.sh
  python bank.py
)
(
  cd ../graft58
  source env.sh
  ln -sfn ../motif/anno.zip anno.zip
  ln -sfn ../motif/cache cache
  python ../stencil/learn.py
  bash fit.sh
)
source env.sh
ln -sfn ../graft58/lvis.zip lvis.zip
ln -sfn ../motif/cache cache
bash make.sh
python link.py
sha256sum -c frozen.txt
python audit.py
```

[link.py](link.py) fits a smoothed table of log likelihood ratios using old class names and aliases. Each old class contributes nested training samples up to 18, 65, 225, 850 and all images with that class. Eight binned statistics describe mention rate, lift over the corpus, repetition, phrase ending, early position, plural evidence, relative annotated area and phrase length. The additive score assumes independent evidence. The F0.6 threshold of 3.25 was chosen on the old fitting data. It is not a calibrated probability.

For new groups the learner receives training memberships and areas, with no category names as scoring inputs. It applies hand-written filters, keeps up to three phrases, requires the score to be within 1.6 of the leader and rejects close cross-group collisions. [table.json](table.json) and [shortlist.json](shortlist.json) make the decisions inspectable. [wide.py](wide.py) then adds candidates in decreasing score order with an ambiguity penalty, stopping at the previous learner's 645 entries. [audit_all.py](audit_all.py) uses the withheld vocabulary and validation annotations solely for measurement. A missing positive or negative annotation stays unknown.

## Held-out prompts

* [sample.py](sample.py) uses seed 8701672 for 48 PartiPrompts and 48 COCO validation captions. It filters previous prompt IDs and text, checks word-set similarity and excludes exact training-caption matches. Only the first stratum uses category quotas.
* [prompts.py](prompts.py) uses seed 915732. The 48 natural captions require a matching LVIS validation annotation and an explicit name or synonym. The controlled test selects 48 nouns disjoint from the previous controlled test, split across the more and less frequent groups. Each subject and fixed gray neighbor lack a joint mention of the selected terms in a single COCO training caption. This does not exclude co-occurrence under synonyms or in photos.
* Keep both seeds for every prompt. For the controlled test the same two seeds repeat for all four combinations in a block. The selection cannot guarantee that Sprint has never encountered these prompts or photos.

## Full rerun

Allow space for the raw cache, weights, environments and 3,840 PNGs. The recorded run used one Ryzen 7 7700 and RTX A4500 with 20 GB VRAM. The CPU and GPU environments are separate. From the prepared checkout above run

```bash
source env.sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash ../motif/fresh.sh
bash render.sh
bash matched.sh
bash refs.sh
bash score.sh cpu
bash score.sh sprint
python merge.py
python results.py
python surface.py
python pack.py
```

[Reference](../motif/reference.py) uses [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers) revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`, Diffusers 0.35.2, Transformers 4.56.2 and Accelerate 1.10.1. Reference latency includes synchronized inference and PNG saving. CPU latency includes planning, rendering, encoding and writing. Initial model loading is excluded. [render.sh](render.sh) runs six CPU methods concurrently per set. Matched runs separately. In the reported run the reference and part of CPU-output judging overlapped. The serial order above avoids that overlap. For isolated CPU timings launch `python trial.py fresh whole` or substitute any other primary arm, with the host otherwise idle. Each method generates once per input and seed.

[join.py](join.py) checks source separation, sizes, hashes, seed pairs and plan invariants. [judge.py](../motif/judge.py) uses OpenCLIP ViT-B-32-quickgelu with OpenAI weights, a linear LAION aesthetic predictor and Faster R-CNN ResNet50 FPN V2. [binding.py](binding.py) ranks each vertically centered 512 px crop against all 54 labels and measures RGB changes on edited pairs. [reuse.py](reuse.py) compares each broad output to digest-verified training photos by image cosine similarity. The reference's training corpus is unavailable for that test. None of these models participate in heuristic generation.

[Intervals](../motif/report.py) use 10,000 paired bootstrap draws with seed 202651. Broad sampling preserves source strata, natural sampling clusters by prompt, and controlled sampling keeps all eight outputs per block together. Detection resamples eligible prompts. Intervals describe sampling uncertainty only. They exclude evaluator biases and multiple-comparison corrections.

## Review

Install DejaVu fonts and Chromium's headless shell as `chromium-headless-shell`. With the rendered PNGs available, run

```bash
source env.sh
python studio.py
python gallery.py
python check_review.py
python review.py --full --seed 60521
```

The viewer and galleries run offline. The review page hides method labels for Whole versus Sprint and balances sides by corpus. Open `review.html`, rate both seeds, export, then run `python review.py --tally votes-60521.json`. Use a different seed per reviewer. Omitting `--full` uses the archived previews. Keep the two resolutions separate. No human votes are bundled.
