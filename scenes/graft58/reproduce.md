# Reproducing Graft

Use [experiment/graft58](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/graft58) and keep the sibling experiments. Use Linux, Bash and Python 3.10 in `scenes/graft58`. A full benchmark overwrites logs and results. Use a disposable checkout.

## Offline verification

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash checks.sh
python draw.py --region 4 --seed 8139 --out clock.png
python draw.py --case 0 --engine local --out red.png
python draw.py --replay red.json --layer 0 --tone blue --out blue.png
python draw.py --case 1 --engine local --out direct.png
cmp blue.png direct.png
```

[env.sh](env.sh) sets the import path, limits BLAS threads, links the previous fits and joins the split texture archives. The renderer uses [Pivot](../pivot57/README.md), [Stencil](../stencil/README.md), [Splice](../splice55/README.md), [Tandem](../tandem/README.md) and [Motif](../motif/README.md). No training photos or model downloads are needed for offline generation. The benchmark used a single host for all controls. OpenCV and CPU differences can affect PNG digests on another host.

[checks.sh](checks.sh) verifies the frozen inputs, embedded example programs, image archives, blind and supplied-name routes and a direct program edit. It checks selected renders from the two-seed records, audits the vocabulary, recomputes the primary and follow-up summaries and creates the preview ballot. Run `python results.py`, `python audit.py` or `python compare.py` separately after sourcing the environment to review individual summaries. The precomputed measurements are sufficient.

## Build the training bank

The bank is published as [part 00](regions.zip.00) and [part 01](regions.zip.01). For a full refit, fetch the exact source files with the supplied manifests. Some original URLs may disappear. Use the cached fits to avoid that dependency.

```bash
python -m pip install requests==2.32.5 scipy==1.15.3 pillow==12.3.0 playwright==1.66.1
(
    cd ../splice55
    source env.sh
    bash train.sh
    python bank.py
)
source env.sh
ln -sfn ../motif/anno.zip anno.zip
ln -sfn ../motif/cache cache
python ../stencil/learn.py
bash fit.sh
sha256sum -c frozen.txt
python audit.py
```

The refit of the older layers writes through links into the previous directories. The frozen [choices](choices.json) and [appearance credits](extra_sources.json) record region IDs and SHA-256 digests. Only the discovery run used `bash fit.sh --discover`. It prioritizes large, well-contained regions in the eligible train-only photo bank. It tries the highest ranked three photos per group and then additional candidates if needed. Each group uses at most three distinct images. Repeating discovery is sensitive to source availability.

[extract.py](extract.py) verifies the [LVIS v1 training archive](https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip). See Gupta, Dollár and Girshick, [LVIS](https://www.lvisdataset.org/). LVIS supplies instance outlines and membership. The fit excludes categories overlapping existing names and aliases. The appearance path restricts candidate photos to the COCO training pool from the earlier license and caption filters. It rescales each mask to 192 px and extends nearest interior colors into registration padding. Pair affinity compares shape overlap, aspect ratio, tint and crop quality. Encoded surfaces use WebP at quality 84. The published archives can be recreated using `split -b7000000 -d regions.zip regions.zip.`

### Which information is hidden?

[name.py](name.py) reads membership, the old vocabulary and COCO training captions. It receives no new category names or synonyms. The group IDs come from annotated categories. It is allowed to use training captions for other member images beyond the few images sampled for appearance. It counts a term once per image for document frequency. Repeat mentions across captions earn a bounded bonus. Terms can be single words or adjacent pairs.

For a group of size n, k documents containing a term, d overall documents containing it and N training documents, the smoothed rate is (k + 0.5)/(n + 5). The score multiplies the square root of that rate by log(rate × (N + 20)/(d + 2)), a multiplier for repeated mentions and the square root of k/(k + 6). Minimum support, lift, spelling, stopword and ambiguity filters apply. Among the top six options, an accepted term must score at least 1.10 and at least 70% of the group maximum. If two groups compete for a term the stronger score must beat the other by at least 10%. [Evidence](evidence.json) records the shortlisted counts and scores. [Audit](audit.json) compares the surviving terms with normalized annotation names, including synonyms. It randomizes name assignments across groups 2,000 times for a chance check.

The [program builder](graft.py) tries longer matches first and reserves existing explicit classes and color words. Graft lets supplied names win a tie on the same normalized phrase. A longer learned phrase can still absorb a shorter supplied name. Unmatched prompts call the previous Pivot pipeline. A prompt containing an extension uses the independent slot planner and may therefore lose pose information. The new classes use a common size prior. The renderer interpolates aspect ratios, registers two shapes and combines their textures. These are source-based composites.

## Prompt construction

```bash
source env.sh
bash prepare.sh
```

The previous section supplies the annotation ZIP and cache. [sample.py](sample.py) checks the PartiPrompts file digest. Seed 428115 draws 48 PartiPrompts and 48 COCO validation captions with prior-text, row and image exclusions. This sample also screens near duplicates against earlier prompt word sets, rejects exact COCO training caption matches and does not require any supported noun.

[prompts.py](prompts.py) uses seed 732857 for both diagnostics. The natural set requires captions and images from COCO validation, an image with a corresponding [LVIS validation](https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip) annotation and an explicit name or synonym for a new group in the caption. The two validation sources overlap. Images used in COCO training and earlier prompts are excluded. These 48 captions deliberately favor the expanded vocabulary.

The controlled set selects 48 unambiguous normalized name mappings in the sense that the accepted phrase maps to a single annotation group. Everyday words may still have multiple senses. We draw 24 from each half of the ranked group sizes. The two subjects in each prompt have **no joint mention of their selected normalized word forms in a single COCO training caption**. Synonyms, image co-occurrences and external model training are uncontrolled. The test uses 24 blocks, each with two new nouns, two colors and a fixed gray object chosen from six familiar categories. Two seeds repeat within each block. All four combinations have the same syntax. None of the sets measures the reference model's own training overlap.

## Full 1024 px benchmark

Use a GPU environment separate from the CPU renderer. The recorded run used a 40 GB container disk and a 16 GB RTX 2000 Ada Generation. Leave space for 3,072 primary and follow-up PNGs, environments, raw photos, model downloads and metadata.

```bash
source env.sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash ../motif/fresh.sh
bash refs.sh
bash render.sh
bash score.sh
bash local.sh
bash local_score.sh
python pack.py
python illustrate.py
```

The [reference downloader](../motif/fresh.sh) uses Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers at revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`, Diffusers 0.35.2, Transformers 4.56.2 and Accelerate 1.10.1. [reference.py](../motif/reference.py) uses BF16, one step and a seeded CUDA generator, and records synchronized timing. [render.sh](render.sh) uses a separate CPU process per method and runs each group of methods concurrently. In the recorded run, some CPU rendering and fitting overlapped the reference. For isolated operation run the commands sequentially and use `python trial.py fresh METHOD` once per CPU method.

[join.py](join.py) checks the primary raw PNG sizes, digests, held-out IDs, donor separation within a layer, control mappings, seed pairing and fallback equality. [judge.py](../motif/judge.py) scores the images after rendering. [binding.py](binding.py) checks full PNG digests again, then measures paired RGB differences and embeds two 512 px squares centered vertically on the left and right halves. Each crop is ranked against all 54 object names using the same photo template. A crop can contain some background or miss an off-center object. [reuse.py](reuse.py) computes nearest whole-photo similarity against the deduplicated, digest-verified appearance cache. There is no exhaustive training-set copy test.

[results.py](results.py) and [compare.py](compare.py) use the same [paired bootstrap](../motif/report.py) with 10,000 draws and seed 202651. Each interval is the estimate followed by the 2.5th and 97.5th percentiles. Broad resampling preserves the two source strata. Natural resampling groups the two seeds by prompt. Controlled resampling keeps each block of eight outputs together. Detection resamples only the eligible COCO prompts. Intervals do not model multiple comparisons, evaluator uncertainty or retraining.

### Follow-up control

A check that a neighbor stayed fixed under a color edit failed on the original Named planner. We removed that invariance assumption from validation and measured it for all cases. The original images and scores remain in the main comparison. [Local](slot.py) masks color words other than the current object's assigned color before choosing that object's view. It keeps the original layout and skips a substitution if the object list would change. Its [separate records](control) and [paired comparison](comparison.json) are exploratory. This change has only been tested on the controlled prompts. It does not solve general variable binding.

## Interactive checks

Install DejaVu fonts and Chromium's headless shell as `chromium-headless-shell`. With the benchmark PNGs present, run

```bash
source env.sh
python studio.py
python gallery.py
python check_review.py
python review.py --full --seed 60521
```

The viewer and galleries are tested offline at mobile width. The HTML source files are templates. Open the populated pages inside the ZIP files. The review page conceals method labels and balances sides by corpus. Rate both seeds on quality, accuracy, composition and useful variation. Export and run `python review.py --tally votes-60521.json`. Use a distinct seed per reviewer. Without the full-size files, omit `--full` and use the archived previews. Keep the two resolutions separate. No human ratings are included.
