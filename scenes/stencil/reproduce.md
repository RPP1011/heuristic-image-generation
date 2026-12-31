# Reproducing experiment 56

Use a checkout of [experiment/stencil](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/stencil) on Linux with Bash and Python 3.10. Start in `scenes/stencil`. Keep the adjacent [motif](../motif/README.md), [splice55](../splice55/README.md) and [tandem](../tandem/README.md) directories. The scripts use their files directly. A full refit or rerun overwrites measured data. Use a disposable checkout for that work.

## Offline generation and verification

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash checks.sh
python draw.py 'A man riding a bicycle on the street' --seed 874 --out street.png
python draw.py --replay street.json --contact .5 --mirror --out shifted.png
python draw.py --set fresh --case 48 --engine context --out scene.png
```

[env.sh](env.sh) links the previous models and credits, joins the atlas segments when needed, sets Python import paths and limits CPU threads. The parameters in each sibling JSON include the seed, annotation IDs, source images, reflection and layout. The CLI recomputes texture and masks deterministically. Keep the JSON and source attribution with the PNG. Contact edits require a supported action. The separate standing-beside branch fixes the offset at zero.

[checks.sh](checks.sh) verifies the three digest lists, tests the archives, replays a saved program and checks an edited layout against its recorded separated control. It regenerates selected images in each test set, rebuilds the statistics and creates the preview ballot. No training image download, GPU or neural evaluator is required. Byte equality can depend on numerical backends, OpenCV and compression libraries.

[examples.zip](examples.zip) has six native-resolution images and their programs. Prompt indices and seed indices are zero based. For example, `focus-stencil-12-0` uses the first seed of prompt 12 in [focus.json](focus.json). [studio.zip](studio.zip) contains a fully populated page. The HTML files directly in Git are templates.

## Recompute the results

```bash
source env.sh
python results.py
python measure.py
git diff --exit-code -- results.json contact.json
```

[results.py](results.py) checks paired seeds, detector targets, record counts and SHA references, then aggregates archived measurements. Each interval lists the estimate and 2.5th and 97.5th percentiles from 10,000 bootstrap resamples with seed 202651. Both seeds and all categories from a prompt remain together. Broad full-set measures resample PartiPrompts and COCO separately. Natural captions are resampled by prompt. Controlled action estimates group the six contexts and two seeds by object category. There are just eight such clusters. These intervals are exploratory and omit uncertainty from training, choice of evaluator and multiple comparisons.

To inspect a particular render, join its key across the group's manifest, method records, hashes, scores, boxes and presence files. For example, look up `12-0` in [focus_stencil.json](focus_stencil.json), [focus_hashes.json](focus_hashes.json) and the row with that key and method in [focus_scores.json](focus_scores.json). The detector uses `stencil/12-0` in [focus_boxes.json](focus_boxes.json). Reference logs are ordered by prompt and seed. [measure.py](measure.py) rerasterizes the known layer outlines and measures their nearest pixel gap normalized by the person rectangle height. It measures the renderer's own geometry. It cannot establish visible contact or correct anatomy.

## Refit on CPU

The full refit uses online COCO training photos and checks their digests. Their continued availability is outside this repository. The default uses frozen credit manifests. The source-discovery mode of [learn.py](learn.py) was used once to choose the independent clothing bank. Repeating discovery can change the data. [The prior fit](../tandem/fit.py) produced the original keypoint case library used here.

```bash
python -m pip install scipy==1.15.3 pillow==12.3.0 requests==2.32.5 playwright==1.66.1
(
    cd ../splice55
    source env.sh
    bash train.sh
    python bank.py
)
source env.sh
ln -sfn ../motif/anno.zip anno.zip
ln -sfn ../motif/cache cache
python learn.py
python context_fit.py
sha256sum -c appearance.txt
sha256sum -c context.txt
```

Start from a clean checkout. If an older local `atlas.zip` exists in this directory, check its hash against [appearance.txt](appearance.txt) and use the newly rebuilt one from the neighboring experiment for the refit. [train.sh](../splice55/train.sh) now returns to `splice55` after fitting the earlier models. The original script tried to return to a different experiment named `splice`.

## Generate prompts, run the reference and score

The test machine had an AMD Ryzen 7 7700 and a single RTX A4500 with 20 GB of VRAM. Use a separate GPU environment. Allow disk space for the COCO annotation archive, training cache, model weights, environments and 2,592 primary and 288 follow-up PNGs. The run used a 37 GB container disk.

```bash
source env.sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash ../motif/fresh.sh
bash prepare.sh
bash refs.sh
bash render.sh
python places.py
bash score.sh
python results.py
python measure.py
python audit.py
python pack.py
bash combine.sh
python cross.py
python cross_sheet.py
```

The [reference downloader](../motif/fresh.sh) pins Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers to revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`, with Diffusers 0.35.2, Transformers 4.56.2, Accelerate 1.10.1 and Hugging Face Hub 0.35.3. Some transitive versions and evaluator weights resolve at runtime. [reference.py](../motif/reference.py) uses one inference step, BF16, batch size one and a seeded CUDA generator. It synchronizes CUDA and logs both pipeline time and elapsed time through PNG export.

[prepare.sh](prepare.sh) records the core model digests, copies the earlier paired prompts unchanged, and runs two new samplers. [sample.py](sample.py) uses seed 911607, excludes earlier text and IDs and screens near-duplicate prompts with token-set Jaccard similarity of at least 0.8. It checks the PartiPrompts digest and exact training caption overlap. [natural.py](natural.py) uses seed 859429. It requires an explicit person term, an action cue and annotated person and named object from the interaction vocabulary. It excludes earlier text and validation image IDs but does not apply the same near-duplicate screen. Both lists are checked on rerun. No prompt filtering uses output scores.

[render.sh](render.sh) runs isolated CPU processes for each arm. The paired and natural arms overlap in time. The two primary broad CPU arms run in sequence. [places.py](places.py) separately alternates Context and Background. For the recorded experiment some CPU work overlapped reference inference on other prompt sets. Use the sequential commands above to isolate resource contention. PNG timings omit model loading, source fitting and evaluation.

[join.py](join.py) checks each PNG's dimensions and digest, matching seeds, pose and texture controls, and disjoint source IDs. It asserts fallback equality and unchanged standing controls. [judge.py](../motif/judge.py) uses OpenAI ViT-B/32 via OpenCLIP, a hash-checked LAION linear aesthetic predictor and Faster R-CNN ResNet50 FPN V2 at 0.5 confidence. [reuse.py](reuse.py) compares broad outputs with the union of the two texture caches. [audit.py](audit.py) independently checks training mask reuse and aligned background tiles against the original JPEGs.

## Exploratory fourth combination

The first evaluation compared Straight, Stencil, Context and a background-only control on broad prompts. After looking at that comparison and the natural interaction results, we ran [combine.py](combine.py) on both sets. It retains the Straight subjects and places them over the context generator. The generator excludes foreground sources when selecting a background, so changing the foreground can also change which background is selected. [cross.py](cross.py) verifies equality with Context on inactive prompts and reports paired effects relative to Straight, Context and the reference, plus the interaction contrast. In the interaction contrast the background effect with posing is reduced by the background effect without posing.

[The follow-up archive](extra) contains the 288 additional images' digests, traces, scores and boxes. [cross_sheet.py](cross_sheet.py) checks all 288 PNG hashes and draws the first seed of eight regularly spaced interaction prompts. The additional images can be regenerated individually with `python draw.py --engine combined --set natural --case 0` or as a batch with `bash combine.sh`. These additional images are separate from the three initial galleries.

## Browser review

Install DejaVu fonts and a Chromium headless shell available as `chromium-headless-shell`. After regenerating the PNGs, run

```bash
source env.sh
python workshop.py
python gallery.py
python check_review.py
python review.py --full --seed 740330
```

[workshop.py](workshop.py) tests the offline interactive poses, change of seed, overlay, reset, mobile width and PNG export. [gallery.py](gallery.py) verifies all full-size images and makes three separate archives. [review.py](review.py) shuffles the broad prompts and balances the side assigned to Context and SANA-Sprint within each corpus. It displays both seeds. Use `python review.py --seed 740330` without regenerated PNGs to show the archived 208 px previews. After rating in `review.html`, save the ballot and run `python review.py --tally votes-740330.json`. Use a different seed per reviewer. Keep preview and full-size votes separate. Method labels are hidden, though styles may reveal them. No human ratings are bundled.
