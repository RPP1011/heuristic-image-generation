# Reproducing experiment 57

Use a checkout of [experiment/pivot57](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/pivot57) on Linux with Bash and Python 3.10. Start in `scenes/pivot57`. Keep the adjacent [stencil](../stencil/README.md), [motif](../motif/README.md), [splice55](../splice55/README.md) and [tandem](../tandem/README.md) directories. The scripts use their files directly. A full refit or rerun overwrites measured data. Use a disposable checkout for that work.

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

[checks.sh](checks.sh) verifies the two digest lists, tests the archives, replays a saved program and checks an edited layout against its recorded separated control. It regenerates selected images in each test set, rebuilds the statistics and creates the preview ballot. No training image download, GPU or neural evaluator is required. Byte equality can depend on numerical backends, OpenCV and compression libraries. This run used a different host from experiment 56. All 192 archived per-image records matched for each of Straight and Stencil after excluding digest, time and RSS. Only 62 Straight PNG digests and 40 Stencil digests matched across runs. We did not isolate the cause. We regenerated every control, reference and score here. Avoid pooling image hashes or comparing small score changes across those runs.

```bash
python - <<'PY'
import json
from pathlib import Path
for name in ('focus_straight.json', 'focus_stencil.json'):
    a,b=[json.loads((Path(d)/name).read_text()) for d in ('.','../stencil')]
    def clean(v):return {k:t for k,t in v.items() if k not in ('sha','ms','rss')}
    assert a.keys()==b.keys() and all(clean(a[k])==clean(b[k]) for k in a)
    print(name,sum(a[k]['sha']==b[k]['sha'] for k in a))
PY
```

[examples.zip](examples.zip) has six native-resolution images and their programs. Prompt indices and seed indices are zero based. For example, `focus-pivot-12-0` uses the first seed of prompt 12 in [focus.json](../stencil/focus.json). [studio.zip](studio.zip) contains a fully populated page. The HTML files directly in Git are templates.

## Recompute the results

```bash
source env.sh
python results.py
python measure.py
python follow.py
python omit.py
git diff --exit-code -- results.json contact.json follow.json
```

[results.py](results.py) checks paired seeds, detector targets, record counts and SHA references, then aggregates archived measurements. Each interval lists the estimate and 2.5th and 97.5th percentiles from 10,000 bootstrap resamples with seed 202651. Both seeds and all categories from a prompt remain together. Broad full-set measures resample PartiPrompts and COCO separately. Natural captions are resampled by prompt. Controlled action estimates group the six contexts and two seeds by object category. There are just eight such clusters. These intervals are exploratory and omit uncertainty from training, choice of evaluator and multiple comparisons.

To inspect a particular render, join its key across the group's manifest, method records, hashes, scores, boxes and presence files. For example, look up `12-0` in [focus_pivot.json](focus_pivot.json), [focus_hashes.json](focus_hashes.json) and the row with that key and method in [focus_scores.json](focus_scores.json). The detector uses `pivot/12-0` in [focus_boxes.json](focus_boxes.json). Reference logs are ordered by prompt and seed. [measure.py](measure.py) rasterizes both layers. It divides the nearest mask gap and the anchor-to-visible-prop distance by the longer side of the person's rectangle. Masks use an alpha threshold of 0.5. The actor occludes the prop. This is a geometry check within the renderer. It cannot establish anatomical correctness or whether an action looks plausible.

## Refit on CPU

The full refit uses online COCO training photos and checks their digests. Their continued availability is outside this repository. The default uses frozen credit manifests. The source-discovery mode of [learn.py](../stencil/learn.py) was used once to choose the independent clothing bank. Repeating discovery can change the data. [The prior fit](../tandem/fit.py) produced the original keypoint case library used here.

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
# Run in the disposable checkout. These write the linked Stencil assets.
python ../stencil/learn.py
python ../stencil/context_fit.py
sha256sum -c appearance.txt
```

Start from a clean checkout. If an older local `atlas.zip` exists in this directory, check its hash against [appearance.txt](appearance.txt) and use the newly rebuilt one from the neighboring experiment for the refit.

## Generate prompts, run the reference and score

The test machine had an AMD EPYC 7702 and a single RTX 4000 Ada Generation with 20 GB of VRAM. Use a separate GPU environment. Allow disk space for the COCO annotation archive, training cache, model weights, environments and 3,072 primary and 288 follow-up PNGs. The run used a 37 GB container disk.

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
bash score.sh
python results.py
python measure.py
python audit.py
python pack.py
python omit.py --batch
python omit.py
bash borrow.sh
bash borrow_score.sh
python follow.py
python compare.py
```

The [reference downloader](../motif/fresh.sh) pins Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers to revision `19683c58b7ea290e55cedd8950ae1d86ada7ef96`, with Diffusers 0.35.2, Transformers 4.56.2, Accelerate 1.10.1 and Hugging Face Hub 0.35.3. Some transitive versions and evaluator weights resolve at runtime. [reference.py](../motif/reference.py) uses one inference step, BF16, batch size one and a seeded CUDA generator. It synchronizes CUDA and logs both pipeline time and elapsed time through PNG export.

[prepare.sh](prepare.sh) records the core model digests, links the earlier paired prompts unchanged, and runs two new samplers. [sample.py](sample.py) uses seed 7913401, excludes earlier text and IDs and screens near-duplicate prompts with token-set Jaccard similarity of at least 0.8. It checks the PartiPrompts digest and exact training caption overlap. [natural.py](natural.py) uses seed 424897. It requires an explicit person term, an action cue and annotated person and named object from the interaction vocabulary. It excludes earlier text and validation image IDs but does not apply the same near-duplicate screen. Both lists are checked on rerun. No prompt filtering uses output scores.

[render.sh](render.sh) runs isolated CPU processes for each arm. Arms within a group run concurrently. The recorded run overlapped some CPU work with reference inference and other CPU jobs. For isolated times, run each individual `python trial.py fresh METHOD` separately in a disposable copy. PNG timings omit model loading, source fitting and evaluation.

[join.py](join.py) checks each PNG's dimensions and digest, matching seeds, pose and texture controls, and disjoint source IDs. It asserts fallback equality and unchanged standing controls. [judge.py](../motif/judge.py) uses OpenAI ViT-B/32 via OpenCLIP, a hash-checked LAION linear aesthetic predictor and Faster R-CNN ResNet50 FPN V2 at 0.5 confidence. [reuse.py](reuse.py) compares broad outputs with the union of the two texture caches. [audit.py](audit.py) independently checks training mask reuse and aligned background tiles against the original JPEGs.

## Follow-up and word effects

The first riding example suggested that selecting textures to fit an occluded outline could retrieve only a piece of the object. [free.py](free.py) uses Straight's donors, cut fraction and horizontal orientation for a matching class whenever no source conflicts with the actor or geometry. It keeps the fitted actor, recomputes the object's aspect ratio and reruns the same solver. If no match is available it keeps Pivot. [borrow.sh](borrow.sh) creates a separate [evaluation directory](extra) for the two interaction sets. [follow.py](follow.py) compares with the primary arms on the same prompt pairs and counts borrowed appearances. This is exploratory, with no independent confirmation set.

[omit.py](omit.py) replaces each alphanumeric token of length at least two outside [the stop list](../motif/plan.py) with `zzqxzz`, one occurrence at a time. It rerenders the complete image, including grain, with the same seed. The batch run verifies original digests against Wash. [effects.json](effects.json) contains the unchanged flags, affected program fields, mean absolute differences and fractions of pixels where any 8-bit channel changed by more than 12. A change can come from rearranged n-grams or a different photo choice. The photos field includes background reflection. An unchanged image means only that this particular intervention failed to change the pixels. The records do not label semantic correctness.

```bash
python omit.py 'a racoon holding a shiny red apple over its head' --seed 803785617
python words_check.py  # after installing the browser from the next section
```

## Browser review

Install DejaVu fonts and a Chromium headless shell available as `chromium-headless-shell`. After regenerating the PNGs, run

```bash
source env.sh
python workshop.py
python gallery.py
python check_review.py
python review.py --full --seed 740330
```

[workshop.py](workshop.py) tests the offline interactive poses, change of seed, overlay, reset, mobile width and PNG export. [gallery.py](gallery.py) verifies all full-size images and makes three separate archives. [review.py](review.py) shuffles the broad prompts and balances the side assigned to Wash and SANA-Sprint within each corpus. It displays both seeds. Use `python review.py --seed 740330` without regenerated PNGs to show the archived 208 px previews. After rating in `review.html`, save the ballot and run `python review.py --tally votes-740330.json`. Use a different seed per reviewer. Keep preview and full-size votes separate. Method labels are hidden, though styles may reveal them. No human ratings are bundled.
