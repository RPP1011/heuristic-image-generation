# Reproduce Weave, Relay and Cut

Work in `scenes/weave` on [experiment/weave](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/weave). Use a disposable checkout for regeneration. Some commands overwrite measured files. Use Python 3.10. The measured host ran Debian 12 with Python 3.10.22, an AMD EPYC 7352 and a single RTX 4000 Ada Generation.

## Inspect or replay without a GPU

Extract each archive separately. [inspector.zip](inspector.zip) opens as `hydrant.html`. [gallery.zip](gallery.zip) opens as `gallery.html`. [boundary.zip](boundary.zip) opens as `viewer.html`. These are offline pages. The GitHub HTML files are templates with no embedded study data.

For the small CPU test, extract [replay.zip](replay.zip) into a fresh directory and run these commands **inside that directory**. The included JPEGs, original photo credits, mask records and script are sufficient to replay the fixed prompt.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 scipy==1.15.3 opencv-python-headless==5.1.0.95 pillow==12.3.0 requests==2.32.5
python replay.py
python draw.py --offline --replay program.json --detail 0.6 --color 0.8 --out edit.png --studio
```

The test checks all three 1024 px PNG digests. Open `weave.html` to see the exact output, or `edit.html` to inspect the change. In the browser the mix slider interpolates between the enlarged palette-adjusted guide and the final output. The CLI changes the synthesis parameters. The two controls are most directly comparable at the endpoints. Outlines mark the nominal patch coordinates. Edge patches use reflected padding during synthesis, while the source canvases clip at the frame.

## New text

In the repository directory, install the same requirements as above. The CLI reads [bank.zip](bank.zip) directly when no uncompressed bank is present. The first use of an uncached source requires access to Flickr attribution metadata and COCO train2017 images. A live run can change if source availability changes. Save the program, its credits and the three JPEGs under `cache/` for exact replay.

```sh
python draw.py 'A weathered blue boat on a lake in the mountains.' --seed 7861 --out lake.png --studio
python draw.py --replay lake.json --offline --detail 1.2 --out detail.png
python draw.py --case 7 --out hydrant.png --studio
python draw.py --case 7 --policy bag --out unigram.png
python draw.py --case 7 --second --budget 32 --out small.png
```

A saved program includes source IDs, individual matched terms, the guide seed, color strength, patch indices, output hash and attribution. With a recorded map and side length `s = band_size // 8 + 1`, patch index `k` selects donor `k // (s*s)` at center `(8*(k%s), 8*((k//s)%s))` in the resized donor. Patches are 16 × 16 with stride eight. The JSON records donor order for Cut. Keep the program or the corresponding credits with exports.

To try Relay or Cut on new text, get the train masks. The following download is also used for the full refit. The two modes use the existing training polygons. Neither needs a neural segmentation model.

```sh
python ../anchor/coco.py
python draw.py 'A weathered blue boat on a lake in the mountains.' --seed 7861 --mode cut --out cut.png
python draw.py --case 7 --mode relay --out move.png
python draw.py --replay move.json --offline --out repeated.png
```

## Statistics and human review

Only NumPy is required to reproduce the three reports from archived measurements. No image download or model execution is needed.

```sh
python summary.py
python extended.py
python matched.py
git diff --exit-code -- summary.json extended.json matched.json
python review.py --seed 740327
# Open review.html, rate the pairs, then pass the exported file to the tally
python review.py --tally votes-740327.json
```

[review.py](review.py) hides method names for Weave and SANA-Sprint, displays both seeds and balances sides by corpus. It asks about visual quality, description, composition and useful variation. Use different seeds per reviewer. The 208 px ballot is for quick inspection. After regenerating PNGs use `python review.py --seed 740327 --full` for the native size. Keep the two kinds of votes separate. The styles may reveal which method is which. Ties split credit. No human ratings were collected.

## Refit and cache the frozen study

Get the verified annotations with `python ../anchor/coco.py` if `anno.zip` is absent. Use the CPU environment above. The fitted caption bank is 29,892 CC BY or BY-SA training photographs with at least 300 pixels on each side after a caption exclusion filter. Files for earlier experiments must remain in their original sibling directories.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python holdout.py
python targets.py
python plan.py
python acquire.py
python relay.py
sha256sum holdout.json bank.json
```

| File | SHA-256 |
|---|---|
| holdout.json | `92ee80c8bfee080cb76b3398aa6998deac7dccac3e12a06dde045fa48c9b4fe2` |
| bank.json | `707750c89fc772089d08bccca04f7eced66cbc73faed0d4411cf2d4be8f01fe2` |

[holdout.py](holdout.py) skips earlier prompt text, PartiPrompts rows and COCO image IDs using [exclude.json](exclude.json), which adds Tandem's three prompt lists to its exclusion file. COCO validation captions duplicated in training are excluded. [plan.py](plan.py) rejects exact text and image overlap with the fitted bank and generates the full rankings. The reference model's training overlap is unknown.

The original cache discovery ran `python acquire.py --live`, which visits training candidates in rank order, requiring a working attribution record, credit and valid image. That option replaces [picks.json](picks.json) and [credits.json](credits.json) and can change the experiment. For the benchmark, use the default replay command above. It downloads the 601 credited photos and checks all digests. Image availability still depends on COCO. During the timed Weave run every text ranking was regenerated against the full index and the five accessible choices checked against the frozen list. No validation image was used as a generation source.

## Rebuild all 1,920 images and measurements

The reference and external evaluators run in their own environment. [fresh.sh](fresh.sh) installs pinned pipeline dependencies and downloads the pinned SANA-Sprint revision. A CUDA-capable host with enough memory for approximately 10.92 GB of allocated tensors plus overhead is needed for this part. The prior renderer needs Chromium Headless Shell, libatomic1, libglib2.0-0 and DejaVu fonts. We used Chromium 156.0.8078.159. If the executable `chromium-headless-shell` is absent, install a matching browser via `python -m playwright install chromium --only-shell`.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install playwright==1.66.1 psutil==7.2.2
python -m zipfile -e ../tandem/tandem.zip .
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash fresh.sh
gpu/bin/python -u reference.py
python baseline.py
bash run.sh
python audit.py
gpu/bin/python -u reuse.py
python summary.py
bash cut.sh
python partial.py
python extended.py
bash paired.sh
python matched.py
python gallery.py
python check_review.py
python boundary.py
python draw.py --case 7 --offline --out hydrant.png --studio
python test.py
python kit.py
```

The primary reference, Tandem and Weave timed renders ran in sequence. Cut was rerendered in a separate process, verified against all original hashes, then Solo ran. Diagnostic variants that share four CPU workers have no comparable latency claim. Other setup or file processing can overlap. Hardware, versions and caching can change timings or low-order numerical results. Most exact checks compare to local outputs from the same run.

Each key such as `07-0` identifies a zero-based prompt and seed index. [fresh_hashes.json](fresh_hashes.json) contains image digests and a legacy interaction flag used by Tandem. [fresh_time.json](fresh_time.json) records milliseconds including export, host RSS bytes and allocated CUDA bytes. [reference.jsonl](reference.jsonl) also gives synchronized model-only time. [Cut](extra/fresh_hashes.json) and [Solo](solo/fresh_hashes.json) have separate directories to keep the original measurements frozen. The prediction tables, trace files, timings and [cut](cut_timing.json) and [solo](solo_timing.json) replays use those same keys. Recreating native PNGs requires several GB of disk beyond the model and environments.
