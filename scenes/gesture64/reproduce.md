# Reproduce Gesture

Use Linux, Bash and Python 3.10 on [experiment/gesture64](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/gesture64). Run from `scenes/gesture64` with the sibling directories present. Use a disposable checkout for refitting or a full run because it overwrites outputs.

## Offline

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash checks.sh
python draw.py --case 4 --method bundle --out board.png
python draw.py --replay board.json --tip wrist0 370 235 --out hand.png
```

[env.sh](env.sh) extracts the earlier [Scope kit](../scope63/kit.zip) and creates local links. The kit distributed here flattens those imports. [checks.sh](checks.sh) verifies archive integrity and frozen inputs, recomputes the tables and pose audit, checks direct renders against portable programs, tests four zero and full strength constraints, and edits a wrist in an isolated runtime. All 35 sampled PNGs matched on the run host. Other CPUs, libraries and PNG encoders may give different hashes. Local replay must be exact.

## Prepare the training data and prompts

The archived inputs are sufficient for generation. To recreate them, use the public COCO 2017 annotations. No new training photos are required.

```bash
source env.sh
curl -fL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python sample.py
python ../motif/targets.py
python fit.py
python axis.py
sha256sum -c frozen.txt
```

[Sampling](sample.py) uses seed 9931702 and a hash-checked PartiPrompts file. It excludes previous caption text, earlier image IDs and Parti row IDs, exact training captions and high token overlap with earlier tests or other selected prompts. It filters content and length and samples by category with backfill. COCO captions use one example per validation image. The additional 48 interaction captions require a person annotation, a word for a person, an activity term and at least one other annotated class named in the caption. An activity cue can be a noun such as skateboard. These are natural captions, not an intervention set with identical wording apart from one verb.

The [fit](fit.py) requires the nose and all twelve shoulder, elbow, wrist, hip, knee and ankle coordinates to be annotated. Occluded joints are accepted. The largest eligible pose in each training image contributes a row. Terms pool across captions. Image IDs of the planned drawing sources are excluded from pose selection. The blend uses a second pose among the 96 highest ranked examples, with a small fallback weight when no close match is available. The [box aspect pass](axis.py) recovers the width-to-height ratio of the same training instance.

## Full comparison

Install DejaVu Sans, Chromium's `chromium-headless-shell` and the required Linux libraries for gallery checks. A CUDA 12.4 compatible GPU and access to public weights are needed for the reference and scoring. The CPU renderer needs neither. Start from the prepared environment above.

```bash
source env.sh
python -m pip install pillow==12.3.0 playwright==1.66.1
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
bash ../motif/fresh.sh
bash refs.sh
bash benchmark.sh
bash score.sh
bash extra.sh
python audit.py
python overlap.py
python results.py
python pack.py
python view.py
bash checks.sh
```

The [reference](../motif/reference.py) uses [SANA-Sprint 1.6B](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96), Diffusers 0.35.2, BF16, one inference step, no intermediate timesteps, 1024 × 1024 and batch one. The text and integer seeds match across methods. The samplers use different randomness. [Broad](reference.jsonl) and [interaction](natural.jsonl) logs record timing, hashes and memory. The one-step setting is the only reference configuration measured.

[benchmark.sh](benchmark.sh) runs six CPU methods concurrently. Bundle was added after inspecting previews. The earlier five methods were rerun from the updated launcher and all 1,440 original PNG digests matched. [extra.sh](extra.sh) runs Aspect separately after the main scoring pass and retains its independent logs. This second follow-up changes both view selection and the orientation rule. The two follow-ups and the caption overlap sensitivity check are exploratory. The prompts were visible during development. The runs are not a blind confirmation of parity.

## Interpreting the evidence

* [Manifest checks](manifest.py) verify seeds, hashes, resolution, source disjointness within programs, drawing and pose controls, and constancy of both solved limb lengths. [Extra checks](extra.py) require unpaired cases to remain unchanged. [The viewer](view.py) verifies each full-size PNG before producing its 208 px preview. Browser tests cover both seeds, prompt navigation, overlays and a phone-width viewport.
* [Scoring](../motif/judge.py) uses OpenCLIP ViT-B/32 with OpenAI weights, cosine alignment, a frozen linear LAION aesthetic head and Faster R-CNN ResNet-50 FPN v2. Diversity is one minus cosine between seeds. Detection requires confidence of at least 0.5 for each named eligible class. Broad detection covers 84 of the COCO images. The broad caption retrieval pool is all 96 prompts, and the interaction pool is all 48. Neither scores nor neural features feed generation.
* [Keypoint recovery](keypoints.py) uses Torchvision Keypoint R-CNN ResNet-50 FPN at 0.5 person confidence. For programs with one actor it reports the best agreement among detections under one consistent assignment of sides. It uses a distance threshold of 0.35 times the programmed torso scale. Person counts are reported for every method, including the unposed baseline and Sprint.
* [Pose proximity](audit.py) uses the RMS Euclidean distance across 13 joints after recentering at the hips and dividing by torso length. It reports minimum, median, 95th percentile and maximum. [Overlap](overlap.py) measures Jaccard similarity of normalized non-stopword sets against individual training captions in the pose archive. The filtered counts retain the original ranking pool. No claim is made about Sprint's training overlap.
* [Results](results.py) use 10,000 paired bootstrap draws with seed 202651, resampling prompts with both seeds together and stratifying broad metrics by source. Detection uses only eligible prompts. Triples in [results.json](results.json) give the point estimate and the 2.5th and 97.5th percentiles. No correction for multiple comparisons is applied.
