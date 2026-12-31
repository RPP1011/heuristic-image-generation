# Reproducing Relay

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/relay86`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

## Check the published run

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

The script verifies frozen inputs, extracts [raw scores and plans](logs.zip?raw=true), reproduces the main tables and intervals, replays all eight portable examples, tests placement, texture, horizon and scenery edits and checks PNG hashes for 144 individual renders and 40 portable variants. To repeat the main CPU benchmark and auxiliary checks, run the following sequence. Different native builds can change byte hashes.

```bash
source env.sh
bash archives.sh
python fetch.py
python panoptic.py
python data.py
python photos.py
python fit.py
python bodyfit.py
python learn.py
python consensus_fit.py
python plates.py
python joint_fit.py
python fit86.py
python focus.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python smoke.py
bash benchmark.sh
python verify_all.py
for m in ground folio pose paired aligned relay
do
  python latency.py "$m"
done
python pack.py
python local.py
```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function and Stage and Folio background renderers. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index allows generation without either annotation archive. [Fit](fit.py) uses grouped COCO train captions and the largest non-crowd mask per category covering at least 0.1% of its image. Stored areas use the square root of the area fraction quantized to a byte. It retains terms appearing in at least eight images. No neural representation is used. [The index](corpus.npz?raw=true) contains training IDs, class areas and word counts.

[Sample](sample.py) uses seed 8628101. [Data](data.py) checks hashes for [Flickr8k](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). The broad set uses 24 captions from distinct Flickr8k test images, 24 complex prompts and 48 COCO validation captions. We exclude prior registered captions through Folio, high word-set overlap with those tests, prior COCO image IDs and duplicates of COCO train captions. The sampler screens potentially sensitive terms before rendering and excludes Flickr image names from Context, Figure, Enact, Consensus, Ground, Stage and Folio. Filtering can skew difficulty. No attempt was made to deduplicate photographs across datasets by visual content. Use the committed prompts if upstream data change.

The two-category diagnostic includes the exact 16 [previous prompts](../folio85/natural.json) with their original seed pairs, plus 16 further validation captions from previously unregistered IDs. We expanded the person vocabulary to cover roles and plurals, verified that both named categories had a non-crowd instance covering over 0.3% of the frame and capped any one category pair at six for the new sample. All 32 include a person. The first 16 are development cases. Results for the next 16 are reported separately. Neither validation boxes nor images enter generation. A copied case's retrieval rank is now against all 32 captions. Exposure of the reference and judges to these datasets is unknown.

## Reference and evaluation

Use a separate GPU virtual environment with CUDA 12.4 compatible drivers and about 45 GB of working disk. Install chromium-headless-shell, libatomic1 and DejaVu Sans for offline viewer tests.

```bash
source env.sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
python -m pip install playwright==1.66.1
bash ../motif/fresh.sh
bash refs.sh
bash score.sh
python pair.py
python metadata.py
python compare.py
python results.py
python repeat.py
python position.py
python novelty.py
gpu/bin/python contact_judge.py focus
gpu/bin/python contact_judge.py natural
python contacts.py
python survival.py
python interactions.py
bash probe.sh
bash restore.sh
python lab.py
python view.py
python review.py
python review.py --report
python quality.py
python quality.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds and per-variant invariants. The manifest verifies foreground class, donor, material, background and seed invariants against Folio. Pose must keep its layer locations. Paired and Aligned must share placement. Relay keeps Aligned's transforms and preserves the selected training pair. Programs without applicable interactions must reproduce Folio byte for byte.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 40 broad cases, both annotated classes for 32 validation captions and both named targets for 64 interaction captions. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Broad retrieval, cosine, aesthetics and diversity resample separately within the two equal halves. Broad detection is unstratified. Two-category comparisons stratify by the original and additional cases. These are descriptive percentile intervals without multiple-comparison adjustment.

## Learning the interaction

[Fit](fit86.py) reads only COCO training keypoints and instance annotations. It keeps large enough non-crowd actors with labels for 13 joints and at least nine visible. Candidate objects need polygons, area of at least 95 pixels, both dimensions at least four pixels and longest side at least 13 pixels. Each goes to the nearest eligible person by landmark-to-box distance plus a center penalty, normalized by person extent. Reject distant candidates and extreme size ratios. Keep at most one instance per person and object category. This is an association heuristic. People near a prop may have no physical relationship to it.

Each [record](actions.npz?raw=true) contains the image and two annotation IDs, category, normalized body points and torso scale, object center offset and relative size, a 32 × 32 binary silhouette, and distances from body landmarks to that silhouette. Two additional landmarks are the pelvis and shoulder midpoints. Training retains 42,895 records covering 24,239 people in 19,139 images and 79 prop categories. The cross-category vocabulary is inherited from [Ground](../ground83/REPRODUCE.md). Folio's [scene model](../folio85/REPRODUCE.md) supplies the background, materials, foreground inventory and initial arrangement.

[Relay](relay.py) greedily pairs actors with still available props, processing larger actors first. It scores compatible training records by caption terms, proximity, the observed size ratio and a seeded Gumbel draw. It excludes foreground, silhouette and background sources already selected by the base plan. It mirrors the observation as a unit to preserve the proposed ordering. The person receives new pose coordinates and five independent outline donors. No action word specifies a hand or a foot. An explicit upstream directional relation skips the operation.

[Object registration](contact86.py) compares the current outline to the training silhouette under 22 combinations of rotation and reflection. It penalizes large angles and mirroring. For observed landmarks within .095 person extents of the object, it searches translations in a bounded neighborhood. The goal is to reduce their weighted distance to the generated mask. A penalty discourages unnecessary displacement. This is a 2D contact operation. A small gap can also arise from occlusion, an oversized prop or an incorrect actor–object pairing. The [internal measurements](interactions.json) concern the generator's masks and cannot validate the finished image.

## Matched tests

[Interaction prompts](focus.py) use 32 subject, object and setting combinations with two seeds apiece. Each action is contrasted with standing beside the object in the first 16 or looking at it in the other 16. The first contrast triggers the existing directional rule. The second can produce a valid image with or without contact. Some verbs such as flying a kite do not require direct contact either.

[Independent contact evaluation](contact_judge.py) runs torchvision Keypoint R-CNN ResNet-50 FPN COCO V1 on each PNG to locate the highest-confidence person. A separate Mask R-CNN ResNet-50 FPN V2 COCO V1 model selects the highest-confidence mask of the named object. Both confidence scores must reach .5. The mask must have pixels at probability .5 or greater. The closest predicted landmark must be within .095 of the person's longest detected box side for the near count. Low-confidence landmarks may be inferred. The selected person may be unrelated to the prop in crowded scenes. Identical PNG hashes for the same requested class share detector work. These models never enter generation. [Visibility transitions](survival.py) are an exploratory breakdown added after reviewing the shuffled panels. They list the exact pairs where the detector lost or gained an actor, object or proximity signal after each operation. Wrist or ankle proximity uses the same threshold and excludes the other joints.

[Paired evaluation](contacts.py) assigns the two images to their captions by the sum of the two own-caption cosine margins. It awards half a point within .000001 of a tie. Preference requires both margins to be positive. Strict requires preference plus independent visibility of person and prop in both images. It does not require either pose to be physically correct. Intervals keep both seeds and both captions together. [Absolute placement](position.py) measures detected box IoU against the largest non-crowd annotation with missing detections scored zero. Its intervals group by validation image. A reasonable alternate framing can have low IoU.

[The locked-scene probe](probe.py) runs only the interaction selector again on the first Folio program, allowing it to read the second caption. The original object donors, setting, typed slots and upstream directional decisions are fixed. The first image must reproduce Relay's hash. This asks whether word conditioning within the operation can change an image on its own. It differs from two independent generations. [Scores](probe.json) retain unchanged pairs, ties and failures.

[Restoring three filtered words](restore.py) is a follow-up diagnosis on these same 64 pairs. It adds the image-level frequencies of “sitting”, “standing” and “beside” from COCO train captions to the interaction ranker with the same weighting as other terms. The original document length normalization and upstream Folio plan remain fixed. No other selector sees these words. [The rerun](restore.sh) checks the PNG hash against the original locked test for every caption without those words. This is separate from the primary benchmark. The [restored results](restored_probe.json) should be treated as exploratory.

[Review](review.py) randomizes method and side for 16 second-seed action comparisons. In [ratings.txt](ratings.txt) L or R gives the image matching the first caption, and ? indicates ambiguity. [Quality](quality.py) selects eight second-seed prompts from each broad half plus eight from the new two-category subset. [Grades](grades.txt) record coherent main subjects (C), recognizable but disconnected or fragmented subjects (F) and missing or unrecognizable subjects (M). These are assistant judgments of shuffled thumbnails. Style can reveal the method. No independent human panel participated.

[Novelty](novelty.py) compares complete images to all 2,986 registered photos and their horizontal flips at 32 × 32 with RGB RMSE on [0,1]. [Repeat](repeat.py) checks within-method duplicates. For local detail we compare 16 × 16 background patches with the warped and filled inputs and [12 × 12 foreground material patches](local.py) with both registered donors. The foreground test requires at least 85% mask coverage, omits figures and precedes orientation and placement. Both patch tests require luminance standard deviation of at least five. Source matches are not invariant to arbitrary transformations. The SANA training bank is unavailable.

The repository includes plans, measurements, hashes, previews and portable examples. The raw evaluation archive does not contain all full-size images. Rebuilding previews from scratch requires the rendered PNGs. The viewers work offline once extracted.
