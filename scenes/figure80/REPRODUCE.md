# Reproducing Figure

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/figure80`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

## Check the published run

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

The script verifies frozen inputs, extracts [raw scores and plans](logs.zip?raw=true), reproduces the main tables and intervals, replays all six portable examples, tests pose, style and placement edits and checks PNG hashes for 96 individual renders. To repeat the main CPU benchmark and auxiliary checks, run the following sequence. Different native builds can change byte hashes.

```bash
source env.sh
bash archives.sh
python fetch.py
python data.py
python fit.py
python bodyfit.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python hold.py
python pose_demo.py
python smoke.py
bash benchmark.sh
python verify_all.py
for m in context rig nearest blend sculpt atelier
do
  python latency.py "$m"
done
python pack.py
python local.py
```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index allows generation without the COCO archive. [Fit](fit.py) uses grouped COCO train captions and the largest non-crowd mask per category covering at least 0.1% of its image. Stored areas use the square root of the area fraction quantized to a byte. It retains terms appearing in at least eight images. No neural representation is used. [The index](corpus.npz?raw=true) contains training IDs, class areas and word counts.

[Sample](sample.py) uses seed 8024511. [Data](data.py) checks hashes for [Flickr8k](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). The broad set uses 24 captions from distinct Flickr8k test images, 24 complex prompts and 48 COCO validation captions. We exclude prior registered captions through Context, high word-set overlap with those tests, prior COCO image IDs and duplicates of COCO train captions. The sampler screens potentially sensitive terms before rendering and excludes Flickr image names from Context. Filtering can skew difficulty. No attempt was made to deduplicate photographs across datasets by visual content. Use the committed prompts if upstream data change.

A disjoint 48-image COCO diagnostic matches at least two named categories against non-crowd masks larger than 0.3% of the frame. The first 24 have no person match and the next 24 do. The rule caps any one class pair at four per group. Eight prompts have just one retained instance per requested class. We compare the largest box of each category with the highest-confidence detection. This can penalize a reasonable image with different framing or instance choices. No validation boxes enter the renderer. Benchmark exposure of the reference and judges is unknown.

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
python errors.py
python people.py
gpu/bin/python keypoints.py
python keypoints.py --report
python measure.py
bash factor.sh
python view.py
python review.py
python review.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds, identical scenery, proposals, poses, palettes, object metadata and source choices across the six CPU variants. It checks that the four learned variants use the same five mask IDs per actor and that all 158 images without planned actors are byte-identical across CPU variants.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 37 broad cases and the two annotated classes for the 48 pairs. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures. [Errors](errors.py) crosses category detection with whether the intended caption ranked first.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Stratification uses the two equal halves except for broad detection. These are descriptive percentile intervals without multiple-comparison adjustment.
- [Outline recovery](hold.py) uses one eligible person per COCO validation image, taking the first eligible annotation in ID order. It excludes all current COCO benchmark images and checks disjointness from the training library. Some images may have appeared in older diagnostics. For every method we supply the same ground-truth joints and torso scale in a normalized crop. Context uses nonzero pixels from a rendering on black. The new renderers threshold the signed distance at zero. Edge sampling and anti-aliasing therefore differ. We bootstrap 689 images with replacement 10,000 times. This conditional test gives no credit for parsing or choosing a pose.
- [Keypoint recovery](keypoints.py) runs torchvision Keypoint R-CNN ResNet-50 FPN COCO V1 on 86 benchmark images per method with one planned figure. We take the top person, count every joint as wrong below 0.5 detection confidence and measure the fraction of 13 predictions falling within 10% of the longest span of the planned joints. Strict uses the designated side. Symmetric permits one left-right relabeling of the whole skeleton. The reference has no prescribed skeleton, so we only report its detection rate here. [Measure](measure.py) compares each prediction against every other prompt's target after centering and matching the longest span. It also checks source exclusions and unchanged non-actor renders. Bootstrap intervals in these auxiliary tests resample prompts without strata. The mismatch comparison holds the alternative pose bank fixed.
- [Factorial control](factor.py) adds two post hoc variants on the 130 renders with at least one planned actor. It supplies the geometric Rig distance field and depth to the Sculpt and Atelier finishing functions. These use the same composition, palettes, joints and placement as the main runs. New image hashes, keypoint estimates and scores are in [factor.zip](factor.zip?raw=true). Extract alongside the main logs and run `python factor.py report` to recalculate the [table](factor_results.json). Each comparison uses only eligible rows, both seeds and unstratified paired prompt resampling. CLIP rankings still use the full caption sets.
- [Review](review.py) uses seed 803421 and samples eight prompts with a planned actor from each of three groups, the first and second broad halves and pairs. It shuffles the four CPU methods and reference separately per row. The assistant reviewed the second seed at roughly 144 pixels per image. C means a coherent human figure at this scale, F means a recognizable but visibly malformed, merged or disconnected figure and M means no recognizable figure. Counts, props and prompt adherence are separate. The assistant knew the experiment and could often infer the method visually. [Ratings](ratings.txt) are a qualitative check with no independent human raters.
- [Local analysis](local.py) uses the fixed non-person surfaces. It compares non-overlapping 12 × 12 windows before placement. Coverage must be at least 85% and luminance standard deviation at least five. The score is the maximum centered correlation to either registered source at the same position. [Repetition](repeat.py) measures within-method file hashes and 32 × 32 RGB near duplicates below 0.05 RMSE on [0,1]. Recalculating this last check needs the rendered PNGs.

## Inspect the training data

[Body fitting](bodyfit.py) reads non-crowd polygons from COCO 2017 train person keypoints. All 13 target joints must be labeled and at least 10 visible. Area, box dimensions, mask coverage, torso length and proximity to annotated limbs must pass the filters in the script. Seed 80367 selects 9,500 from 23,002 eligible masks. [bodies.npz](bodies.npz?raw=true) stores annotation and image identifiers, joint coordinates and packed binary masks in a 144-pixel square. [Raw outline rows](hold_rows.json) and [pose estimates](keypoint_rows.json) make the two diagnostics replayable without GPU dependencies. The training library favors visible people and can transfer annotation artifacts.
