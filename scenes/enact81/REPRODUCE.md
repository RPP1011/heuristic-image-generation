# Reproducing Enact

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/enact81`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

## Check the published run

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

The script verifies frozen inputs, extracts [raw scores and plans](logs.zip?raw=true), reproduces the main tables and intervals, replays all eight portable examples, tests pose, style and placement edits and checks PNG hashes for 120 individual renders. To repeat the main CPU benchmark and auxiliary checks, run the following sequence. Different native builds can change byte hashes.

```bash
source env.sh
bash archives.sh
python fetch.py
python data.py
python fit.py
python bodyfit.py
python learn.py
python focus.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python transfer.py
python calibrate.py
python smoke.py
bash benchmark.sh
python verify_all.py
for m in atelier scramble pose layout enact
do
  python latency.py "$m"
done
python pack.py
python local.py
```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index allows generation without the COCO archive. [Fit](fit.py) uses grouped COCO train captions and the largest non-crowd mask per category covering at least 0.1% of its image. Stored areas use the square root of the area fraction quantized to a byte. It retains terms appearing in at least eight images. No neural representation is used. [The index](corpus.npz?raw=true) contains training IDs, class areas and word counts.

[Sample](sample.py) uses seed 8140453. [Data](data.py) checks hashes for [Flickr8k](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). The broad set uses 24 captions from distinct Flickr8k test images, 24 complex prompts and 48 COCO validation captions. We exclude prior registered captions through Figure, high word-set overlap with those tests, prior COCO image IDs and duplicates of COCO train captions. The sampler screens potentially sensitive terms before rendering and excludes Flickr image names from Context and Figure. Filtering can skew difficulty. No attempt was made to deduplicate photographs across datasets by visual content. Use the committed prompts if upstream data change.

A disjoint 48-image COCO diagnostic matches at least two named categories against non-crowd masks larger than 0.3% of the frame. The first 24 have no person match and the next 24 do. The rule caps any one class pair at four per group. Nine prompts have just one retained instance per requested class. We compare the largest box of each category with the highest-confidence detection. This can penalize a reasonable image with different framing or instance choices. No validation boxes enter the renderer. Benchmark exposure of the reference and judges is unknown.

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
python counter.py
python effect.py
bash bind.sh
python clothes.py
python view.py
python review.py
python review.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds, identical scenery, subject proposals, palettes, object names and non-person texture sources across the five CPU variants. It checks that inactive variants are byte-identical to the corresponding baseline and that the combined program applies exactly the union of Pose and Layout changes. The new pose can select different body masks.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 37 broad cases and the two annotated classes for the 48 pairs. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures. [Effect](effect.py) partitions scenes by the operations they activate.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Stratification uses the two equal halves except for broad detection. These are descriptive percentile intervals without multiple-comparison adjustment.

## Matched pairs

[Focus](focus.py) defines 32 deliberately constructed scenarios before evaluation. There are two captions per scenario and two seeds per caption. Both captions share both seeds. These tests are separate from the natural prompts and specifically exercise known language operations. Each scenario contributes two trials. [Counter](counter.py) bootstraps scenarios 10,000 times, retaining the two seeds and both captions in each cluster. Confidence intervals are descriptive and uncorrected for multiple comparisons.

- [Posture](posture.py) runs torchvision Keypoint R-CNN COCO V1 on each posture image. Use the highest-scoring person. A score below 0.5 fails. Measure the signed downward displacement of the knee midpoint from the hips, divided by shoulder-to-hip midpoint distance. Sitting requires less than 0.55 torso lengths and standing requires at least 0.55. The stricter pair score requires both classifications to be correct. A separate direction check requires an increase greater than 0.20. Whole-body crops and visible legs make this task easier. The readout does not check for a chair, supporting surface or weight-bearing feet.
- [Calibration](calibrate.py) applies the fixed 0.55 rule to annotated COCO validation keypoints. Among images with one qualifying person and both knees, hips and shoulders labeled, it uses person captions naming one of the two postures without conflicts. There are 70/80 correct sitting cases and 135/152 standing. This tests the geometry rule with labels, excluding detector error.
- Spatial trials use the highest-confidence box per requested category, both at least 0.5. The first object's center must be more than 4% of canvas width or height on the requested side of the second. Both captions must pass for pair success. The direction check instead asks if the displacement increased by more than 8% across captions. Missing detections fail. The plan column uses nominal centers for a single planned layer of each class, with the same directional test. The grounded column additionally requires both categories in both images, including any prop in the posture tasks.
- Image-text assignment compares the total cosine similarity of matching images and captions with the total after switching the captions. Ties within 0.000001 get half credit. The per-image statistic counts each correct preference separately. Neither one measures absolute image quality.
- [Review](review.py) takes eight random posture scenarios, four left/right and four vertical cases with the second seed. It shuffles methods and independently swaps each pair. The assistant saw the first caption and chose left, right or unclear in each pair without column labels. [Selections](ratings.txt) give each row from left to right. Style can reveal the generator. There is no independent human panel.

## Natural-pose transfer and appearance

[Transfer](transfer.py) chooses one caption per eligible COCO validation image, taking the first by ID that mentions a person and contains a supported action. Require one person with area at least 2,700 pixels, all 13 joints annotated and at least ten visible, plus a minimum torso span. Each plan is built from the text and a deterministic seed. Only the subsequent comparison uses annotated joints. Center both skeletons on the pelvis, rescale to unit torso length, then minimize mean joint distance over horizontal reflection and whole-body side relabeling. This measures similarity to one observed pose, which may be just one of many valid interpretations. The posture subset includes any caption whose selected actions include sitting or standing. Paired intervals resample images 10,000 times.

The [training atlas](../gesture64/fit.py) groups pose observations, non-person boxes and caption terms by image. [Learning](learn.py) constructs deciles of 11 skeleton measurements from 19,004 training people. The training table keeps 1,288 single words observed in at least 20 scenes. Caption count weights saturate at four and the prior adds 22 global observations. [Motion](motion.py) ranks candidate words using the most informative measurement, then scores candidate poses with clipped feature evidence, caption terms, object proximity, visibility and seeded variation. The scramble control permutes the action evidence across skeletons. Motion reuses the [body mask library](../figure80/bodyfit.py) to draw the chosen skeleton.

The optional [clothing experiment](bind.py) was added after viewing results. It reassigns familiar garment phrases to one planned wearer, removes the extra layer and transfers its layout role when needed. Its small, selected samples cannot support general performance claims. The [attachment archive](attachments.zip?raw=true) contains edit decisions, scores and hashes.

[Local reuse](local.py) measures non-person surfaces across the two natural sets before placement. It compares 12 × 12 windows of at least 85% mask coverage and luminance standard deviation at least five with both registered sources. [Repetition](repeat.py) measures exact file hashes and within-method 32 × 32 RGB near duplicates below 0.05 RMSE on [0,1]. Regenerating this last diagnostic requires the original PNGs. Program traces, hashes, scores and previews are published in place of the full PNG corpus.
