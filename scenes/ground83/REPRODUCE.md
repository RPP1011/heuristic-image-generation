# Reproducing Ground

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/ground83`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

## Check the published run

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

The script verifies frozen inputs, extracts [raw scores and plans](logs.zip?raw=true), reproduces the main tables and intervals, replays all eight portable examples, tests placement, texture, repair and object visibility edits and checks PNG hashes for 120 individual renders. To repeat the main CPU benchmark and auxiliary checks, run the following sequence. Different native builds can change byte hashes.

```bash
source env.sh
bash archives.sh
python fetch.py
python fetch_lvis.py
python data.py
python fit.py
python bodyfit.py
python learn.py
python consensus_fit.py
python align.py
python hostfit.py
python ownership.py
python focus.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python smoke.py
bash benchmark.sh
python verify_all.py
for m in consensus resolve clean place ground
do
  python latency.py "$m"
done
python pack.py
python local.py
for i in 0 1 2 3
do
  python transfer.py "$i"
done
python transfer.py collect
```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index allows generation without either annotation archive. [Fit](fit.py) uses grouped COCO train captions and the largest non-crowd mask per category covering at least 0.1% of its image. Stored areas use the square root of the area fraction quantized to a byte. It retains terms appearing in at least eight images. No neural representation is used. [The index](corpus.npz?raw=true) contains training IDs, class areas and word counts.

[Sample](sample.py) uses seed 8370219. [Data](data.py) checks hashes for [Flickr8k](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). The broad set uses 24 captions from distinct Flickr8k test images, 24 complex prompts and 48 COCO validation captions. We exclude prior registered captions through Consensus, high word-set overlap with those tests, prior COCO image IDs and duplicates of COCO train captions. The sampler screens potentially sensitive terms before rendering and excludes Flickr image names from Context, Figure, Enact and Consensus. Filtering can skew difficulty. No attempt was made to deduplicate photographs across datasets by visual content. Use the committed prompts if upstream data change.

A disjoint 48-image COCO diagnostic matches at least two named categories against non-crowd masks larger than 0.3% of the frame. The first 24 have no person match and the next 24 do. The rule caps any one class pair at four per group. Ten prompts have just one retained instance per requested class. We compare the largest box of each category with the highest-confidence detection. This can penalize a reasonable image with different framing or instance choices. No validation boxes enter the renderer. Benchmark exposure of the reference and judges is unknown.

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
python probe.py
python isolate.py render
gpu/bin/python isolate.py detect
python isolate.py report
python lab.py render
python lab.py build
python view.py
python review.py
python review.py --report
python quality.py
python quality.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds and per-variant invariants. Clean must keep Consensus's proposals, nominal placement and donors. Ground must do the same for Place. Place must retain Resolve's subjects. Images with no applicable operation must exactly match their corresponding controls.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 35 broad cases and the two annotated classes for the 48 pairs. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Stratification uses the two equal halves except for broad detection. These are descriptive percentile intervals without multiple-comparison adjustment.

## Learning the three operations

[Align](align.py) uses [LVIS v1 training annotations](https://www.lvisdataset.org/) fetched by [this script](fetch_lvis.py) and COCO train2017. The training step holds both annotation sets in RAM. Use a machine with substantial memory for the refit. Precomputed files are sufficient for drawing. Only object masks with both box dimensions at least three pixels enter matching. COCO crowds are excluded. Each LVIS instance competes with annotations from the same photograph whose box intersection covers at least 45% of the larger box area. Rasterize polygons into a common 48 × 48 frame and retain the largest mask IoU at or above 0.65. Require at least six matches to one class and a share of at least 55% over all eligible training instances of that LVIS class. Hold out image IDs divisible by five. The renderer uses only the winning target name. Held-out counts in [links.json](links.json) are diagnostic.

[Resolve](ground.py) blocks an added category if an explicit region already maps to it. It also suppresses additions for bounded descriptions, including an explicit leading one or two, an empty scene, or a named host with a relational phrase. This second rule is hand-written. The [proposal transfer study](transfer.py) runs the caption model on all 25,014 COCO validation captions after the main comparison. For each suppressed proposal compare the predicted count before and after suppression to non-crowd masks above 0.3% of the original photograph. Both counts use the same learned region mapping. Count explicit mentions plus the proposed extra instance before rendering. Resample image IDs to retain multiple captions per image. This diagnostic overlaps with the benchmark source pool. It cannot distinguish every extra object relevant to the text from objects merely present in the photograph.

[Ownership](ownership.py) projects neighboring annotations into 192 × 192 source coordinates. It discards large enclosing neighbors and overlaps smaller than 1.2% of the target's convex hull. Require at least 2.5% aggregate hull coverage and 0.68 agreement between the target annotation and stored mask. [Mend](mend.py) uses a dilated hole and normalized Gaussian interpolation across three scales, adding fine residuals sampled from the retained surface. It leaves inputs with too little visible material alone. [Isolate](isolate.py) checks all 184 qualifying crops at 660 pixels on a 1024 gray background before and after repair. Count a neighboring class only if it appears in the removal annotations and differs from the target class. Uncertainty intervals resample source photographs. Detections can rely on surrounding objects and COCO photos may be familiar to the detector.

[Host fitting](hostfit.py) uses differently sized COCO pairs with at least 55% of the smaller box inside the larger box. The occupancy rate is the number of qualifying pairs divided by the host frequency. It can exceed one. Classes with rate at least 0.5 are candidate hosts. This is a proxy for support. The renderer uses pair medians with a host-only fallback. It constrains size and location, orders the host first and distributes multiple guests on a grid. Two repeated objects with an explicit count or side-by-side phrase get distinct centers. Scenes with articulated people or an already bound direction skip this layout pass.

## Reading the diagnostics

[Focus](focus.py) defines 16 count pairs and 16 support pairs, with two seeds per scenario. The first eight count cases were deliberately selected for category overlap. Each seed is shared across the pair. Empty host wording repeats across multiple guests. Caption retrieval ranks on this set would therefore be misleading. [Probe](probe.py) instead compares correct versus swapped caption similarity sums, with half credit for near ties. The detector uses its standard postprocessed boxes and a confidence threshold of 0.5. A count pair passes with exactly one and exactly two detections of the target category. A support pair requires the host in both, the guest absent in the first and present in the second. The stricter test also requires the center of the highest-scoring guest box inside the highest-scoring host box. Other objects may be present. This does not establish emptiness or physical contact. Scenario bootstraps keep both captions and seeds together. The small, deliberately selected samples and repeated hosts limit generalization.

[Review](review.py) uses the eight overlapping vocabulary scenarios and eight sampled support scenarios with seed B. It independently shuffles method columns on each row. [Ratings](ratings.txt) use B, L, R and N for both images satisfactory, left only, right only or neither. For counts the assistant judged recognizable instances of the requested category. For supports it looked for a visibly empty host and for the guest on or in the host. [Quality](quality.py) separately samples eight cases per broad half and eight two-category cases, all with seed B. [Grades](grades.txt) are C for coherent main subjects, F for recognizable but fragmented or disconnected subjects and M for absent or unrecognizable main subjects. These are exploratory assistant judgments at thumbnail resolution. Style can reveal the renderer. There was no independent human panel.

[Lab](lab.py) renders four combinations of host repair and guest visibility from one fixed program for each occupied support case and seed. These edits hold source selection fixed. Independent empty captions in the benchmark can change the chosen sources. The viewer embeds 408 px previews and credits. The unedited PNG must match the main run before export.

[Local reuse](local.py) counts non-overlapping 12 × 12 windows with at least 85% mask coverage and luminance standard deviation at least five before placement. It compares luminance to both registered donors, using the unmodified registration as the reference for repaired inputs. Changing registration can lower correlations independently of novelty. [Repeat](repeat.py) checks exact hashes and 32 × 32 RGB RMSE below 0.05 on [0,1] within each method. Recomputing that diagnostic requires the original PNGs. The release stores hashes, plans, scores and previews in place of all full-size images.
