# Reproducing Context

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/context79`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

## Check the published run

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

The script verifies frozen inputs, extracts [raw scores and plans](logs.zip?raw=true), reproduces the main tables and intervals, replays all six portable examples, edits one and checks PNG hashes for 96 individual renders. The independent clean rerun of every heuristic image used the following sequence. Different native builds can change byte hashes.

```bash
source env.sh
bash archives.sh
python fetch.py
python data.py
python fit.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python subject.py
python filter.py
python smoke.py
bash benchmark.sh
python verify_all.py
for m in joint shuffled nouns scene context coupled
do
  python latency.py "$m"
done
python pack.py
python local.py
python touch.py
```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index allows generation without the COCO archive. [Fit](fit.py) uses grouped COCO train captions and the largest non-crowd mask per category covering at least 0.1% of its image. Stored areas use the square root of the area fraction quantized to a byte. It retains terms appearing in at least eight images. No neural representation is used. [The index](corpus.npz?raw=true) contains training IDs, class areas and word counts.

[Sample](sample.py) uses seed 7923983. [Data](data.py) checks hashes for [Flickr8k](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). The broad set uses 24 captions from distinct Flickr8k test images, 24 complex prompts and 48 COCO validation captions. We exclude prior registered captions through Tableau, high word-set overlap with those tests, prior COCO image IDs and duplicates of COCO train captions. A prompt screen excluded one ambiguous term before any rendering. Filtering can skew difficulty. No attempt was made to deduplicate photographs across datasets by visual content. Use the committed prompts if upstream data change.

A disjoint 48-image COCO diagnostic matches at least two named categories against non-crowd masks larger than 0.3% of the frame. The first 24 have no person match and the next 24 do. The rule caps any one class pair at four per group. Seven prompts have just one retained instance per requested class. We compare the largest box of each category with the highest-confidence detection. This can penalize a reasonable image with different framing or instance choices. No validation boxes enter the renderer. Benchmark exposure of the reference and judges is unknown.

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
python measure.py
python difficulty.py
python gate.py
python stages.py render
gpu/bin/python stages.py detect
python stages.py report
python people.py
python strip.py
python view.py
python review.py
python review.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds, unchanged foregrounds in the scenery control, identical inferred nouns across the corresponding variants, and fixed donor, color and background choices when testing contact. The extra filter was added after inspecting the proposals and uses only training evidence to choose a route. The main results table excludes this exploratory variant.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 40 broad cases and the two annotated classes for the 48 pairs. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures. [Measure](measure.py) counts how often proposed actors, scenery and classes change, how many additional classes reach the plan and whether both requested categories appear. These are program-level checks.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Stratification uses the two equal halves except for broad detection. These are descriptive percentile intervals without multiple-comparison adjustment.
- [Subject inference](subject.py) uses the first caption by ID for each remaining COCO validation image with at least one non-crowd category covering 0.3% of the frame. These 4,769 cases exclude the current image benchmark. They can include earlier evaluation images. For the intact test, compare explicit category mentions with the same set plus the new proposals against **all** eligible annotated classes. That includes unmentioned objects. The masked test removes the largest named non-person category and recognized aliases, then keeps only captions with at least two remaining content tokens and no explicit match for that category. Ranking excludes people and classes still named. Shuffling shifts every retrieved training index by 47,741 modulo the number of rows. The 95% interval uses 10,000 paired image resamples. [Raw data](subject.zip?raw=true) includes image and caption IDs. The archive contains the data needed by the report command.
- [Guard](gate.py) estimates a word-specific class probability with 12 prior observations at the training prevalence. It measures the fraction of the gap from prevalence to 1 covered by the estimated probability. Every added class must score at least 0.35 for one prompt word. This selects the Nouns branch or keeps Joint for the entire prompt. The test hashes every accepted rerender against Nouns before reusing the matching score. [Filter](filter.py) audits this same gate on intact validation captions. To verify those extras after running checks, use `source env.sh`, `python filter.py --report` and `python gate.py`.
- [Recognition by stage](stages.py) replays Context on all 96 pair images and verifies PNG hashes against the benchmark. For each requested non-person category, it selects the largest planned instance by nominal extent. It puts each source in its own outline with its own aspect ratio. The second source after registration uses the mixed silhouette and aspect ratio. Fusion uses the same geometry. These four stages use 660-pixel nominal extent, centered on gray. Placement uses the final color, lighting, transformation, size and location on gray, including any clipping. The last measurement reuses detection on the full image including shadows, other objects, background and finishing effects. The same detector and threshold score each stage. It may respond differently to isolated objects on gray. Full scenes can contain other instances or stray evidence. The single-instance subset restricts the number of planned layers of that class. To recalculate the table without rendering, run `python stages.py report` after checks. [People](people.py) reads the same archived boxes, separates people from other classes and bootstraps paired prompt differences. [The sheet](strip.py) samples every 18th row in prompt order.
- [Review](review.py) uses seed 799723 to pick eight second-seed previews per stratum and shuffle methods separately in every row. M means missing or unrecognizable main content, F means recognizable but visibly broken or disconnected, and C means visually coherent at thumbnail size. Compliance with every detail is a separate question. The report tabulates one assistant's [ratings](ratings.txt). Styles can reveal the reference. This is a diagnostic with no independent human raters.
- [Contact](touch.py) measures the closest wrist or ankle to any visible-canvas pixel in the specified prop's mask, divided by nominal actor extent. Near means at most 5%. It considers either side and any eligible actor before occlusion. The 12 action prompts were chosen by reading the captions before the preview review. Missing actors or props fail the near test. Nearness alone cannot establish a plausible grasp.
- [Local analysis](local.py) uses Coupled and compares non-overlapping 12 × 12 windows before placement. Coverage must be at least 85% and luminance standard deviation at least five. The score is the maximum centered correlation to either registered source at the same position. [Repetition](repeat.py) measures within-method file hashes and 32 × 32 RGB near duplicates below 0.05 RMSE on [0,1]. [Difficulty](difficulty.py) examines prompt-level failures and hypothetical selection in hindsight. None of these audits influences image generation.
