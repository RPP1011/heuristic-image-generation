# Reproducing Stage

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/stage84`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

## Check the published run

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

The script verifies frozen inputs, extracts [raw scores and plans](logs.zip?raw=true), reproduces the main tables and intervals, replays all eight portable examples, tests placement, texture, horizon and scenery edits and checks PNG hashes for 120 individual renders. To repeat the main CPU benchmark and auxiliary checks, run the following sequence. Different native builds can change byte hashes.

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
python focus.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python smoke.py
bash benchmark.sh
python verify_all.py
for m in ground shuffled backdrop layout stage
do
  python latency.py "$m"
done
python pack.py
python local.py
python context_test.py
```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function and Stage background renderer. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index allows generation without either annotation archive. [Fit](fit.py) uses grouped COCO train captions and the largest non-crowd mask per category covering at least 0.1% of its image. Stored areas use the square root of the area fraction quantized to a byte. It retains terms appearing in at least eight images. No neural representation is used. [The index](corpus.npz?raw=true) contains training IDs, class areas and word counts.

[Sample](sample.py) uses seed 8483561. [Data](data.py) checks hashes for [Flickr8k](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). The broad set uses 24 captions from distinct Flickr8k test images, 24 complex prompts and 48 COCO validation captions. We exclude prior registered captions through Ground, high word-set overlap with those tests, prior COCO image IDs and duplicates of COCO train captions. The sampler screens potentially sensitive terms before rendering and excludes Flickr image names from Context, Figure, Enact, Consensus and Ground. Filtering can skew difficulty. No attempt was made to deduplicate photographs across datasets by visual content. Use the committed prompts if upstream data change.

A 48-image COCO diagnostic disjoint from the broad set matches at least two named categories against non-crowd masks larger than 0.3% of the frame. The first 24 have no person match and the next 24 do. The rule caps any one class pair at four per group. All captions are new. The sampler takes unused validation IDs first. Sixteen of the 48 image IDs appeared in earlier rounds with other captions. These cases are marked with `prior_image`. Thirteen prompts have just one retained instance per requested class. We compare the largest box of each category with the highest-confidence detection. This can penalize a reasonable image with different framing or instance choices. No validation boxes enter the renderer. Benchmark exposure of the reference and judges is unknown.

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
python locked.py render
(
  cd locked
  cp ../aesthetic.pth .
  ../gpu/bin/python ../judge.py clip focus
  ../gpu/bin/python ../judge.py detect focus
  cp focus_boxes.json ../fixed_boxes.json
  cp focus_scores.json ../fixed_scores.json
)
python locked.py report
python lab.py
bash split.sh
python panel.py
python view.py
python review.py
python review.py --report
python quality.py
python quality.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds and per-variant invariants. Each arm must keep Ground's foreground classes, donors and fusion settings. Scenery plans must have four distinct sources that do not supply the foreground. Backdrop, Layout and Stage must agree on the four, and Stage and Layout must have identical foreground plans. Layout must reproduce Backdrop whenever placement is skipped.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 37 broad cases and the two annotated classes for the 48 pairs. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Stratification uses the two equal halves except for broad detection. These are descriptive percentile intervals without multiple-comparison adjustment.

## How the scenery is learned

Stage retains Ground's three fixed tables for object names, ownership masks and supports. To refit those tables see [Ground](../ground83/REPRODUCE.md). The current refit starts with these tables and the earlier foreground assets. [Photos](photos.py) verifies hashes against the two attribution lists from [Vista](../vista65/kit.zip?raw=true) and checks COCO train membership. [Panoptic](panoptic.py) verifies the annotation archive. These downloads are needed only for refitting and the held-out material diagnostic. The processed bank is in [plates.zip](plates.zip?raw=true) with its [index](plates.json).

[Plates](plates.py) removes unlabeled regions and all instance classes. It erodes the remaining mask by four pixels and keeps 160 × 160 cells with essentially complete coverage. Rejected pixels are zeroed before WebP compression. The masks still depend on annotation quality. We keep scenes with at least 42% coverage, rank for coverage, material diversity and rarity, and save the best 1,350 of 1,536 eligible sources from 2,986 registered photos. Each record stores visible material areas, caption word frequencies, a horizontal split that best separates the materials above and below it, and up to six large removed objects with category, center x, bottom y, extent and area. The split approximates a horizon even indoors.

[Selection](select84.py) combines caption matches, the size of objects in matching categories, material coverage and source quality. The category and word statistics come from training examples. The cue dictionary and coefficients are hand specified. We perturb rankings with Gumbel noise from the request seed, then reward material overlap with earlier selections. Shuffled retains the ranking procedure but uses a fixed random permutation of the source records. [Atmosphere](atmosphere.py) warps the four observations to a shared split, extrapolates missing colors from the closest labeled pixel, and downweights extrapolated regions. Color varies smoothly across the blend. Detail favors one source at a time. The blend runs at 240 × 240 before upsampling. Layout moves and scales the existing group toward matching object locations when no relation or support placement takes precedence. Stage adds soft shadows and global color and brightness adjustments. The relative placement of two objects in a group remains largely unchanged by design.

## Diagnostics

- [Settings](locked.py) uses [32 authored pairs](focus.py), each with two common seeds. The assignment test sums both own-caption cosine margins against the other caption and awards half credit within 0.000001 of zero. The strict test requires each margin to be positive and the subject detected in each image. Bootstrap groups contain both seeds and both captions. The fixed version starts with the first Backdrop plan, asserts that only the text and background records change before rendering, and checks the first image against the benchmark hash. The renderer can still composite antialiased edges differently. The [lab](lab.py) verifies the selected sources and regenerated blend statistics. Thumbnails are compressed previews.
- [Material overlap](context_test.py) estimates a distribution by weighting normalized source label areas by average color weights. It sums the minimum of estimated and annotated fractions per material. This checks selection against withheld labels. It cannot validate the spatial arrangement or final rendered pixels. The separate local test measures correlations against the four warped and filled inputs in nonoverlapping 16 × 16 luminance windows with standard deviation at least five before grading or drawing subjects.
- [Blending](split.py) reruns the same broad prompts after inspecting the benchmark results. Each alternative uses the Backdrop plan, before group placement and grading. Solo uses the first filled source. Anchor smoothly reverts to the original blend near gaps in that source. Wash applies a Gaussian blur with sigma seven to the blend. The unmodified render is hash checked on every twelfth prompt for both seeds. See [hashes](split_hashes.json) and [raw scores](split_scores.json). These interventions are exploratory.
- [Setting review](review.py) shuffles methods and sides separately for 16 second-seed pairs. In [ratings.txt](ratings.txt) L and R indicate which image better matches the first caption and ? marks ambiguity. [Quality](quality.py) separately samples eight cases per broad half and eight two-category cases, all with seed B. In [grades.txt](grades.txt) C marks coherent main subjects, F recognizable but fragmented or disconnected subjects, and M missing or unrecognizable main subjects. These are assistant judgments of shuffled thumbnails. Style can reveal the renderer. No independent human panel participated.

[Local reuse](local.py) counts non-overlapping 12 × 12 windows with at least 85% mask coverage and luminance standard deviation at least five before placement. It compares luminance to both registered donors, using the unmodified registration as the reference for repaired inputs. Changing registration can lower correlations independently of novelty. [Repeat](repeat.py) checks exact hashes and 32 × 32 RGB RMSE below 0.05 on [0,1] within each method. Recomputing that diagnostic requires the original PNGs. The release stores hashes, plans, scores and previews in place of all full-size images.
