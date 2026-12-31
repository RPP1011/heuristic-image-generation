# Reproducing Tableau

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/tableau78`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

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
python triads.py
python smoke.py
bash benchmark.sh
python verify_all.py
for m in joint labels caption consensus tableau medoid
do
  python latency.py "$m"
done
python pack.py
python local.py
python touch.py
```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index permits generation without the COCO archive. [Fit](fit.py) only reads train records. It skips crowds, tiny boxes and masks below 0.15% of image area and retains up to ten objects per multi-object image by box area. Coordinates use the longer image edge as one unit. [Scene data](scenes.npz?raw=true) contains byte-quantized geometry, IDs, class labels and an inverted index of tokens in at least 18 images. It includes neither pixels nor full caption strings.

[Sample](sample.py) uses seed 7819943. [Data](data.py) checks hashes for [DrawBench](https://huggingface.co/datasets/sayakpaul/drawbench/tree/9a5650ef674fce263b4217a2a523c4f64abc1ef8) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). Fewer than 48 eligible DrawBench prompts remained, so the broad set uses 24 from each and 48 COCO validation captions. Sampling excludes previously registered captions through Weave, high word-set overlap with those tests, previous image IDs and exact training captions. Historical filtering can skew difficulty. Retain the published lists if upstream data change.

A disjoint 48-image COCO diagnostic matches at least two named categories against non-crowd masks larger than 0.3% of the frame. The first 24 have no person match and the next 24 do. The rule caps any one class pair at four per group. Six prompts have just one retained instance per requested class. We compare the largest box of each category with the highest-confidence detection. This can penalize a reasonable image with different framing or instance choices. No validation boxes enter the renderer. Benchmark exposure of the reference and judges is unknown.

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
python view.py
python review.py
python review.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds, fixed object choices, donor identities, fusion parameters and backgrounds. The original five CPU runs were underway when the separate three-object diagnostic motivated adding Medoid. Editing the running batch script interrupted the wrapper after rendering. The reference was already complete. All six methods were scored together after finishing Medoid. A fresh run of the final batch script reproduced every CPU hash. The positional test below motivated Medoid before image scoring, so treat it as exploratory.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 37 broad cases and the two annotated classes for the 48 pairs. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures. [Measure](measure.py) also reports nominal planned geometry where each requested name occurs exactly once. Its visibility measure is a mask projection at 160 pixels. It approximates the paint order and ignores the extra hand pass.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Stratification uses the two equal halves except for broad detection. These are descriptive percentile intervals without multiple-comparison adjustment.
- [Three-object diagnostic](triads.py) uses COCO validation images outside both current prompt sets. Older evaluation images may occur. It takes the largest boxes for three distinct prominent labels with mask area at least 0.5%, plus the first caption by ID. True class identities are supplied. The shuffled control rotates captions by one image in sorted ID order. It measures all three pair vectors with one common horizontal reflection per scene, taking mean absolute component error. Medoid minimizes summed error to the top seven neighbors, or all if fewer. The table uses only exact triples retrieved. Confidence intervals resample images 10,000 times. Raw rows are in the logs.
- [Review](review.py) uses seed 783201 to pick eight second-seed previews per stratum and shuffle methods separately in every row. M means missing or unrecognizable main content, F means recognizable but visibly broken or disconnected, and C means visually coherent at thumbnail size. Compliance with every detail is a separate question. The report tabulates one assistant's [ratings](ratings.txt). Styles can reveal the reference. This is a diagnostic with no independent human raters.
- [Contact](touch.py) measures the closest wrist or ankle to any visible-canvas pixel in the specified prop's mask, divided by nominal actor extent. Near means at most 5%. It considers either side and any eligible actor before occlusion. This exploratory subset was chosen after seeing previews. Nearness alone cannot establish a plausible grasp.
- [Local analysis](local.py) compares non-overlapping 12 × 12 windows before placement. Coverage must be at least 85% and luminance standard deviation at least five. The score is the maximum centered correlation to either registered source at the same position. [Repetition](repeat.py) measures within-method file hashes and 32 × 32 RGB near duplicates below 0.05 RMSE on [0,1]. [Difficulty](difficulty.py) examines prompt-level failures and hypothetical selection in hindsight. None of these audits influences image generation.
