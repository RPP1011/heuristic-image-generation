# Reproducing Consensus

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/consensus82`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

## Check the published run

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

The script verifies frozen inputs, extracts [raw scores and plans](logs.zip?raw=true), reproduces the main tables and intervals, replays all eight portable examples, tests surface, direction and placement edits and checks PNG hashes for 120 individual renders. To repeat the main CPU benchmark and auxiliary checks, run the following sequence. Different native builds can change byte hashes.

```bash
source env.sh
bash archives.sh
python fetch.py
python data.py
python fit.py
python bodyfit.py
python learn.py
python consensus_fit.py
python focus.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python smoke.py
bash benchmark.sh
python verify_all.py
for m in enact shuffled ranked anchor consensus
do
  python latency.py "$m"
done
python pack.py
python local.py
```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index allows generation without the COCO archive. [Fit](fit.py) uses grouped COCO train captions and the largest non-crowd mask per category covering at least 0.1% of its image. Stored areas use the square root of the area fraction quantized to a byte. It retains terms appearing in at least eight images. No neural representation is used. [The index](corpus.npz?raw=true) contains training IDs, class areas and word counts.

[Sample](sample.py) uses seed 8256113. [Data](data.py) checks hashes for [Flickr8k](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). The broad set uses 24 captions from distinct Flickr8k test images, 24 complex prompts and 48 COCO validation captions. We exclude prior registered captions through Enact, high word-set overlap with those tests, prior COCO image IDs and duplicates of COCO train captions. The sampler screens potentially sensitive terms before rendering and excludes Flickr image names from Context, Figure and Enact. Filtering can skew difficulty. No attempt was made to deduplicate photographs across datasets by visual content. Use the committed prompts if upstream data change.

A disjoint 48-image COCO diagnostic matches at least two named categories against non-crowd masks larger than 0.3% of the frame. The first 24 have no person match and the next 24 do. The rule caps any one class pair at four per group. Four prompts have just one retained instance per requested class. We compare the largest box of each category with the highest-confidence detection. This can penalize a reasonable image with different framing or instance choices. No validation boxes enter the renderer. Benchmark exposure of the reference and judges is unknown.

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
python stages.py render enact
python stages.py render consensus
gpu/bin/python stages.py detect
python stages.py report
python strip.py
for m in enact consensus
do
  for i in 0 1 2
  do
    python omit.py render "$m" "$i"
  done
done
gpu/bin/python omit.py detect
python omit.py report
python absence.py
python source.py render
gpu/bin/python source.py detect
python source.py report
python usage.py
python atlas.py
python view.py
python review.py
python review.py --report
python quality.py
python quality.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds, identical scenery, subject proposals, body layers, object names, tones and nominal placement across CPU variants. It verifies that Anchor keeps the original sources and Consensus uses the Ranked sources and Anchor fusion settings. All scenes without props must reproduce Enact exactly.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 39 broad cases and the two annotated classes for the 48 pairs. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Stratification uses the two equal halves except for broad detection. These are descriptive percentile intervals without multiple-comparison adjustment.

## Reversed captions

[Focus](focus.py) defines 16 left/right and 16 above/below scenarios with two seeds shared by both captions. These are deliberately constructed checks of supported operations. [Counter](counter.py) resamples whole scenarios for intervals. Each scenario contributes two trials.

- A correct image requires both requested classes detected, with the first center more than 4% of canvas width or height on the requested side of the second. A correct trial requires both images to pass. The less strict direction check asks if displacement increases by over 8% between captions. The plan check uses this latter rule on nominal positions and requires one layer of each class.
- Image-text assignment compares the sum of matching similarities with the sum after swapping the captions. Ties within 0.000001 get half credit. This is a separate ranking test.
- [Review](review.py) randomly samples eight scenarios on each axis with seed B. It shuffles columns and independently flips pairs. The assistant saw the first caption and chose left, right or unclear without column labels. [Selections](ratings.txt) give each row from left to right. [Quality](quality.py) samples eight captions from each broad half and the pair set with seed B. [Grades](grades.txt) mark coherent central subjects (C), recognizable but broken or disconnected subjects (F), or missing or unrecognizable subjects (M). Minor attribute mistakes alone need not fail coherence. These exploratory assessments used reduced previews. Style can give away the method. There was no independent human panel.

## Source and stage diagnostics

[Source](source.py) centers each masked training crop on gray with longest side 660 on a 1024 square. The detector uses the maximum confidence for the annotated class. Rank by the non-neural margin within class. Take the top and bottom quarter rounded down with at least one each, then bootstrap the 79 equally weighted class differences. [Usage](usage.py) joins isolated detections to each occurrence of a ranked category across both natural-language sets. It resamples prompt IDs for intervals. For the two-seed overlap statistic use only layers with the same unique class in both plans.

[Stages](stages.py) replays each pair-set image and checks its hash. For each requested non-human class take the largest planned instance and compare the source crops, deformed second surface, merged object, object alone at scene scale and full image. [Strip](strip.py) illustrates a fixed sample. Full-image detections may refer to a different instance. Gray backgrounds, changing scale and extra context all affect the detector. The measurements cannot isolate the visual quality of a single operation.

[Omission](omit.py) is a follow-up prompted by the drop in the finished scenes. Replay the original PNG before removing any layers. Rerender with the largest planned instance removed and again with every instance of its class removed. Keep all other layers and their order fixed, including any figure poses. Compare the highest-confidence detection in the full image with the tight bounds of pixels differing from gray in the placed image. A strict success requires at least 0.5 intersection over union and no detection above the confidence threshold after removing the largest instance. Other legitimate instances can cause a strict failure. Removing a layer also removes its shadow and can uncover other details.

[Local reuse](local.py) measures non-person surfaces across the two natural sets before placement. It compares 12 × 12 windows of at least 85% mask coverage and luminance standard deviation at least five with both registered sources. [Repetition](repeat.py) measures exact file hashes and within-method 32 × 32 RGB near duplicates below 0.05 RMSE on [0,1]. Regenerating this last diagnostic requires the original PNGs. Program traces, hashes, scores and previews are published in place of the full PNG corpus.
