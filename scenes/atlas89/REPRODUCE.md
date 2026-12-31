# Reproducing Atlas

Use Python 3.10 on Linux. All commands assume a full branch checkout starting in `scenes/atlas89`. The renderer uses NumPy, OpenCV and the standard library. Pillow and Playwright are for review and gallery generation. Use a disposable checkout for reruns because some scripts overwrite measurements.

## Validate the release

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
bash checks.sh
source env.sh
python binding.py --report
```

[Assets](assets.sh) rejoins the four foreground and five patch archive parts and verifies [frozen inputs](frozen.txt). [Checks](checks.sh) extract [logs](logs.zip?raw=true), regenerate the main tables and bootstrap intervals, replay 14 kit programs, exchange a core between programs, restore it, toggle a layer twice and verify 168 sampled renders from text. PNG hashes can vary across native library builds.

The raw archive contains plans, timings, hashes, classifier outputs and detector boxes. It excludes the complete PNG collection. The supplementary scores, hashes, [confirmation plans](confirm_logs.zip?raw=true) and [modifier assignments](binding_rows.json) are separate files. The reference JSONL inside confirm_logs.zip belongs to the confirmation run. Extract it into a separate directory. All galleries display reduced previews of the actual benchmark PNGs.

## Refit and regenerate

The refit regenerates all the archives and uses only CPU code. The training inputs are public annotations and 2,986 previously credited photographs. [Environment setup](env.sh) extracts the two source manifests from [Vista](../vista65/kit.zip?raw=true). [Fetch](fetch.py), [panoptic](panoptic.py) and [data](data.py) verify archive hashes. [Photos](photos.py) checks each file against its SHA-256 digest and confirms its COCO train ID. A failed download can be retried by rerunning the same script. The released banks allow offline use if individual upstream photos become unavailable.

```bash
source env.sh
python fetch.py
python panoptic.py
python data.py
python photos.py
python learn.py
python point.py
python fit.py
python space.py
python extract.py
python plates.py
python shape_bank.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python smoke.py
bash benchmark.sh
python verify_all.py
for m in infill lexical shuffled atlas route hybrid visual
do
  python latency.py "$m"
done
```

The [benchmark](benchmark.sh) runs seven CPU workers for throughput. [Verify](verify_all.py) checks every main render against the released hashes before replacing the logs. [Timing](latency.py) is separate, sequential, single-worker, with one warmup and PNG writes. It pairs every fourth broad prompt at seed A with the equivalent synchronized SANA-Sprint request. SANA's first call is included. Timing was collected during the larger experiment, so host contention may affect the results. Libraries, weight loading, scoring, storage, downloads and idle time are excluded from the price extrapolation.

## Training without object labels

[Learn](learn.py) reads five-caption bundles and public training photographs. The source inventory is inherited from earlier experiments and its selection can bias results. The new fitter excludes photos by caption filter and a deterministic SHA-256 partition. It sees neither object classes nor segment masks. The separate [Infill path](../infill88/REPRODUCE.md) retains both. Route and Hybrid have access to the Infill parser.

Each accepted 192 × 192 WebP is partitioned into 144 cells. A 21-dimensional descriptor uses Lab means and standard deviations, six unsigned edge orientation bins, and local averages of color and orientation. A seeded sample of 42,000 standardized descriptors undergoes 12 rounds of Lloyd clustering into 384 groups. Nearest centers encode the whole bank. For each normalized term seen in at least three photos, the fitter counts visual clusters across the captioned images. It takes square roots of patch counts and caption counts to limit repeated evidence. The log density ratio uses a prior of 12 images at the marginal cluster frequencies, clipping and a support-dependent shrinkage factor. This is a table of associations. Correlated scenery, clothing and co-occurring objects can receive the same high score.

[Point](point.py) opens panoptic labels after fitting. It evaluates withheld photos with at least one usable caption word for global matching. Cosine similarity is not used here. The test scores each caption bundle against each image using the mean visual-word association dotted with the centered square-root cluster histogram. Joint pair matching compares the sum for the true assignment with the sum for the reverse. Pairs share images, so their outcomes are dependent.

For localization, the labels of each available panoptic category in a withheld image are merged. The query averages in-vocabulary parts of its name after removing generic suffixes. The score of a cell comes only from its assigned visual cluster. A positive cell has at least 50% overlap with the category and a negative cell at most 5%. Each example requires three of each. AUC compares all positive-negative cell pairs and assigns ties half credit. The second statistic averages mask coverage at all tied maxima. Intervals resample photographs 5,000 times. The control permutes the cluster axis with one fixed seed. [Explorer](explore.py) uses 12 evenly spaced single-word cases per group. Its interactive values are quantized for compactness.

## Generation

[Atlas](atlas.py) sorts unique normalized words, looks up document frequency weights and adds the corresponding cluster score fields. It ranks photos and crop offsets using summed-area tables, caption overlap, visual compatibility normalized across candidates, position and a color penalty at existing overlaps. The first crop can favor the best word match. Subsequent strips reward still-uncovered terms. A seeded Gumbel perturbation selects among candidates. Five distinct crops supply a central window, two side strips and two horizontal strips. A minimum-cost cut and soft transition join neighboring crops. The 192-pixel composite is enlarged and receives the shared print treatment. The output canvas is 1024 × 1024. Actual spatial detail is lower.

[Trial](trial.py) includes two controls with one source of textual evidence removed. Lexical still uses colors to match seams. Visual uses the learned word associations, including IDF weighting, with direct donor-caption matches removed. The shuffled arm permutes visual cluster scores but keeps lexical evidence and seam costs. Route applies Infill whenever at least one parser target has a named word and Atlas otherwise. Hybrid uses the same fallback and mixes 36% lightly blurred Atlas texture into the background of recognized scenes. Hybrid can reuse a donor across the two paths. None of the systems uses a neural judge to choose a sample.

## Prompts

[Sampling](sample.py) uses seed 8971745 and excludes previously registered text through Infill, exact COCO train captions, registered COCO image IDs, selected Flickr IDs, high word-set overlap against earlier tests and sensitive terms. The selection can bias results. Cross-dataset pixel duplicates and training exposure of the neural models are unknown. The main test contains 48 [Flickr8k test](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and 48 COCO validation captions. The earlier complex validation pool was running out of eligible prompts. Scores from previous rounds use different candidate sets.

[Natural](natural.json) combines 16 previously tested and 16 new COCO person–object pairs. [Focus](focus.json) selects a further 16 Flickr8k and 16 COCO captions without a dictionary noun. These prompts can still have inferred foregrounds. After freezing the generator the supplemental sample uses seed 8900114 to draw 24 [color](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/color_val.txt) and 24 [texture](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/texture_val.txt) validation prompts, excluding the primary tests. Some texture prompts are intentionally unusual. The supplement tests five CPU methods and SANA-Sprint.

## SANA-Sprint and scoring

Use a separate GPU environment with CUDA 12.4 compatible drivers, approximately 45 GB of disk and the system packages libatomic1, fonts-dejavu-core and chromium-headless-shell. The [one-step BF16 reference](../motif/reference.py) uses the [pinned SANA-Sprint checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96). Identical integer seeds identify matched trials. The systems consume randomness differently.

```bash
source env.sh
python -m pip install pillow==12.3.0 playwright==1.66.1
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
bash ../motif/fresh.sh
bash refs.sh
bash extra.sh
bash score.sh
python pair.py
python metadata.py
python results.py
python compare.py
python position.py
python repeat.py
python novelty.py
bash supplement.sh
python quality.py
python quality.py --report
python pack.py
python coverage.py
python explore.py
python view.py
bash bind.sh
gpu/bin/python binding.py
python changes.py
```

[Manifest](manifest.py) checks seed and program invariants, source separation, image sizes and hashes. [Judge](judge.py) uses OpenAI ViT-B/32 via OpenCLIP for caption ranks, a LAION linear aesthetic proxy, and Faster R-CNN ResNet-50 FPN V2 at confidence .5 for detection. The score rows include each image hash. Keep a copy of the original archives before rerunning measurements.

[Results](results.py) use 10,000 percentile bootstrap replicates with matched prompt IDs and both seeds together. Broad and confirmation retrieval stratify by the two equal halves. Two-category results stratify by previous versus new. Broad detection resamples eligible prompts. Confidence intervals are descriptive and unadjusted for multiple comparisons. [Geometry](pair.py) compares absolute horizontal and signed vertical center displacement in units of the larger object's longest side. Tolerances are .35 for either displacement and a factor of two for size ratio. [Absolute box IoU](position.py) uses the largest non-crowd validation box and scores misses as zero. Alternative valid layouts may score poorly.

[Review sheets](quality.zip?raw=true) use a fixed per-row shuffle, second seed, eight random examples from each half of the broad test and eight from Focus. [Grades](grades.txt) record my thumbnail judgments of a coherent main subject (C), a recognizable but fragmented subject (F), or a missing or unrecognizable subject (M). Style and similarities can reveal the method. Prompt correctness was judged separately by the automated tests. Reuse the recorded grades only with the archived outputs. [Coverage](coverage.py) groups requests by explicit dictionary matches, independent of the eventual classifications. The association can be confounded by prompt difficulty and source.

[Novelty](novelty.py) compares 32 × 32 RGB RMSE on [0,1] to all 2,986 registered photos and their flips. [Repeat](repeat.py) checks pairs within each method. To quantify local reuse, map the raw photograph back to its sampled rectangle and keep 16 × 16 patches belonging to one hard ownership region with luminance standard deviation of at least five in both images. For Atlas, Lexical and Visual this covers all five tiles. For Infill it covers anchor interiors only. They use different denominators. Both tests can miss transformed copies. No equivalent source-based audit was possible against SANA-Sprint's training data.

## Exploratory modifier intervention

[Bind](bind.py) filters the 48 supplemental prompts to 36 simple two-phrase templates with different first modifiers and different noun phrases. It exchanges modifiers and retains both seeds. Original outputs are reused where possible and all reversed prompts are regenerated. An additional Partition diagnostic renders an independent Atlas program per phrase, crops the central half of each, and joins them in two panels before printing. It was devised after seeing the main results. This is a diagnostic of order sensitivity on previously seen examples. It is excluded from the main comparison and latency table.

[Assignment](binding.py) computes a two-by-two CLIP cosine matrix for each pair and counts a win when the correct diagonal sum exceeds the reverse sum. Ties within .000001 receive half credit. The bootstrap resamples prompts with the two seeds together. A win can reflect another change in appearance. It does not prove that the desired color or material landed on each object. [Examples](changes.py) show the first seed for eight evenly spaced trials with credits in [changes.json](changes.json).
