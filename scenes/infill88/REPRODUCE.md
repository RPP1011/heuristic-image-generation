# Reproducing Infill

Use Python 3.10 on Linux. All commands assume a full branch checkout starting in `scenes/infill88`. The renderer uses NumPy, OpenCV and the standard library. Pillow and Playwright are for review and gallery generation. Use a disposable checkout for reruns because some scripts overwrite measurements.

## Validate the release

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
bash checks.sh
```

[Assets](assets.sh) rejoins the four parts of the masked object archive and verifies [frozen inputs](frozen.txt). [Checks](checks.sh) extract [logs](logs.zip?raw=true), regenerate the main tables and bootstrap intervals, replay each of eight kit programs with all six methods, toggle a layer twice to recover a known PNG, move another layer independently and verify 144 sampled renders from text. The [diagnostic](diagnose.py) also runs on the extracted logs. PNG hashes can vary across native library builds.

The raw archive contains plans, timings, hashes, classifier outputs and detector boxes. It excludes the complete PNG collection. The supplementary scores, hashes, [confirmation plans](confirm_logs.zip?raw=true) and [masked recovery trials](recovery.zip?raw=true) are separate files. The reference JSONL inside confirm_logs.zip belongs to the confirmation run. Extract it into a separate directory. All galleries display reduced previews of the actual benchmark PNGs.

## Refit and regenerate

The refit regenerates all the archives and uses only CPU code. The training inputs are public annotations and 2,986 previously credited photographs. [Environment setup](env.sh) extracts the two source manifests from [Vista](../vista65/kit.zip?raw=true). [Fetch](fetch.py), [panoptic](panoptic.py) and [data](data.py) verify archive hashes. [Photos](photos.py) checks each file against its SHA-256 digest and confirms its COCO train ID. A failed download can be retried by rerunning the same script. The released banks allow offline use if individual upstream photos become unavailable.

```bash
source env.sh
python fetch.py
python panoptic.py
python data.py
python photos.py
python fit.py
python space.py
python extract.py
python plates.py
python shape_bank.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python challenge.py
python smoke.py
bash benchmark.sh
python verify_all.py
for m in cutwork close vote infill blend weave
do
  python latency.py "$m"
done
```

The [benchmark](benchmark.sh) runs six CPU workers for throughput. [Verify](verify_all.py) checks every main render against the released hashes before replacing the logs. [Timing](latency.py) is separate, sequential, single-worker, with one warmup and PNG writes. It pairs every fourth broad prompt at seed A with the equivalent synchronized SANA-Sprint request. SANA's first call is included. Timing was collected during the larger experiment, so host contention may affect the results. Libraries, weight loading, scoring, storage, downloads and idle time are excluded from the price extrapolation.

## How the shape prior works

The training and scene assembly steps from [Cutwork](../cutwork87/REPRODUCE.md) still supply the caption statistics, joint source selection, masked foregrounds, separate background plates and layout. Every variant uses identical anchors, placement, print treatment and seeds. [Manifest checks](manifest.py) compare each plan with the baseline and check that neighbors exclude the foreground, backdrop and layout photographs. Different layers can share a neighbor.

[Shape fitting](shape_bank.py) partitions training photo IDs by a deterministic hash. On the training side, it normalizes each eligible annotated foreground rectangle to 32 × 32, thresholds coverage and stores a bit mask plus provenance and shape statistics. The index has 10,915 masks from 2,294 images. At inference the score is approximate visible IoU with penalties for aspect ratio, truncation, fragmentation and small area. It evaluates both horizontal orientations and selects up to seven different photos of the same class.

[Completion](complete.py) considers pixels occupied by omitted annotations inside each bounding box. If a source was clipped by a frame edge and occupied enough of that edge, it also adds a strip 26% of the corresponding extent. These assumptions can invent occlusion where none exists. The exponentially weighted vote accepts coverage at .53, or .26 where a morphological closing supports it. Only additions connected to a visible component survive. The three highest-scoring neighbors provide color normalized to the visible subject. Infill uses a local low-frequency correction toward the nearest visible color. The final common print shader can propagate differences beyond the proposed pixels.

The [masked challenge](challenge.py) uses 463 distinct photographs excluded from the shape index. This split applies to the repair task only. These photos are from the credited training collection used elsewhere by the generator. Each photo contributes one sufficiently large, solid, uncropped instance, capped at seven per class. Before hiding pixels, scale the crop to 154 pixels on the longest side. The solver sees the true class, full rectangle, unoccluded silhouette and color, and a known occlusion mask. Other pixels are zeroed. Three deterministic occlusions hide a strip, an edge or an ellipse. The mirror baseline tries a horizontal flip and falls back to a vertical flip where the horizontal counterpart is hidden.

The primary statistic averages hidden-mask IoU over examples. Color MAE uses the predicted field over every hidden foreground pixel, including misses. The composite averages RGB absolute error on the intersection and charges 255 for false positives and false negatives, divided by the union area. Precision and recall pool pixel counts. Paired intervals use 5,000 photo-level resamples. The [lab](lab.py) samples eight equally spaced cases per mask type and recomputes their predictions and IoUs. The contact sheet selects one mask per row in rotation.

## Prompts

[Sampling](sample.py) uses seed 8821343. The broad test mixes [Flickr8k test](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip), [complex T2I-CompBench validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt) and COCO validation in proportions of 25%, 25% and 50%. It excludes registered previous text through Cutwork, exact COCO training captions, registered COCO image IDs, selected Flickr IDs, high word-set overlap against previous evaluation prompts and sensitive terms. The filters can skew the distribution. There is no cross-dataset pixel deduplication. Training exposure of the reference and judges is unknown.

After the main freeze the original confirmation sampler ran out of eligible complex prompts. [The replacement](confirm_sample.py) uses seed 8895438, 24 Flickr8k and 24 COCO prompts, excluding the main sets. Use `bash extra.sh` for this run. The frozen main sampler still contains its original, unused confirmation branch. [Natural](natural.json) has 16 reused person–object captions from Cutwork and 16 new COCO validation images. Label and noun matching can be ambiguous. [Focus](focus.json) reuses 32 action captions from [Relay](../relay86/focus.json). These diagnostics do not extend the held-out broad set.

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
python diagnose.py
bash supplement.sh
python quality.py
python quality.py --report
python pack.py
python effects.py
python coverage.py
python lab.py
python view.py
```

[Manifest](manifest.py) checks seed and program invariants, source separation, image sizes and hashes. [Judge](judge.py) uses OpenAI ViT-B/32 via OpenCLIP for caption ranks, a LAION linear aesthetic proxy, and Faster R-CNN ResNet-50 FPN V2 at confidence .5 for detection. The score rows include each image hash. Keep a copy of the original archives before rerunning measurements.

[Results](results.py) use 10,000 percentile bootstrap replicates with matched prompt IDs and both seeds together. Broad and confirmation retrieval stratify by the two equal halves. Two-category results stratify by previous versus new. Broad detection resamples eligible prompts. Confidence intervals are descriptive and unadjusted for multiple comparisons. [Geometry](pair.py) compares absolute horizontal and signed vertical center displacement in units of the larger object's longest side. Tolerances are .35 for either displacement and a factor of two for size ratio. [Absolute box IoU](position.py) uses the largest non-crowd validation box and scores misses as zero. Alternative valid layouts may score poorly.

[Review sheets](quality.zip?raw=true) use a fixed per-row shuffle, second seed, eight random examples from each half of the broad test and eight from the new pairs. [Grades](grades.txt) record my thumbnail judgments of a coherent main subject (C), a recognizable but fragmented subject (F), or a missing or unrecognizable subject (M). Style and similarities can reveal the method. Prompt correctness was judged separately by the automated tests. Reuse the recorded grades only with the archived outputs. [Coverage](coverage.py) groups requests by explicit dictionary matches, independent of the eventual classifications. The association can be confounded by prompt difficulty and source.

[Novelty](novelty.py) uses 32 × 32 RGB RMSE on [0,1] against all 2,986 registered photos and their flips. [Repeat](repeat.py) checks output pairs. A separate local check maps original photo pixels back to the exact rendered rectangle. It counts 16 × 16 patches inside one visible mask with luminance standard deviation at least five in both images. This includes only textured anchor interiors, excludes the added region and other donors, and is sensitive to resampling and distortion. A low patch score alone does not establish originality. SANA's training set was unavailable for this comparison.
