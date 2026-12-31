# Reproducing Pigment

Use Python 3.10 on Linux. Start in `scenes/pigment90` in a branch checkout containing the other experiments. Use a disposable checkout for new measurements. Scripts can overwrite existing results. The renderer uses the standard library, NumPy and OpenCV. Scoring and the SANA-Sprint baseline run separately.

## Test without a GPU or downloads

After installing the two dependencies, no network access is needed for these checks.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
bash checks.sh
```

[Assets](assets.sh) joins the four parts of the foreground archive and verifies [frozen files](frozen.txt). [Checks](checks.sh) extracts [main logs](logs.zip?raw=true) and [color test logs](confirm_logs.zip?raw=true) and regenerates the summary tables from the recorded measurements. It tests 16 bundled programs under five appearance treatments, a browser export, placement and layer visibility and 144 sampled text-to-image renders. Native library differences can affect PNG hashes. The archives contain programs, detector outputs, scores and hashes. To get full resolution images beyond the kit, regenerate them with the commands below. The galleries use reduced previews.

## Rebuild the CPU model

The refit regenerates the model archives and uses only CPU code. The training inputs are public annotations and 2,986 previously credited photographs. [Environment setup](env.sh) extracts the two source manifests from [Vista](../vista65/kit.zip?raw=true). [Fetch](fetch.py), [panoptic](panoptic.py) and [data](data.py) verify archive hashes. [Photos](photos.py) checks each file against its SHA-256 digest and confirms its COCO train ID. A failed download can be retried by rerunning the same script. The released banks allow offline use if individual upstream photos become unavailable.

```bash
source env.sh
python fetch.py
python panoptic.py
python data.py
python photos.py
python pigments.py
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
for m in infill neutral fixed pigment reverse relief
do
  python latency.py "$m"
done
```

The [benchmark](benchmark.sh) runs six CPU workers for throughput. [Verify](verify_all.py) checks every main render against the released hashes before replacing the logs. [Timing](latency.py) is separate, sequential, single-worker, with one warmup and PNG writes. It pairs every fourth broad prompt at seed A with the equivalent synchronized SANA-Sprint request. SANA's first call is included. Timing was collected during the larger experiment, so host contention may affect the results. Libraries, weight loading, scoring, storage, downloads and idle time are excluded from the price extrapolation.

## What the fitting and rendering programs do

The [underlying scene generator](../infill88/REPRODUCE.md) uses caption counts, 80 annotated COCO classes, foreground masks, co-occurrence, example layouts, photographic components, estimated shape completions and background plates. It is limited by the available objects, source crops and resolution. A 1024 × 1024 canvas can contain much less detail. Infill is the previous baseline.

[Fit appearance](pigments.py) filters the 2,986 credited images by training captions, leaving 2,933. It uses hand-specified lists of 15 hue terms and 11 materials with aliases. It sees caption bundles and all pixels of a resized photograph. The color estimates use no class masks or hue-specific target RGB values. The choice to favor chromatic or gray pixels for particular words is a prior. The initial averaging rule yielded grays. I revised it using training palettes before freezing the experiment.

For each word, weight each photo by its number of referring captions raised to 1.35. Subtract the marginal distribution from the weighted Lab histogram, keep the positive part, discount common bins and select a neighborhood among the top 32 bins with a Gaussian kernel. Its weighted average supplies a color. The material operator also uses five luminance percentiles and four bands of contrast, with four pseudo-observations at the corpus mean. [Learned parameters](pigments.json) include support and the IDs of up to five high-weight photos. A word like gold can pick up the background. Rubber has only two images.

[Scope](scope.py) separates leading modifiers from two short noun phrases or binds nearby modifiers to recognized nouns in general captions. The two phrases share a single canvas. An unknown noun can inherit a category from the caption prior. The renderer can therefore invent a subject or drop a requested one. The stripped text and seed determine retrieval, placement, foreground completion and the backdrop. [Surface](surface.py) applies hue around the local mean, preserving some original chroma and shading. Material effects mix percentile remapping and four interpolated noise fields. These operations model visual statistics, with no guarantee of physically correct materials.

Neutral disables both operations. Fixed uses 12 manually chosen colors with the same transfer function and omits materials. Pigment applies the fitted palette. Reverse reverses the list of modifier groups across mentions, which can do nothing with a single mention. Relief additionally simplifies detail, emphasizes contours and shades from a distance transform. [Manifest](manifest.py) checks equality of non-appearance fields across these five variants and across the controlled edits. Infill has its own parsing and retrieval path. No neural score guides generation or seed selection.

## Prompt sampling

[Sampling](sample.py) uses seed 9024863 and checks registered prompts through Atlas, exact COCO training captions, selected image IDs, high word-set overlap with prior prompts and sensitive terms. The [broad test](holdout.json) has 48 [Flickr8k test](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and 48 COCO validation captions. Filtering changes the distribution. Cross-dataset duplicates and exposure of neural models to the evaluation material are unknown. Candidate pools differ across experiments.

[Natural](natural.json) retains the last 16 person–object captions from Atlas and adds 16 new ones. [Focus](focus.json) draws 16 [color](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/color_val.txt) and 16 [texture](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/texture_val.txt) validation captions from T2I-CompBench. A regular expression selects two phrases and exchanges their initial modifiers. It sometimes accepts awkward cases. For instance, a modifier can itself be part of a multiword expression. Both versions share two seeds.

After freezing the generator, [the controlled set](confirm.json) uses seed 903401 to sample 24 distinct noun pairs from supported categories. For each, a shuffle of five colors supplies two different starting colors and a third color as the replacement. The three variants are the original, changing the first color and exchanging the two colors. They share the two seeds. The template and restricted vocabulary make this substantially easier than open text. Both generators receive only the text and integer seed at inference.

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
python -m zipfile -c confirm_logs.zip confirm_{infill,neutral,fixed,pigment,reverse,relief,scores,hashes,boxes,instances}.json extra/reference.jsonl
python editaudit.py
python manual.py
python manual.py --report
python quality.py
python quality.py --report
python pack.py
python edits.py
python studio.py
python view.py
bash luma.sh
```

[Manifest](manifest.py) checks seed and program invariants, image sizes and hashes. [Judge](judge.py) uses OpenAI ViT-B/32 via OpenCLIP for caption ranks, a LAION linear aesthetic proxy, and Faster R-CNN ResNet-50 FPN V2 at confidence .5 for detection. The score rows include each image hash. Keep a copy of the original archives before rerunning measurements.

[Results](results.py) use 10,000 percentile bootstrap replicates with matched prompt IDs and both seeds together. Broad retrieval stratifies by the two equal halves. Two-category results stratify by previous versus new. Broad detection resamples eligible prompts. Confidence intervals are descriptive and unadjusted for multiple comparisons. [Geometry](pair.py) compares absolute horizontal and signed vertical center displacement in units of the larger object's longest side. Tolerances are .35 for either displacement and a factor of two for size ratio. [Absolute box IoU](position.py) uses the largest non-crowd validation box and scores misses as zero. Alternative valid layouts may score poorly.

## Measuring edits

[Assignment](intervene.py) compares CLIP's sum of similarities for two corresponding images and prompts against the reversed assignment. Ties within 0.000001 receive half credit. In the controlled test this uses the original and the exchange, excluding the one-attribute edit. Wins can arise from other visual changes. Intervals resample pairs with seeds and variants grouped. [Reach](editaudit.py) separates the presence of an active operator from any change relative to Infill, including altered retrieval.

The automated color test uses the central 64% of the highest-confidence box in each dimension. On the OpenCV HSV scale it counts saturation ≥ 76, value ≥ 60 and hue within 26 degrees of each target center. The largest share must reach 12% of the crop. The centers in degrees are 0, 60, 120, 240 and 285. Both class detections and predicted colors have to match. This can miss pale, shaded, teal and violet objects and can include the surrounding scene. Locality uses the original frame's inner boxes. A pass requires a mean absolute pixel change of at least 10 on the first and at most 3 on the second on the 0–255 scale. Missing boxes fail. This favors fixed layouts. It measures where pixels changed and says little about whether the result looks right.

[Color sheets](color_review.zip?raw=true) show shuffled columns of first-seed originals for all 24 controlled pairs. [My grades](color_grades.txt) give Y when both requested categories are recognizable in their requested colors, allowing stylization. [Coherence sheets](quality.zip?raw=true) use a second shuffle, the other seed, eight random examples from each half of the broad test and eight from Focus. [Grades](grades.txt) record a coherent main subject (C), recognizable fragments (F), or missing or unrecognizable subject (M). These are subjective assistant assessments on thumbnails. Styles can reveal identities. Reuse ratings only with the archived outputs.

[Novelty](novelty.py) compares RGB RMSE at 32 × 32 on [0,1] against all registered photos and their flips. [Repeat](repeat.py) checks within each method. A separate audit compares textured 16 × 16 foreground interiors with their known source regions, with luminance standard deviation at least five on both sides. Both audits can miss transformed copies. Source-level comparisons are unavailable for SANA-Sprint.

## Exploratory brightness control

After inspecting the results I tested [luma restoration](luma.py) on the same controlled images. It restores the Neutral image's per-pixel luma using BT.601 coefficients on gamma-coded channels. The color difference vector shrinks just enough to keep every channel in range. The script checks the maximum absolute luma error is below 0.51. This uses two completed renders and is excluded from the frozen comparison and timing. [Repaint logs](repaint.zip?raw=true) preserve output hashes, detector boxes and color calls. The paired bootstrap resamples noun pairs. The 288 category opportunities include repeated seeds and variants, so these are dependent measurements.