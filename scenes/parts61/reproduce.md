# Reproduce Parts

Use [experiment/parts61](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/parts61), Linux, Bash and Python 3.10. Commands run in `scenes/parts61`. Keep the sibling directories. Use a disposable checkout for the complete rerun, which rewrites results.

## Offline

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash checks.sh
python draw.py --case 0 --method intact --out first.png
python draw.py --replay first.json --layer 0 --part 2 --from-part 1 --out second.png
python draw.py --method learned_all --group natural --case 0 --second --out transfer.png
```

The [checks](checks.sh) verify frozen inputs and archive integrity, recompute scores and source-use diagnostics, rerender four cases in each of nine variants and check the portable kit. Exact replay is required locally. Cross-host PNG differences are reported separately because OpenCV dispatch can differ across CPUs. All 36 outputs matched here. The kit reproduced an example byte for byte. A separate local edit changed the chosen object and left the opposite half unchanged.

## Fit

```bash
source env.sh
python cut.py
python fit.py
sha256sum -c frozen.txt
```

[cut.py](cut.py) reads the previously fitted [drawing library](../relief60/README.md). The run regenerated both archives from training data and verified the original hashes. To reproduce that longer preparation, see the [previous instructions](../relief60/reproduce.md). Fitting the parts requires only the archived inputs.

The binary partition has depth two. Each split searches eight fixed line normals and accepts 35% to 65% of the occupied area on either side. Its objective adds local strip occupancy divided by the square root of area and ten times the squared deviation from half area. A part can be disconnected. Its descriptor has six scalars and a 3 × 3 occupancy histogram. Scale normalization is fitted across the entire bank of silhouettes, including those of the transfer categories.

[fit.py](fit.py) uses up to two distinct high-affinity example pairs in each old class and view. It measures both directions. Affinity and reflection come from the earlier pairing procedure, which can use color information. The correspondence scorer itself sees only descriptors derived from masks. The cost target is squared error of normalized brightness after mapping one donor part to one target part. The code clips standardized intensities at three standard deviations. It uses the absolute and squared differences of six scalar features and one histogram distance. It centers the variables within each pair, scales the design columns and fits ridge regression with a 0.025 penalty. [Coefficients](weights.json) are rounded to nine decimal places.

The matching test uses the strongest pair in each additional category, both directions. The 740 categories were excluded from coefficient fitting. They contributed silhouettes to scale normalization and are available to the renderer. This tests generalization of the match rule across category names, not generation of previously unseen object classes. Uniform cost is the exact expectation across permutations. The oracle chooses the lowest error using the hidden drawing. Inference never reads the oracle.

## Render and measure

```bash
source env.sh
python -m pip install pillow==12.3.0 playwright==1.66.1
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash benchmark.sh
bash score.sh
python results.py
python audit.py
python latency.py
bash follow.sh
python compare.py
python seams.py
python sheet.py
python pack.py
python kit.py
python studio.py
python view.py
bash checks.sh
```

Allow space for 4,320 PNGs and the separate GPU evaluation environment. Viewer tests use `chromium-headless-shell`, `libatomic1` and DejaVu fonts. Open the populated offline HTML pages inside the ZIPs. The HTML templates alone contain no records.

* [benchmark.sh](benchmark.sh) launches one CPU process per method. The source pair, reflection, requested colors, camera placement, object settings and sampled target part are held fixed across arms. A first launch exposed an internal mode-name collision in the scrambled arm. It failed before producing images. The corrected arm ran separately, and [manifest.py](manifest.py) verified plan equality and every output digest before scoring. The [timing run](latency.py) interleaves the eight methods serially using the first seed of every fourth broad prompt after a warm-up.
* `intact` keeps the target drawing. `blank` uses the donor's plain pigment on the selected region. `matched` and `learned` insert one part with geometry or learned scores. `wrong` draws a derangement of the geometry assignment, so it need not disagree with the learned rule on every part. `all`, `learned_all` and `scrambled` replace all four regions. [whole.py](whole.py) is a follow-up using the same pair and the same transport rule across the entire occupied mask without internal boundaries.
* Within a region, map the center of a target row's cumulative area to a donor row. Map horizontal positions by rank among the occupied pixels, skipping holes. The system samples the visible cells of the donor's rendered paths. It does not read the original raster photos. A single-region edit keeps neighboring target markings. All-region transfer preserves the target silhouette, aspect ratio and scalar contrast statistics. It does not preserve the target palette, strokes or internal tonal regions.
* [audit.py](audit.py) uses the first object on the red prompt for each controlled noun and both seeds. It checks that unselected cells are identical before shading. It also removes access to the target palette, marks and strokes for the full-transfer methods and requires identical surfaces. A cell counts as changed when the largest absolute channel difference exceeds 12. High-pass cosine uses a mask-normalized blur residual. A low score under a coordinate remapping cannot establish originality.
* [seams.py](seams.py) measures absolute grayscale differences across horizontal and vertical neighbor pairs inside each of the same 96 objects, separating pairs that cross assigned boundaries. It evaluates the same boundary positions even when a method did not use cuts. Reported averages give each layer equal weight.
* [judge.py](../motif/judge.py) and [binding.py](../contrast59/binding.py) use OpenCLIP, a linear LAION aesthetic predictor and Faster R-CNN after rendering. The benchmark reuses [experiment 59's prompts and SANA-Sprint scores](../contrast59/reproduce.md). Pairing preserves both seeds, the two broad source strata or all eight observations per controlled block. The matching test resamples categories. [Intervals](../motif/report.py) use 10,000 paired draws with seed 202651. All reported comparisons are developmental.
