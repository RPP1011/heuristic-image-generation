# Reproducing Folio

Use a disposable Linux checkout of this branch with its sibling experiments intact. Commands start in `scenes/folio85`. Tested on Python 3.10.22. Run in a clean directory for each benchmark. Regenerating the tables overwrites the archived results.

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
python joint_fit.py
python focus.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python smoke.py
bash benchmark.sh
python verify_all.py
for m in ground stage cast region fitted folio
do
  python latency.py "$m"
done
python pack.py
python local.py

```

[Runtime setup](env.sh) extracts Vista and [registers](prepare.py) the Alloy surface function and Stage and Folio background renderers. [Archives](archives.sh) rebuilds and hashes the split photo banks. [Fetch](fetch.py) verifies the COCO train and validation annotations. The committed index allows generation without either annotation archive. [Fit](fit.py) uses grouped COCO train captions and the largest non-crowd mask per category covering at least 0.1% of its image. Stored areas use the square root of the area fraction quantized to a byte. It retains terms appearing in at least eight images. No neural representation is used. [The index](corpus.npz?raw=true) contains training IDs, class areas and word counts.

[Sample](sample.py) uses seed 8502531. [Data](data.py) checks hashes for [Flickr8k](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) and [T2I-CompBench complex validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt). The broad set uses 24 captions from distinct Flickr8k test images, 24 complex prompts and 48 COCO validation captions. We exclude prior registered captions through Stage, high word-set overlap with those tests, prior COCO image IDs and duplicates of COCO train captions. The sampler screens potentially sensitive terms before rendering and excludes Flickr image names from Context, Figure, Enact, Consensus, Ground and Stage. Filtering can skew difficulty. No attempt was made to deduplicate photographs across datasets by visual content. Use the committed prompts if upstream data change.

For the two-category diagnostic, only 17 unused validation images survived the captions, masks and overlap filters after the broad split. We used the first 16 in seeded order. They all include a person. Each must match two categories with non-crowd instances occupying over 0.3% of the image. Each pair can appear up to six times. Three prompts have a single retained instance of each requested category. We compare the largest box of each category with the highest-confidence detection. This can penalize a reasonable image with different framing or instance choices. No validation boxes enter the renderer. Benchmark exposure of the reference and judges is unknown.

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
python position.py
python novelty.py
python coverage85.py
bash exchange.sh
python lab.py
bash group85.sh
python group_panel.py
python view.py
python review.py
python review.py --report
python quality.py
python quality.py --report
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds and per-variant invariants. The manifest checks that Stage preserves Ground's foreground identity and that Region, Fitted and Folio preserve Cast's selection. Scene photos cannot supply any foreground donor. Region, Fitted and Folio agree on the same sources, matches and base blend. The last two share layer positions. The separate swap check verifies the original image hash, every unaffected layer and source disjointness.

The throughput run uses multiple CPU workers. [Timing](compare.py) uses a separate warm single-worker pass on every fourth broad prompt and seed A, paired to the corresponding 24 synchronized reference calls. Both include PNG writes. The first broad reference call is included. Setup, weight loading, evaluation, storage and idle time are excluded. Host contention, different CPU and GPU resources and warmup limit precision. The price estimate multiplies mean elapsed time by the quoted cost of the whole pod.

## What the scores measure

- [Judge](judge.py) ranks each image against all captions in its set by OpenAI ViT-B/32 cosine similarity via OpenCLIP. It also computes a LAION linear aesthetic score, the cosine distance between seeds, and Faster R-CNN ResNet-50 FPN V2 detections at confidence 0.5. The detector targets all named classes available in 38 broad cases, the two annotated classes for 16 validation captions and both alternatives in the swap set. The judges are separate processes. Generation has no neural dependency.
- [Pair](pair.py) compares absolute horizontal and signed vertical center differences in units of the larger object's longest side, plus log relative size. Both displacements must be within 0.35 of the annotated values and the relative size within a factor of two. Missing detections count as failures.
- [Intervals](results.py) resample paired prompt clusters 10,000 times with both seeds together. Broad retrieval, cosine, aesthetics and diversity resample separately within the two equal halves. Broad detection and the smaller diagnostic use unstratified sampling. These are descriptive percentile intervals without multiple-comparison adjustment.

## How the scene is learned

The refit uses the three fixed Ground tables for object names, ownership masks and supports, plus earlier foreground assets. See [Ground](../ground83/REPRODUCE.md) for their construction. [Photos](photos.py) checks 2,986 training photos against byte hashes in the two attribution lists from [Vista](../vista65/kit.zip?raw=true). [Panoptic](panoptic.py) verifies COCO's annotation archive. [Plates](plates.py) excludes unknown and instance pixels, erodes the remaining mask by four pixels and keeps nearly complete cells at 160 × 160. Rejected pixels are zeroed before compression. It retains 1,350 photographs from 1,536 with at least 42% coverage. See [Stage](../stage84/REPRODUCE.md) for the inherited preprocessing.

[Joint fit](joint_fit.py) revisits the original images to record up to six large non-crowd instances per photograph. An instance must occupy over 0.5% of the frame. Each of the resulting 3,739 [observations](joints.json) includes category, normalized box, area, mean BGR color, luminance spread, left-to-right intensity difference and mean color in the neighboring non-instance pixels. With fewer than 100 nearby labeled pixels it uses the remaining scene instead. The renderer has no access to those original foreground pixels through this record.

### Planning and rendering

- Ground uses the earlier procedural background. Stage runs [the previous planner](stage84.py) with four scenery sources. Cast uses Ground's background and suppresses inferred additions whenever the parser identifies a named object. With no named object it allows at most one addition. Replanning can affect all donors, poses and layout, so differences from Ground measure the whole intervention.
- [Region](folio.py) shortlists 32 disjoint training scenes using caption terms, foreground categories, material words, coverage and Gumbel noise. Each competes in both orientations. The score rewards one-to-one category matches consistent with the current aspect and position. It penalizes large unused instances. A second scene supplies a low-frequency color wash. [Pigment](pigment.py) fills unknown regions, warps the masked images, filters the result at 144 × 144, restores some local contrast and upsamples to 1024 × 1024. The detailed scenery is not native 1024 px.
- Fitted aligns subject centers, feet and extents with the selected boxes. It caps scale changes and relaxes overlaps. It transforms a group together for explicit relations, support placements or partner constraints. A template with no matching category leaves the layout unchanged.
- Folio transfers a bounded fraction of the matching instance's mean color, contrast and brightness gradient to a different donor surface or articulated figure. It adds soft contact shadows and a shared tone curve. A difference from Fitted measures these changes together. The observations are learned from examples. Scoring weights, the cue dictionary and rendering rules are manual.

### Diagnostics and limitations

[Exchange](exchange.py) uses 32 [authored pairs](focus.py) and two shared seeds per pair. Assignment uses the sum of the two own-caption CLIP margins, with half credit for ties within 0.000001. Preference requires both margins to be positive. Exclusive detection requires the right subject and absence of its alternative in both images. Strict requires preference and exclusive detection. Bootstrap groups keep both seeds and captions together.

The extra swap control inserts the second plan's foreground layer into the first scene, keeping the first slot's position, extent and light parameters. It keeps the first program's background, prompt metadata, rendering order and other layers. Evaluation uses the second caption for the edit. The shape and resulting shadows may change. If a replacement uses a photo already supplying the scenery, the script tries successive seeds and records the number of retries in [the edit log](exchange_rows.json). This diagnostic uses both prompts. It is separate from independent text-to-image generation.

[Absolute placement](position.py) measures intersection over union between the highest-scoring detection and the largest non-crowd annotation of the named category. Missing detections score zero. It uses all non-crowd annotations for each target, including small ones. Intervals group categories and seeds by validation image. A different valid viewpoint or number of objects can lower this measure. [Coverage](coverage85.py) compares canonical classes in foreground plans to detections. Actor and class-change subsets are exploratory and defined by the generated plans.

[The group placement follow-up](group85.py) reuses the evaluated prompts after seeing the relative-geometry loss. It changes multi-layer scenes with a figure and a non-rigid slot match. For each affected program, the unmodified rendering must reproduce the main Folio hash. Both interventions keep Folio's learned light, layer sources and tone curve. Still skips the position transfer. Together uses the existing rigid group branch centered on the largest matched layer. The unchanged cases are linked to the original PNGs. We rerun CLIP for the two full sets, and detection for the two-category set. See the [affected broad keys](group85_fresh_changed.json), [affected pair keys](group85_natural_changed.json), [raw boxes](group85_natural_boxes.json) and [paired summary](group85.json).

[Novelty](novelty.py) measures 32 × 32 RGB RMSE on [0,1] against all registered training photographs and their horizontal reflections, with .05 as the near-match threshold. It compares pre-compositing 16 × 16 luminance patches with standard deviation at least five against warped and filled background observations. [Local reuse](local.py) compares pre-placement foreground materials to both registered donors in 12 × 12 windows with at least 85% mask coverage and luminance standard deviation at least five. Figures are excluded. The Folio test includes the per-object light adjustment. [Repeat](repeat.py) checks exact hashes and near duplicates within each method on the 224 broad and composition outputs. None of these tests rules out copying under arbitrary transformations. The SANA training bank is unavailable.

[Review](review.py) shuffles the methods and sides for 16 second-seed subject comparisons. In [ratings.txt](ratings.txt) L and R identify which side matches the first caption and ? marks uncertainty. [Quality](quality.py) samples eight prompts per broad half and eight from the smaller composition set. In [grades.txt](grades.txt) C means coherent main subjects, F means recognizable but fragmented or disconnected subjects and M means missing or unrecognizable main subjects. These are assistant judgments at thumbnail scale. Style may reveal the method. An independent human panel has not evaluated these images.

The repository stores hashes, compressed previews, raw scores, programs and eight portable examples. Rebuilding full-size galleries or comparing against source pixels requires generation and the relevant source data. Prebuilt galleries open offline after extraction.
