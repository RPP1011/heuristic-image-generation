# Reproducing Weave

Use a disposable checkout of this branch on Linux (tested with Python 3.10.22), keeping the sibling experiments in place. Start inside `scenes/weave77`. To try the portable examples, see [the quick start](README.md#try-it). A full regeneration overwrites generated results, so keep a second checkout for comparisons.

## Verify without a GPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

[Environment](env.sh) extracts a copy of the Vista runtime, links the image banks and installs a dispatch for the photographic surface functions. [Archives](archives.sh) reassembles the split COCO and LVIS object crops and checks the archive hashes. [Checks](checks.sh) checks frozen inputs, recalculates summary tables and intervals from recorded scores, replays six portable scenes and edits one layer. It also regenerates 112 full images, two seeds on four cases per group across seven heuristic variants, and compares their hashes. A separate clean directory on the test host reproduced all 112 hashes and the six portable scenes. Refitting from the source banks reproduced the model archive byte for byte, as well as the sampled prompts and detection targets. PNG bytes may differ across native library builds.

## Rebuild models and prompts

```bash
source env.sh
bash archives.sh
python fit.py
python withhold.py
python fetch.py
python data.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
git diff --exit-code -- fit.json natural.json holdout.json fresh_targets.json held.json
```

The 3,585 source entries, outline paths and group memberships come from the existing [Splice](../splice55/README.md), [Graft](../graft58/README.md), [Relief](../relief60/README.md) and [Parts](../parts61/README.md) assets. The original photos are object crops. No new photo download is needed to fit Weave. [Fetch](fetch.py) verifies the COCO 2017 annotations ZIP. [Data](data.py) verifies [the DrawBench CSV](https://huggingface.co/datasets/sayakpaul/drawbench/tree/9a5650ef674fce263b4217a2a523c4f64abc1ef8). Use the committed prompt files for the exact test if an upstream source changes.

[Sample](sample.py) uses seed 7721091. It excludes previously registered prompts through Inlay, high token-set overlap, previous evaluation image IDs and exact COCO training captions. The broad set takes 48 DrawBench rows and 48 validation captions. The additional 48 validation images contain at least two distinct named classes linked to annotated boxes after area and crowd filtering. The first half has no explicit person match among those classes, the second has one. A caption can still contain people missed by the matching rule. The first attempt requiring single instances ran out of cases before any images were generated. The final sampler allows plurals and repeated instances, selecting the largest annotated box by rectangle area in each class. There are only five prompts with one surviving box per requested class. Prompts were screened before generation. Held-out captions can describe familiar objects and situations. Exposure of the neural reference and judges to these benchmarks is unknown.

## Learned operations

[Fit](fit.py) takes each pre-existing view group, chooses a central outline by pairwise overlap and reflects examples toward it. Signed distances are clipped to ±14 on the 192-pixel grid, reduced to 40 × 40 and factorized via the sample Gram matrix. Each archive record has the mean, up to two principal directions scaled by sample standard deviation, reflection metadata, and a 16 × 16 support map per member. Maps estimate how well each local region agrees with other members in centered brightness, chroma and fine detail. They also track whether the source covers that location. Maps are fitted from the same group as the shape. Only the separate withholding study excludes an individual image within its view.

[Weave](weave.py) keeps the existing text-ranked source and fills the group up to three different image IDs with the paired source and a seeded additional member. A clipped Gaussian draw on the shape axes yields a common silhouette. Each source maps to that silhouette with the previous smooth distance-field flow. All five new primary variants share the resulting outline and are placed by the same scene program. The older Joint control uses its own outline. Only the controlled variants share alpha hashes. The generator still has access to registered source imagery at inference.

For the three cut-based variants, split the occupied mass into roughly equal zones. Select a source permutation by the total local support in those zones. Bands uses straight boundaries. Seam searches a narrow corridor around each boundary by dynamic programming with costs for mismatch, strong edges, deviation, steps and crossing into a less supported region. Weave widens transitions for lower spatial frequencies and retains short transitions in fine detail. These are spatial regions with no semantic part labels. [Phase](phase.py) was designed after inspecting examples. It retains the first source's large edges, modulates band strengths, and mixes low-frequency color and local high-frequency detail from other sources. Its rendering callback is scoped to a single process. Use separate processes for parallel runs.

[Withhold](withhold.py) removes one randomly selected image per seven-member view (seed 771390), refits that group on six others and compares the prediction with the excluded photograph. It checks that the image ID is absent from the fit. Evaluation chooses the target reflection that matches the mean and uses the target outline to register its pixels for texture error. Random denotes the expected error of choosing one of six sources uniformly. Medoid is the central observed shape. Best fit searches nine axis settings using the true silhouette. Oracle chooses the lowest-error donor at each location using the withheld pixels. Neither oracle is used in generation. Errors use brightness-centered YCrCb and an area-weighted 16 × 16 grid. Intervals resample categories so related views stay together.

## Primary experiment

```bash
source env.sh
bash archives.sh
python smoke.py
bash benchmark.sh
for m in joint anchor pool bands seam weave
do
  python latency.py "$m"
done
python pack.py
python isolate.py generate
```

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
gpu/bin/python isolate.py evaluate
python isolate.py report
python studio.py
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs one BF16 step per request. The reference and all heuristics use the same prompt, seed integer and 1024 × 1024 output dimensions. Random draws are implementation specific. One reference run serves all paired comparisons. [Manifest](manifest.py) checks render sizes, hashes, matching seeds, fixed object choices and equal placement. No neural models participate in the heuristic path, including candidate ranking. Reported primary timing uses a sequential single-worker pass on 24 matched broad prompts with a CPU warmup. Reference latency uses the corresponding synchronized original calls, including the first broad call. Both include PNG writes. Host contention, startup differences, and a small sample limit precision. The full image throughput run used multiple CPU workers. Costs in [compare.py](compare.py) are estimates based on observed host pricing, excluding setup, evaluation, storage and idle time.

## Follow-up, diagnostics and galleries

```bash
source env.sh
bash phase.sh
python follow.py --time
python follow.py
python local.py
python difficulty.py
python view.py
python review.py
python review.py --report
bash checks.sh
```

[Phase](phase.sh) reuses the 144 prompts. Its original checker compared a cached intermediate figure mask against the scene log, which only stores a skeleton for that layer. The corrected trial checks skeleton records for people and alpha hashes and program equality for ordinary objects. Both sets were regenerated before scoring. Phase has its own timing pass because its audit run includes source lookup. The final galleries show the six primary CPU methods, Phase marked with an asterisk, and the unmodified reference. They use compressed 178-pixel previews. All automatic full-image scores use the 1024-pixel PNGs or the external model's standard preprocessing on those PNGs.

[Judge](judge.py) uses OpenCLIP ViT-B/32 OpenAI weights for caption retrieval and the LAION linear aesthetic head for a quality proxy. The two-seed distance is one minus embedding cosine. Faster R-CNN ResNet50 FPN v2 checks every target at confidence 0.5. For pairs, [layout scoring](pair.py) compares the absolute horizontal and signed vertical displacements divided by the larger object extent, and the log ratio of extents. Each normalized displacement must be within .35, and the ratio within a factor of two. This criterion ignores whole-scene reflection, common translations and zoom. It measures agreement with a particular photograph among many valid arrangements. Pair detection is reported separately. [Primary](results.py) and [follow-up](follow.py) intervals use 10,000 prompt-cluster bootstrap samples keeping both seeds together, stratified by source or person match where applicable. No adjustment for multiple comparisons was made.

[Isolation](isolate.py) scores all 546 non-figure layers before canvas lighting, occlusion and effects. The 408 layers from the 80-class vocabulary are shown on a neutral square and ranked against all 80 labels. Each occurrence counts, including repeated subjects. The source diagnostic centers and normalizes 24 × 24 grayscale thumbnails after extending pixels outside the mask. It uses the best correlation among all 3,585 source entries and their reflections. Success means the nearest entry contributed to the texture. [Local](local.py) is a stricter check of detail against the actual aligned inputs. Its nonoverlapping 12 × 12 windows must have 85% foreground coverage and luminance standard deviation of at least five. The maximum centered correlation at that position is computed over the contributing source set. Coverage and contrast filtering differ across variants. The checks cannot establish novelty relative to the unknown training set of the reference.

[Review](review.py) uses seed 773192 to choose eight prompts per stratum and independently shuffle each row. Score the second-seed thumbnails left to right. M means the main subject or scene is missing or unrecognizable, F means recognizable content with conspicuous damage, visual disconnection or a major defect such as garbled signage, and C means a visually coherent scene at preview scale. Exact compliance with every prompt detail is a separate issue. The ratings here come from one assistant inspection. Style often reveals the reference. For an independent quality study, use fresh raters and full-size outputs. The report command simply tabulates [saved ratings](ratings.txt).

[Difficulty](difficulty.py) counts wins possible in hindsight across the seven heuristics. It never chooses an image for generation. [Repetition](repeat.py) compares all within-method primary pairs at 32 × 32 RGB with a .05 RMSE threshold on [0,1].
