# Can visual patterns reveal semantic structure?

**The model discovered recurring appearances that carry information about scenes.** The evidence for object parts and spatial rules remains weak. A single group can still represent quite different subjects. The editor described below uses human masks and caption associations after discovery. This experiment changes no official benchmark result.

## What emerged

We grouped photos without using their words, category names, masks or boxes. Once the groups were frozen, we used the fitting photos' captions to name each group with its five most overrepresented words. We then checked the captions of 1,942 separate photos. Each held-out photo counts once if any of those five words appears in any of its captions.

| Group | Words selected on fitting photos | Matches in held-out group |
|---|---|---:|
| 11 | grass, field, grassy, green, lush | 57 / 79 |
| 3 | snow, skiing, skis, slope, skier | 32 / 71 |
| 1 | wave, ocean, surfboard, surfer, surfing | 23 / 53 |
| 6 | baseball, bat, dirt, field, batter | 24 / 65 |
| 18 | plate, cheese, pizza, vegetables, toppings | 26 / 56 |
| 19 | bathroom, toilet, sink, tile, skateboarder | 16 / 74 |

These six groups were chosen for illustration. The [full report](../run/context_probe.json) covers all 24. The browser inspector shows eight randomly chosen held-out examples per group, sampled by ID before inspecting outcomes. Group 3 includes aircraft against light skies. Group 19 includes both bathrooms and outdoor sports. The learned codes remain polysemantic at the level of subjects. Even two coherent groups can duplicate a theme, as groups 3 and 12 do for snow.

### Can color or texture explain it?

The chance expectation for the full spatial model is 285.77 caption matches (14.72%), preserving each group's size. Observed matches were 799 (41.14%). None of 999 permutations of held-out group assignments reached that count, giving a one-sided permutation p of 0.001 with a plus-one correction. A match only measures word association. Groups can choose words of different frequencies.

For a common target we also predicted the presence of each of the 80 COCO categories. We estimated independent Bernoulli rates in each group with 20 pseudocounts distributed at the fitting prevalence. The last column sums the log loss saved across 80 labels against predicting the global fitting prevalence, averaged per held-out image. Higher is better.

| Visual input | Caption hits / 1,942 | Bits saved per photo |
|---|---:|---:|
| Mean tile colors | 696 | 0.866 |
| Texture and contrast | 645 | 1.013 |
| Unordered mixed tiles | 734 | 1.166 |
| Mixed tiles plus four quadrants | 799 | 1.256 |
| Same spatial model, shuffled tiles at test time | 795 | 1.200 |

The first four rows have separately fitted groups and word lists. The last two use the **same** groups and word lists. Shuffling permutes the 64 tile locations independently within each held-out image, keeping its histogram intact. Of 1,942 photos, 1,740 kept the same assigned group. The spatial advantage over shuffled was 0.056 bits per photo, with a paired 95% bootstrap interval of −0.003 to +0.120. The advantage over the independently fitted unordered model was 0.090 [+0.002, +0.177]. These are exploratory intervals from 2,500 image resamples for fixed fits and one shuffle. They exclude fit and shuffle variability. The small effect is consistent with most of the signal coming from which motifs occur together.

### Does a shared tile acquire meaning from its surroundings?

We chose tile (4,4) in the 8 × 8 grid, indexing from zero. We dropped it from both the global and quadrant counts and reassigned the scene. Other tiles can still show the same object. The target is the COCO class covering that tile's center. We kept points with exactly one distinct noncrowd class, yielding 9,030 fit and 971 held-out points. This measures foreground identification where an annotated object is already known to exist.

| Post-hoc class predictor | Correct first choices / 971 | Mean log loss in bits ↓ |
|---|---:|---:|
| Tile | 294 | 4.698 |
| Surroundings | 304 | 4.617 |
| Joint frequency table | 305 | 4.497 |
| Simple average of the two separate distributions | 293 | **4.413** |
| Product divided by class prior | **316** | 4.623 |

The joint table uses 20 pseudocounts divided equally between the two individual predictors. Each individual predictor uses 10 pseudocounts from a smoothed fitting prior. The average and product are additional checks introduced after the first comparison. Averaging beat the joint table on log loss by 0.084 bits [0.038, 0.131]. The product made more correct first choices. Evidence for a learned interaction beyond combining separate clues is weak.

For example, in [the shared motif audit](../run/shared_motifs.json), motif 14's most frequent fitting label was person in context 14 (7/23) and pizza in context 18 (7/24). The corresponding held-out results were 4/6 and 2/3. These are interesting examples with too few observations to establish a rule. A stronger test would hold out entire combinations, remove adjacent patches belonging to the same object and ask whether a learned part relation transfers across changes in color and background.

## How to inspect a decision

From `latent_programs/`, with NumPy and Pillow installed, run the following on a local photograph. This needs only the published weights and caption report.

```sh
python -m scenery.explain /path/to/photo.jpg
```

The 64 tile IDs and the two closest groups are discrete. For each tile the program reports its signed contribution to the difference between the runner-up and winning squared distances. For winner a and runner-up b, the difference is the constant ‖b‖² − ‖a‖² plus 2x·(a − b). Each histogram bin's term is divided equally among the tiles in that bin. A tile gets one global and one quadrant term. Their sum plus the constant reconstructs the decision margin. This attribution explains the score for the current image. Replacing a tile can also change the normalization of other terms and the identity of the runner-up.

## What was learned and what was supplied

- The [source photos](../regions/DATA.md) are from the 40 pinned COCO train shards on Hugging Face. Using image IDs and license metadata only, we filtered to license IDs 4, 7, 9 or 10. The existing deterministic image split gives 17,837 fit photos and 1,942 held out. The [original dictionary](../README.md) used the same source split.
- The original 256-pattern encoder turns each 128 × 128 image into 32 × 32 quantized cells. A tile contains 4 × 4 cells. We chose nine measurements of color, lightness variation, directional differences and pattern strength. The feature definitions, number of groups and quadrant layout are design choices.
- We standardized by fitting statistics, learned 48 tile centers from 50,000 sampled fitting tiles, then 24 group centers on square-root histograms using k-means with distance-weighted initialization. See [centers](../run/scene_contexts.npz) and [image assignments](../run/visual_groups.npz). The shuffled array includes unused fitting rows. During evaluation only the held-out assignments are replaced.
- [Word selection](words.py) uses unique lowercase alphabetic tokens per image after stopword removal, a minimum of 90 fitting photos per word and positive standardized hypergeometric residuals. No text or object annotations enter clustering. Human semantics enter the readouts and downstream editor.

## Editing trial

The [downstream index](../run/scene_plates.json) contains three training backgrounds per visual group and scores for 1,127 words occurring in at least 40 fitting photos. A prompt sums log ratios of observed to expected word counts with five added to both. This selection rule is separate from the five-word diagnostic. Foreground textures come from the [supervised region model](../regions/README.md). Background sources exclude its training bank. The background search excludes crowd images, ranks candidates by visual similarity, mask coverage and subject framing, and uses COCO polygons to remove annotated objects. Masking drops intersecting 4 × 4 cells and a one-cell halo. Missing cells copy known cells with [traceable donors](inpaint.py).

```python
from scenery.model import SceneModel
model = SceneModel()
p = model.compile("a dog in the snow", seed=1)
q = model.switch(p, group=11, choice=0, relocate=False)
model.render(p).save("snow.png")
model.render(q).save("field.png")
```

The inspector's dog (seed 1) was selected after viewing examples. Its original appearance codes stay fixed. The system can use the largest removed object's footprint to place the foreground, then applies a local exposure adjustment of at most 13% and a contact shadow. The controls expose floating objects, incomplete masks and implausible scale. This is retrieval and compositing with supervised masks. It does not establish unsupervised object discovery.

### Does context help rendering?

We rendered one paired case per supported region name, ordered alphabetically with seed 7340 plus the zero-based index. The prompts for carrot, handbag and toaster had no recognized context term. The 77 pairs share foreground identity, size and placement at 448 × 448. Background, shadow and exposure treatment differ together.

| External detector at confidence ≥ 0.5 | Plain | With context |
|---|---:|---:|
| Target detection centered in the intended box | 51 | 55 |
| Any other category detected | 22 | 28 |
| Target centered and no other category detected | 46 | 39 |

Seven targets gained a detection and three lost one. The detector also fired on 19 of the 72 backgrounds alone. Some objects may remain and some detections can be wrong. The detector cannot establish realism or semantic correctness. It was trained on COCO, so this is a development diagnostic only. We keep the earlier generator unchanged. All [226 records](../run/scene_readout.json) include raw RGB hashes and detections. All hashes matched independent local renders. The external Faster R-CNN model has no role in the generator or the discovery step.

## Reproduce on a CPU

Use Python 3.11 in `latent_programs/` with DejaVu Sans installed for the gallery. The full workflow downloads the COCO data and rewrites fitted outputs. To reconstruct just the render banks from the published indices, run the dependencies, sources, region materialization and `python -m scenery.plates --materialize`. To summarize the published detector records alone use `python -m scenery.report`.

```sh
export OPENBLAS_NUM_THREADS=1
python -m pip install numpy==1.26.4 scipy==1.15.3 Pillow==11.3.0 pyarrow==15.0.2 requests==2.32.5
python -m regions.sources
python -m scenery.extract
python -m scenery.discover
python -m scenery.probe
python -m scenery.shared
python -m scenery.samples
python -m regions.fit --materialize
python -m scenery.plates
python -m scenery.gallery
python -m scenery.check
python -m scenery.report --verify
# Optional external detector, overwrites the recorded readout
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
python -m scenery.check --judge
python -m scenery.report --verify
```

The gallery and contact sheet are written to `cache/scenery/gallery.html` and `cache/scenery/discovery.png`. Their build re-encodes the decisions for all 192 example grids and checks every group and tile ID. The private plate bank was 1,240,061 bytes with SHA-256 `c9df0713e7dbe99f1c1452ea6b1b7a79b89b7fca04a63e7ca4d0f64ef805d665`. Exact refitting may vary with numerical libraries. Use the checked-in centers and indices for comparison.

COCO 2017 annotations © COCO Consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include token counts, rasterized polygons, group statistics and derived masks. See [data provenance and photo rights](../regions/DATA.md). The source images, reconstructed grids, detector weights and gallery previews stay outside Git.

Runpod CPU worker 0spgpi6zd38f8k, eight vCPUs, $0.24/hour, 01:33:56.765 to 01:43:51 UTC on 2026-12-31. The worker reported EXITED. Estimated compute was $0.0396 including downloads and the detector. The account balance fell by $0.06864 across the observation window. The per-pod billing query had no records at shutdown, so the account change cannot be assigned to this experiment.
