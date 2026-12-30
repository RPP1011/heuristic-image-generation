# From recurring patches to car profiles

A learned pair can anchor a larger model that draws a recognizable side view. The results are limited to aligned grayscale views. The most useful next test would ask whether a separately learned third feature predicts a missing region of an unseen photo better than pair alignment alone.

## What was learned

The archive starts from the four frozen feature dictionaries' assignments in experiment five. These came from full photographs and generic square proposals normalized to 40 × 40. That experiment used 358 separate annotated images to identify a wheel-associated cluster, context ID 104, after learning its dictionary. Its wider context groups also had visual names. The 1,600 training photos were enriched for vehicles, and 635 had a 104 occurrence. This is conditional discovery with an externally chosen starting feature. It does not show that an unrestricted model would independently choose wheels as its first concept. The 186 car and 257 bicycle photos were held out of fitting but were also evaluated in prior work.

- **Feature IDs** search all four dictionaries over neighboring parts, scale and angle. The highest ranked of 6,581 candidate relationships paired 104 with 104 at a comparable size, nearly horizontally, at a bin center of 4.76 geometric mean window sides. The strongest third-feature probe had only seven supporting training photos. No convincing three-part relationship survived the controls.
- **Dense appearance** searches other locations and scales for a second occurrence, including locations missing from the proposals. Its strongest mode was 0.82 degrees below horizontal, at 5.64 widths and a side ratio of 1.037. Independent fits on two halves of the 635 training photos recovered axes of 1.48 and 0.82 degrees.
- **Subtype pairs** use the prior appearance groups 2 and 3, discount group 1, and score pairs using a learned distribution of direction, separation and relative size. The appearance-only baseline omits this last score but still aligns pairs.
- **Single-site neighborhoods** found six groups of contexts. These show partial local layouts with more blurry outer structure. The separate samples and code are in round6/neighborhood.
- **Combined ranking** merges the three pair rankings at photo level using the sum of 1/(60 + rank), retaining the highest-ranked pair for each photo. This exploratory training-only fit was run after the initial evaluation. Of the photos in the three lists, 38 occurred in two or more. These branches are correlated.

## Generator inputs

For each pair method we take up to 40 top distinct training photos. Center the midpoint, make the pair axis horizontal and normalize separation. Keep 16 mutually similar views using coarse brightness, contrast and local variation, allowing reflection. This selection and the horizontal frame are imposed. The wider pixels come from a single continuous view per example. Fit smooth optical flow to align the views, then six joint principal components of appearance and deformation in a cosine basis.

To draw, add six independent Gaussian factors at 0.55 training standard deviations to the fitted mean. Invert the cosine basis and remap the synthesized image using its generated displacement field. The output is a 176 × 112 image. Generation needs only the model coefficients and random seed. No training image, label, hand-coded body geometry, assembly of image pieces or neural network is used for this step. The six axes entangle brightness, pose, body and background. The narrow sampling scale favors conservative variants.

## Same-vehicle audit

Top 25 distinct returned photos, or all if fewer. Each proposed square must overlap its own connected component of the PACO wheel mask with intersection over union at least 0.20. The two components must differ and share a parent annotation. Fragmented or merged masks can miscount physical wheels. Midpoint means the pair center lies in the box of an annotated vehicle with a target wheel mask, a much weaker criterion.

| Method | Cars | Car midpoint | Bicycles | Bicycle midpoint |
|---|---:|---:|---:|---:|
| Feature IDs | 8/16 | 8/16 | 0/13 | 2/13 |
| Dense appearance plus geometry | 8/25 | 15/25 | 1/25 | 5/25 |
| Dense appearance alone | 5/25 | 9/25 | 2/25 | 7/25 |
| Subtypes plus geometry | 6/25 | 9/25 | 2/25 | 7/25 |
| Subtypes alone | 6/25 | 12/25 | 2/25 | 10/25 |

The primary method returned only 16 out of 186 car photos, with eight correct. There is no general detection rate or false positive estimate on negative scenes here. Different rankings can select different photos. The dense appearance ablation is supplemental. A three-hit difference in a short list is weak evidence, and bicycles did poorly.

### Frequency and usefulness differ

The primary relationship was present in 105 training photos versus 48.75 expected under random rotation. Jointly shuffling the 104 positions within each photo and side-length octave produced more matches, averaging 149.45. The direction effect alone can be explained by the placement of proposals. The same issue appears in the car evaluation, with 16 observed candidate photos versus a shuffle average of 24.11.

A supplemental fixed-mode test asks whether those pairs are on the right object. Across 4,096 shuffles reusing the same positions and sizes, the car average was 1.067 correct photos, with a maximum of five. The actual ranking found eight. The shuffle was credited for any correct pair per photo, even if it would rank below an incorrect pair. This supports association between 104 and wheel locations conditional on the proposals. It does not isolate the contribution of the learned spatial score. The test was designed after inspecting the primary results.

## Generation audit

See round6/reviews.md, the three blind panels and their answer keys. The full-image direction controls also elicited car labels. The exploratory upper-strip test did separate the models from these controls. The direction controls use the same selected images but sometimes include extra border padding and retain car appearance. Recognition is qualitative.

The first 16 subtype draws averaged 0.768 pairwise normalized pixel correlation and 0.756 nearest candidate correlation. The nearest search includes the 40 shortlisted views and their reflections. It cannot rule out memorization. In round6/halves.png the rows are feature IDs, dense matching, subtypes, appearance baseline and combined ranking. Each half of a row shows the mean followed by two draws from a fit to eight of the 16 preselected views. Mean correlations across halves ranged from 0.56 to 0.70 over the full frame and 0.04 to 0.36 in the upper strip. Detail away from the pair is fragile. This is a conditional stability check after common selection.

## Reproduce

From the extracted part_discovery folder with Python 3.12, begin with the following. Sampling and offline checks require no photos or network beyond dependency installation.

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
python round6/verify.py
python round6/relations/tests.py
python round6/draw.py --model recur0 --seed 887
python round6/draw.py --model relations0 --control --out control.png
```

To refit from the supplied assignments, retrieve the public COCO photos using the saved manifest. The fetch script checks 2,401 hashes. For annotation evaluation only, obtain the [PACO-LVIS archive](https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip). The evaluation verifies its digest. Source photographs and annotations are excluded from this package.

```sh
mkdir -p round6/work
python round6/fetch.py
python round6/relations/run.py fit evaluate
python round6/relations/self_check.py
python -m round6.reciprocal.run
python -m round6.reciprocal.check
python round6/neighborhood/run.py
python round6/neighborhood/tests.py
python round6/recur.py
python round6/parents.py
python round6/blind.py
curl -fL https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip -o round6/work/paco.zip
python round6/evaluate.py
python round6/shuffle.py
python round6/consensus.py
python round6/band.py
python round6/halves.py
```

To regenerate the interactive viewer, run `python round6/display.py`. For the chart and optional JavaScript consistency checks, install @napi-rs/canvas for Node.js and run `node round6/chart.cjs` and `node round6/check_lab.cjs`. The browser version quantizes precomputed inverse transforms. The Node test uses stand-ins for DOM controls. Its first draws across all ten states differ from Python by under 0.07 grayscale levels on average. Refit results may vary with floating point libraries and eigenvector signs.
