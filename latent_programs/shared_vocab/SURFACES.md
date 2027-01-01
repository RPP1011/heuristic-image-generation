# Measuring surfaces in unmapped areas

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

On the [original 36 photos](../run/shared_vocab/residual_coverage.json), 592,039 of 663,040 content pixels (89.3%) fell outside the original measurements. The optional surface pass leaves 105,940 pixels (16.0%) unmapped. It assigns local geometry to 486,099 additional pixels. **It acquired no new named objects.** A surface can contain parts of several objects and a single object can occupy many surfaces. For example, COCO 63958 has only 15.4% unmapped area, yet the zebra is unrecognizable in the decoded latent. A spurious rectangular panel from the original encoder still crosses its legs.

## Inspect an encoding

From `latent_programs/`, use an empty output directory for each command.

```sh
python3 -B -m shared_vocab encode photo.jpg seen
python3 -B -m shared_vocab parts seen/latent.json photo.jpg surfaces --budget 256
python3 -B -m shared_vocab unmapped surfaces/latent.json photo.jpg gaps
python3 -B -m shared_vocab locate surfaces/latent.json --photo photo.jpg --overlay evidence.png
python3 -B -m shared_vocab locate surfaces/latent.json face_1 --photo photo.jpg --overlay first.png
python3 -B -m shared_vocab edit surfaces/latent.json face_1 moved --move -12 0
python3 -B -m shared_vocab render moved/latent.json replay
```

For a single pass, use `encode photo.jpg surfaces --parts 256`. Budgets range from 2 to 256. An image with no supported split has no `face_1`. Existing labels remain attached to the same original measurements. Both `coverage_before_surfaces` and `coverage` appear in the source index when the pass finds a surface. An individual lookup also returns `selected_coverage`. The measured pixels remain fixed after edits. Overview overlays prioritize physical outlines. Selected overlays are for inspection only.

## Manually edit a partition

Save this as `manual.json` and run `python3 -B -m shared_vocab render manual.json manual`. It bypasses both encoders.

```json
{
  "vocabulary": "20dab11d4985b375",
  "instances": [],
  "structure": {
    "view": [256, 192],
    "cuts": [[1, 16, 12], [2, 8, 16]],
    "faces": [{"cell": 4}, {"cell": 5}, {"cell": 3}]
  }
}
```

The [compiler](../../docs/generator/faces.mjs) starts with cell 1, a centered rectangle of the given dimensions. Each cut is `[parent, direction, step]`. The lower four direction bits choose a normal in 11.25° increments, clockwise from right. Project the current polygon onto that normal and split at `step/32` of the projected extent. The low side becomes cell `2 × parent` and the high side becomes `2 × parent + 1`. Direction bit 16 means the low side is lighter. It is one bit of appearance per cut. The decoder assigns neutral shades from that bit and depth. Surfaces, panels, repeats and catalog instances share the same visibility and token decoder. In a partitioned view the existing horizontal split becomes a narrow boundary so it stays visible.

In this example cell 2 spans the left 96 units. Change the first step from 12 to 18 to widen it, including both children. Change the second step to 22 to move only the boundary between cells 4 and 5. An optional `shift` on one face moves it in multiples of four. Only the view, a bounded tree of cuts, active cell IDs and edits enter the surface code. [Tests](../../tests/faces.test.mjs) check the affected renderer groups, sibling invariance and rejection of hidden data.

## What earns coverage

1. Freeze the base [source measurements](RESIDUALS.md), including any errors. Exclude exact exporter padding and previously claimed areas. Keep one fifth of the remaining pixels in staggered 4 × 4 blocks out of all new fitting and pruning decisions. The base encoder saw the full frame, so this test is conditional on the original map.
2. The [encoder](faces.py) tries 16 normals and 31 offsets per region. Greedily split the cell with the largest reduction in Lab squared error. The minimum side support scales with image area and has a floor of 30 pixels. Limit depth to 11 and require gain of at least 75 times the support threshold. Large inputs use a bounded search sample.
3. Fit a robust linear illumination plane in Lab on the visible samples of each candidate. Require at least 30 fit samples and 55% within ΔE76 of 12. Replace a subtree with its parent when it explains at least as many fit samples. The whole-frame root is never eligible. Retain only the cuts needed for supported leaves.
4. Count only the previously unclaimed pixels within the error bound, including a separate tally on withheld samples. Store half-open row spans `[y, x0, x1]` in `source.json`. The decoder never receives those spans, source colors or plane coefficients. It renders the **entire polygon**, so its visible footprint can exceed the measured region. The measured agreement tests the local surface model. It cannot certify that the final rendered image matches the photo.

## Results

The study freezes the earlier panel detector with `refine_frames=False`. Run the separate [structural selection](SELECTION.md) for the newer frame detector. The [study](../run/shared_vocab/face_study.json) uses the [existing COCO development split](../vocab_evidence/PROTOCOL.md). The other 322 photos exclude the 36 inspected examples. Both sets have been used in earlier development. All percentages below weight content pixels equally. The regular grid bisects each region along its longer axis with the same leaf ceiling, fitting, pruning and scoring. It needs less search. The shuffle permutes RGB triples only among originally free pixels.

| Unmapped area | Original 36 | Other 322 | All 358 |
|---|---:|---:|---:|
| Prior measurements | 89.3% | 89.8% | 89.8% |
| 16 candidate cells | 36.0% | 33.2% | 33.5% |
| 32 candidate cells | 27.9% | 25.2% | 25.5% |
| 64 candidate cells | 21.0% | 18.7% | 18.9% |
| 128 candidate cells | 16.6% | 14.9% | 15.1% |
| 256 candidate cells | **16.0%** | **14.5%** | **14.6%** |
| Regular grid, 128 | 24.9% | 23.4% | 23.6% |
| Regular grid, 256 | 19.4% | 18.1% | 18.2% |
| Shuffled input, 256 | 85.3% | 86.0% | 85.9% |

On the other 322 photos, the gain over the grid is 3.6 percentage points (95% paired photo bootstrap interval 3.1–4.1 points). The surface model explained 80.9% of originally free withheld pixels, compared with 76.2% for the grid and 4.1% after shuffling. Adjacent withheld samples had a strong contrast (absolute L* difference of at least 10) on 22.3% of crossings of retained cuts and 9.0% of other pairs. The cut polarity agreed with 82.7% of the strong crossings. This probe uses all retained cuts, including boundaries with empty children. It awards no additional area credit.

The median compact latent grew from 74 to about 2,332 bytes over 358 photos. The full evidence index is separate and costs about 46 KB per photo at the median on the reviewed 36. The mean grayscale gradient magnitude was 28.9 in remaining gaps and 9.7 in newly covered regions across 358 photos. Fine detail, clutter and stripes remain difficult. Viewed individually, the dark room in 10008 has 2.7% unmapped and the busy street in 51643 has 43.1% unmapped.

## Can neighboring surfaces predict a hidden part?

A separate [test](face_transfer.py) uses RGB alone after removing legacy padding. Separate the frame into thirds before resizing any of them. For each third, quantize the dominant division into four orientations, two polarities and three positions, plus a flat class. Withhold the middle third at prediction time. Use 1,624 training photos to count how often a given middle class occurs with each pair of flanks. Smooth the left and right conditional counts toward the overall prior, then smooth the pair counts toward the average of the two single-side distributions. Each step uses eight pseudo-observations. No object or scene labels enter this test.

| Predictor on 358 held-out photos | Exact middle class | Mean negative log probability in bits |
|---|---:|---:|
| Overall prior | 19.0% | 3.70 |
| Copy left | 25.7% | — |
| Left alone | 32.1% | 3.56 |
| Right alone | 26.3% | 3.53 |
| Average the two distributions | 30.4% | 3.33 |
| Condition on both flanks together | 31.3% | 3.39 |
| Exchange the two flanks | 29.6% | 3.59 |
| Flanks from the preceding test photo | 14.0% | 4.41 |

The pair beat copying the left side by 5.6 percentage points (95% paired interval 1.4–9.8 points). Its gain over the learned left-only predictor was −0.8 points (−4.7 to 3.1). Simple averaging achieved the lowest mean surprise. The [count table, observations and intervals](../run/shared_vocab/face_transfer.json) remain experimental. No extra concept or inferred middle part enters generation. A stronger test would hide an entire component and require the rest of a candidate object to predict its shape and location in a different scene.

## Reproduce

Use the original photo cache, an empty map directory and the ordinary catalog. The study reuses existing map files if present. The reference runs used local CPU only. The surface pass is optional so the prior encoder and published experiments remain reproducible.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m shared_vocab.face_study cache/surface-maps run/shared_vocab/face_study.json --workers 3
python3 -B -m shared_vocab.face_transfer run/shared_vocab/face_transfer.json
python3 -B -m unittest shared_vocab.test_faces shared_vocab.test_residual shared_vocab.test_names
node --test ../tests/faces.test.mjs
```
