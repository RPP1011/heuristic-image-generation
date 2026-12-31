# Generation quality before human review

**Below the minimum. Keep improving generation.** The reference is
[DreamLite2](https://huggingface.co/papers/2612.12225), specifically
[Figure 1 on page 2](https://arxiv.org/pdf/2612.12225#page=2) and the
[rightmost column of Figure 3 on page 7](https://arxiv.org/pdf/2612.12225#page=7).
Those images show coherent subjects in a setting, legible materials,
directional lighting, fine texture and interaction among objects. Our
256-pixel outputs still have missing parts, double contours, fragments of
the wrong subject and blurred surroundings. The planner rejected all 32
attempts at the eight Figure 3 descriptions over four seeds. Three captions
were fully visible and five were summarized from the visible fragments.
[Reference prompts](reference.json) · [Failures](../run/quality/reference-results.json).

This is a visual standard. The paper's diffusion network and teacher are
outside this model. No neural network or reader selected training examples,
prompts, seeds, fitted models or generated images. No reference image was
used for learning. There is no claim of comparable quality, speed or benchmark
scores. Human annotation is deferred. The [original requirements](../discovery/PROTOCOL.md)
remain in effect after the [quality gate](PROTOCOL.md).

## Try it

From `latent_programs/` in the repository with Python 3.12, run the following.

```bash
python3 -m pip install -r discovery/requirements.txt
python3 -m quality.inspect
python3 -m quality.generate 'boat above cat' --seed 23 --out drawing
python3 -m discovery.editor --state drawing/state.json --png replay.png
python3 -m quality.generate 'boat above cat' --seed 23 --corrected --out filtered
python3 -m unittest quality.test_quality
```

Open `cache/quality/scenes.html` offline. Select a scene and switch
**Apply learned boundary filter** on and off. Move the parent center or
switch to **One part** and drag its corners. **Shared type** changes all
occurrences with the same motif ID, which may include background textures.
The first group is the background. Each subsequent group represents one
requested term. The editor embeds the 520 compiled programs. It computes
the image from those coordinates. Export JSON to replay a program in Python.
Use the CLI to generate other seeds or phrases. The browser and Python use
slightly different floating point arithmetic. Use Python for measurement.

### Inspect every output

[Paired comparison at seed 1049](../run/quality/comparison.png) covers
all 64 original terms and all 16 new terms, with the earlier result on
the left within each cell. The first 64 are in alphabetical order.

| Single terms | 25 pairs in both directions |
|---|---|
| [1049](../run/quality/singles-0.png) | [1–25](../run/quality/pairs-0.png) |
| [2671](../run/quality/singles-1.png) | [26–50](../run/quality/pairs-1.png) |
| [3943](../run/quality/singles-2.png) | [51–75](../run/quality/pairs-2.png) |
| [5821](../run/quality/singles-3.png) | [76–100](../run/quality/pairs-3.png) |

All 520 [original outputs](../run/quality/images.zip) and their
[filtered counterparts](../run/quality/filter/images.zip) use the IDs from
the [previous key](../run/discovery/key.json). That file's hashes apply
only to the earlier study. Use the [new manifest](../run/quality/manifest.json)
for unfiltered bytes and part counts.

At seed 1049 the airplane outline and the clock face are easier to see.
The keyboard contains a logo, the mountain resembles a skier, and the
river contains a board and rider. The model frequently learns the scene
around the pointer. Many pairs float above an indistinct background.
Reversing the words' spatial relation moves these fragments but does not
make them identifiable. The four seeds produced distinct files, yet the
first three selected the same shape mode for every single term. Only
lighting, placement, angle and size varied within that mode. This is a
serious lack of diversity.

## Evidence and implementation

* Reuse the [frozen split](../run/discovery/challenge.json). Stage 6,060
  permitted base photographs and 128 lesson photographs at original
  resolution. Keep only the RGB and ID columns. The timing summaries
  supply a 32 × 32 pointer address. The reference source IDs and narration
  restrictions stay fixed. No annotated regions, category labels or
  simulator state enter the fit.
* This experiment materializes the 80 evaluation terms only. It uses the
  same learning procedure for each. The earlier editor still supports
  its broader vocabulary. At most 12 candidates per word enter a
  comparison of narration prominence, RGB foreground contrast, coarse
  structure and reflection. Foreground support is estimated by GrabCut
  from a pointer. A weak estimate falls back to a decreasing spatial weight.
  Aspect-preserving square windows can still truncate a scene.
* For each of two modes, register three different sources with bounded
  optical flow. Move all three toward intermediate coordinates. Estimate
  color and two detail bands separately, pool with weights .48, .30 and
  .22, and normalize local contrast to limit phase cancellation. Fit
  opacity and dispersion. The signed 64-type motif dictionary and hidden
  offset weights remain shared. No crops, flow fields, per-example masks
  or RGB images are available at inference. The fitted arrays contain
  two 48 × 48 fields per word with nine integers per cell.
* [Base sources](../run/quality/base-sources.json) show 351 distinct
  contributing photographs across 64 entries. [Lesson sources](../run/quality/lessons-sources.json)
  show 87 distinct contributors chosen from the 128 allowed photographs.
  Every lesson term has at most eight eligible examples. Each mode mixes
  three sources and modes can reuse a source. These fits retain source
  resemblance. The logged differences to each aligned input do not prove
  generalization or rule out memorizing a distinctive pattern.
* Sample a mode and perturb color using the local dispersion and a
  correlated illumination field. Infer a separate background by pooling
  low-support colors. Position subjects from their extents and the
  previously learned pointing directions. Syntax and scale formulas
  are programmed. The same [geometry renderer](../discovery/geometry.py)
  draws manually written and generated coordinates. The original programs
  matched both before and after adding the new entries on all 256 trials.
  [Shared weight hashes](../run/quality/retention.json) stayed identical.
  These checks establish parameter retention only.

### Image statistics

| Subset | Flat area before → after | Fine contrast before → after | Grid ratio before → after |
|---|---:|---:|---:|
| 256 original | 41.9% → 11.7% | 2.98 → 3.26 | 1.93 → 2.72 |
| 64 new | 41.9% → 11.3% | 2.86 → 3.51 | 1.97 → 2.56 |
| 200 pairs | 56.9% → 17.0% | 3.47 → 3.83 | 1.86 → 2.76 |
| 400 COCO validation photos | 6.0% | 10.20 | 1.01 |

The photos are a scale reference, separate from DreamLite2. The higher
grid ratio is a regression. It indicates stronger changes across codec
boundaries than inside the 4 × 4 tiles. On original terms, the 95%
interval for the change in flat area is −33.4 to −26.9 percentage points,
while the grid ratio rises by 0.72 to 0.87. These descriptive statistics
cannot measure whether an object is recognizable. See [definitions](PROTOCOL.md),
[paired estimates and intervals](../run/quality/report.json),
[all measurements](../run/quality/stats.npz) and
[validation IDs](../run/quality/validation.npz).

### What the decoder loses

In a [separate diagnostic](CEILING.md), bypass language, supply true RGB
from 120 additional validation photos and reconstruct through the common
renderer. Mean PSNR at 96, 192 and 256 input pixels was 22.67, 24.95 and
27.10 dB. The final codec alone scored 29.14 dB. At 192 the fine contrast
was 5.42, compared with 10.73 in the source photos. Both the representation
and the use of color averages are plausible sources of lost detail.
[Reconstruction results](../run/quality/ceiling.json) ·
[Per-photo data](../run/quality/ceiling.npz).

A [learned 5 × 5 filter](FILTER.md) estimates a residual from nearby
pixels, local contrast and position in the tile. The 12 small regressions
use symmetric orientations and signed coefficients quantized in units
of 1/4096. Their sums are zero so constant colors survive. A corrected
edit can change pixels within two pixels of any block changed by the
original renderer. The correction is explicit in the scene's `readout`
field. It defaults to off.

On the next 120 independent validation photos the filter raised 192-input
PSNR from 25.13 to 25.50 dB, a paired improvement of 0.374 [0.349, 0.399].
The 256-input change was +0.676 [0.617, 0.736]. For generated original
terms it reduced the grid ratio from 2.72 to 0.92 but reduced fine contrast
from 3.26 to 2.52. On the synthetic smooth-background control the
unfiltered within-tile differences can approach zero, making the grid
ratio unstable. [Filter estimates and intervals](../run/quality/filter/results.json)
include that failure. [Reconstruction measurements](../run/quality/filter/reconstruction.npz)
and [all prompt measurements](../run/quality/filter/stats.npz) are available.

**Next priority.** Learn which contours belong together across different
observations, using motion and repeated pointing to separate a subject
from its context. Test whether changing the sampled pose preserves those
relationships. Increasing resolution and removing grid artifacts alone
cannot address the repeated geometry and wrong subjects.

## Reproduce the fit

Use a separate clone. Training commands overwrite the experiment outputs.
Follow [the earlier cache instructions](../discovery/README.md#reproduction-and-costs)
through `discovery.corpus` and keep the first six training shards, two
validation shards and frozen shared weights. The repository's data scripts
also use PyArrow and orjson. The report can use the published validation
statistics. The last command needs Playwright and Chromium. Run from
`latent_programs/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m quality.data
python3 -m quality.fit
python3 -m quality.render
python3 -m quality.report
python3 -m quality.ceiling
python3 -m quality.collect
python3 -m quality.solve < run/quality/filter/training.json | cmp - run/quality/filter/weights.json
python3 -m quality.validate
python3 -m quality.inspect
python3 -m quality.check_browser
```

The [ledger](../run/quality/ledger.json) records commits and costs.
Runpod fit the small correction from aggregate statistics. The worker
stopped within 64 seconds at a list rate of $0.14/hour, approximately
$0.0025 in active compute. Other work used the cloud CPU.
