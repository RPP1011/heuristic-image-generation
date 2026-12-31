# Learn and edit the surroundings

Change the setting of a generated image while keeping the exact same
subjects, including any edits to their geometry. The model learns how
fine detail depends on coarse structure across 6,060 RGB photos. It
predicts a little more of the missing detail on 2,932 unseen images.
It still draws objects that seem to float in front of a mottled wall.

[Five settings at native resolution](../run/backdrops/guided/native.png)
· [All 80 terms at seed 1049](../run/backdrops/versus.png)
· [Initial protocol](PROTOCOL.md)
· [Follow-up](COHERENCE.md)
· [Costs and commit sequence](../run/backdrops/ledger.json)

## Try it

To [build a standalone editor for your own prompts](STUDIO.md), run
`python3 -m backdrops.studio 'boat above cat' 'boat below cat' --seed 23`
after installing the requirements below. Open `studio/scenes.html`.
Use `python3 -m backdrops.studio --words` for the vocabulary. Each
prompt is generated once per condition, without a gallery or answer
key. The words and the seed suffice. This retains the original grammar.

Build the small inference archive with
`python3 -m backdrops.bundle studio.zip`. The
[clean extraction test](test_studio.py) compares a fresh two-subject
generation with the same command in the repository. No training data,
test prompts or example images are bundled. The
[custom editor check](check_studio.py) covers single and multiple
prompts, navigation and matching the Python decoder.

Use Python 3.12 from `latent_programs/`. Training data is unnecessary for these commands.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.guided 'boat above cat' --seed 23 --out drawing
python3 -m discovery.editor --state drawing/state.json --png replay.png
cmp drawing/image.png replay.png
python3 -m backdrops.inspect
python3 -m unittest backdrops.test_backdrops
```

Open `cache/backdrops/scenes.html` in a current browser. Select a
scene, move a region, and switch between the five backgrounds. The
buttons reset group 1 only. Undo restores the previous state. Switching
scenes resets edits. Save JSON to keep the actual geometry and render
it without a prompt. The download contains the active scene only.
Use `backdrops.mean`, `backdrops.generate`, `backdrops.uniform` or
`backdrops.guided` for fresh generations. The optional `backdrops.direct`
keeps projected 8-bit colors from the guided version. The comparisons
all use the same 5-bit readout.

Here is a small state written entirely by hand. The same decoder accepts
this or any generated scene. The local edit leaves the second component
and its pixels alone. [The tests](test_backdrops.py) include a check
against the general quadrilateral path for the new 4-pixel grid.

```python
from discovery.geometry import body, component, decode, edit, scene

a = component(3, 0, 0, 25, 31, 0, [20, 8, 14], gain=(3, 6, 1))
b = component(4, 46, 0, 22, 17, 12, [8, 16, 7])
z = scene([body(0, 0, []), body(40, 60, [a, b])], 128)
z["readout"] = "rgb8"
changed = edit(z, "one", 1, 0, x=-10, width=13, angle=15)
before, after = decode(z), decode(changed)
assert (before != after).any() and (before[:, 65:] == after[:, 65:]).all()
```

The [browser check](check_browser.py) compared Python and browser state
for five scenes including both vocabularies, pairs and the largest state.
All five backgrounds and direct color matched exactly in state. Maximum
mean absolute PNG difference from Python was 0.029 on a 0–255 scale.
The 6,823-component scene kept a linked region edit through background
changes, undo, JSON download and import.

## What transferred between images

At each resolution, take 1,024 sites per training photo. Each site has
eight neighbor differences and eight contrast-weighted differences.
Transpose the neighborhood when its vertical derivative dominates.
Predict three signed Haar details from these 16 values, within six
contrast ranges. Fit [linear coefficients and residual covariance](solve.py)
to 18,616,320 sites across scales. The [weights](../run/backdrops/weights.json)
use steps of 1/4096 for the means and 1/256 for the covariance factors.
Only luminance enters this fit. The neighborhood, bins, ridge penalty,
orientation rule and quantization are programmed.

The [new split](../run/backdrops/split.json) uses every image in shard 11
of the pinned [photo list](../shards.txt), excluding overlap by ID with
earlier tests, the original training photos and all 128 lessons. Every
method receives the true averages for the next finer level. Bicubic
retains these same averages. Bit savings compare the Gaussian log scores
of the same learned mean with local versus pooled residual covariance.

| Input → target | Bicubic MSE | Learned MSE | Reduction, paired 95% interval | Bits saved per detail, paired 95% interval |
|---|---:|---:|---:|---:|
| 32 → 64 | 188.72 | 186.11 | 2.61 [1.84, 3.30] | 0.572 [0.535, 0.600] |
| 64 → 128 | 138.68 | 133.98 | 4.70 [4.32, 5.06] | 0.774 [0.752, 0.794] |
| 128 → 256 | 104.02 | 99.43 | 4.60 [4.34, 4.84] | 0.923 [0.903, 0.943] |

Both lower bounds are positive at each scale. The [full table](../run/backdrops/generalization.json)
includes constant and reversed predictions. [Per-image scores](../run/backdrops/errors.npz)
include all 2,932 units. This measures one step of luminance prediction
with a supplied coarse image. Generation has no such input. Its errors
can accumulate across levels.

## Generating scenes

The [earlier study](../referents/README.md) supplies subject shapes,
color, motion bindings, word associations and groups of three observations
per mode. The new [fit](fit.py) dilates the estimated subject regions,
fills their interiors by interpolation at 64 × 64 and aligns broad
horizontal color transitions. The estimated transition can be a wall
or an object edge. It carries no measured depth. A float precision error
stopped the first OpenCV remap. The rerun used single precision.

For each mode, pool the three views with weights 43%, 32%, 25%. Store
a 32 × 32 RGB layout and 8 × 8 grids of exterior texture strength for
three scales. The layout uses a 1.21 contrast multiplier. The
[379 original modes](../run/backdrops/base.npz) and
[96 additional modes](../run/backdrops/lessons.npz) use only the earlier
[training](../run/referents/base-sources.json) and
[lesson](../run/referents/lessons-sources.json) sources. No mask, photo,
pointer or source lookup is needed for inference. These are relatively
large learned appearance parameters. A mistaken exclusion can preserve
a blurred shape. Pooling alone cannot exclude memorization.

The [planner](generate.py) averages the layouts for two subjects.
Coarse luminance chooses a common predictor for all color channels.
The mean model uses its prediction alone. The sample model adds
Gaussian innovations correlated within each cell by the learned
factor and modulated by local texture strength. A separate random stream
keeps all subject draws fixed. [Two more versions](guided.py) share
the difference between these fields over 14 steps with constant weights
or with less sharing across predicted color boundaries. Both use 45%
of the original RMS deviation. The maximum mismatch over 520 prompts
before final clipping and motif quantization was 0.00000065.

Each field becomes 4,096 editable cells. Every cell uses the existing
64-motif vocabulary with explicit position, scale, angle, color, gain
and opacity. All conditions use the same geometry decoder. Subject
parameters matched the previous model for all 2,080 new programs.
Adding lessons left [shared and original parameters](../run/backdrops/retention.json)
unchanged. Each of the 256 original programs per condition was identical
with and without lessons. This checks retention of program values.
Blind naming, semantic part persistence and edits in unseen views
remain untested here.

## What the images show

Every row below links to all 520 full images. Each entry gives results
for the original words, lessons and reversals in that order. Flat area
is the percentage of wholly exterior 16 × 16 blocks with luminance
standard deviation below 2. Coherence measures local edge alignment
outside subjects. Higher grid ratios mean more visible block boundaries.

| Condition | Flat exterior % | Exterior coherence | Full-image grid ratio |
|---|---:|---:|---:|
| [Earlier](../run/referents/images.zip) | 24.9 / 18.3 / 24.0 | .739 / .742 / .697 | 2.50 / 2.51 / 2.75 |
| [Mean](../run/backdrops/mean/images.zip) | 11.0 / 6.0 / 7.4 | .740 / .730 / .698 | 2.64 / 2.64 / 3.15 |
| [Sample](../run/backdrops/images.zip) | 2.5 / 0.4 / 0.3 | .392 / .387 / .348 | 2.84 / 2.79 / 2.99 |
| [Uniform](../run/backdrops/uniform/images.zip) | 5.1 / 1.4 / 1.4 | .589 / .584 / .527 | 2.82 / 2.76 / 3.27 |
| [Guided](../run/backdrops/guided/images.zip) | 5.9 / 1.8 / 1.6 | .595 / .589 / .529 | 2.83 / 2.78 / 3.28 |

Guidance increased coherence over uniform sharing by .00544
[.00415, .00680], .00519 [.00238, .00806] and .00278 [.00189, .00371].
Both remain far below the mean-only condition. These are pointwise
paired 95% bootstrap intervals with 4,000 draws, seed 734721. Units
are individual photos above and 64 original words, 16 new words or
100 unordered pairs here. See [regional results](../run/backdrops/coherence.json),
[all rows](../run/backdrops/coherence-rows.json) and full-image analyses for
[mean](../run/backdrops/mean/report.json), [sample](../run/backdrops/report.json),
[uniform](../run/backdrops/uniform/report.json) and [guided](../run/backdrops/guided/report.json).

The [original comparison](../run/backdrops/native.png) exposes the
problem with sampling. Exterior contrast on original terms went from
1.90 to 2.81 with the mean, then to 8.44 with sampling. The extra grain
obscures the outline of the tree. The [five-way comparison](../run/backdrops/guided/native.png)
shows that both sharing rules tame this grain. The bus gains what
look like vertical building edges behind it but still floats. The
tree has a vertical cut through its right side. The mouse looks like
a computer. The hat has no clear brim.

Across [all four seeds and all reversals](../run/backdrops/guided),
airplanes against sky and some striped animals have plausible broad
silhouettes. Clocks and oranges repeat very similar shapes. Small
objects often bring along a person or an unrelated surface. Several
helmet outputs are dominated by the wearer. The new shoe and river
terms have unstable identities. Pair reversals preserve detached
silhouettes and lack shared perspective, scale, shadows and support.
Guidance and uniform sharing look very similar at gallery scale.

**The visual quality requirement fails.** Compare with DreamLite2
[Figure 1](https://arxiv.org/pdf/2612.12225#page=2) and the last column
of [Figure 3](https://arxiv.org/pdf/2612.12225#page=7). Fine fur, contact
with a window seat, directional light on faces and distinct leaves
in a forest have no reliable counterparts here. Texture variation
does little to resolve anatomy, materials or interaction. The grammar
accepts one known term or two joined by a relation. All four variants
rejected all 32 [reference attempts](../run/backdrops/guided/reference-results.json)
each. Three of the [eight descriptions](../quality/reference.json) are
complete, five use the visible fragments. No prompt was shortened at
runtime. No human annotation was requested. The [quality requirement](../quality/PROTOCOL.md)
and all later tests remain open.

## Reproduce the study

Use a separate checkout as these commands overwrite results. Follow the
[earlier staging instructions](../referents/README.md#reproduce-the-fits)
through the referent fit and keep its inferred support cache. Retain
the published previous image archive. Only RGB and IDs enter the new
shard reader. PyArrow is needed to stage it. The browser test uses
Playwright and Chromium at `/usr/bin/chromium`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m backdrops.data
python3 -m backdrops.teach
python3 -m backdrops.solve < run/backdrops/moments.json | cmp - run/backdrops/weights.json
python3 -m backdrops.score
python3 -m backdrops.fit
python3 -m backdrops.render
python3 -m backdrops.report
python3 -m backdrops.paired
python3 -m backdrops.coherence
python3 -m backdrops.gallery
python3 -m backdrops.inspect
python3 -m backdrops.check_browser
python3 -m backdrops.check_studio
python3 -m unittest backdrops.test_backdrops backdrops.test_studio
```

The shared solve used a bounded Runpod CPU worker. Local replay matched
the published weights byte for byte. Estimated compute was $0.00106
through shutdown verification. The [ledger](../run/backdrops/ledger.json)
records the failed start attempt and verified stop. The remaining work
used existing Cloud CPU. [SHA-256 digests](../run/backdrops/hashes.json)
cover all result files except the digest list itself.
