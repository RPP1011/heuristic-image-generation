# From motion in video to editable regions in images

**The images remain well below [DreamLite2](https://huggingface.co/papers/2612.12225).**
The model learned a weak cue to common motion. It grouped large regions
that can be moved by hand. The cue failed its controlled test of finding
the requested subject in a new photo. Many drawings still show fragments
or a nearby object. Human annotation stays deferred under the
[visual requirement](../quality/PROTOCOL.md). The [original goals](../discovery/PROTOCOL.md)
remain open.

[First six images at full size](../run/affinity/edits.png) ·
[All 80 subjects compared at seed 1049](../run/affinity/comparison.png) ·
[Protocol](PROTOCOL.md) · [All evidence and weights](../run/affinity)

![First six examples before and after moving the largest inferred region](../run/affinity/edits.png)

## Generate and edit

From `latent_programs/` in Python 3.12, with the published weights, no
training data or server required, run

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m affinity.generate 'boat above cat' --seed 23 --out drawing
python3 -m discovery.editor --state drawing/state.json --png replay.png
cmp drawing/image.png replay.png
python3 -m affinity.inspect
python3 -m unittest affinity.test_affinity
```

Open `cache/affinity/scenes.html` locally. Choose one of 520 scenes or
import a scene JSON. Select a foreground cell, choose **Move region**
and drag the highlighted cells. You can also change the coordinates
numerically, reshape one cell with the corner handles, move a parent,
or edit a shared motif. Save the PNG or the coordinates for replay.
The first editor scene is airplane at 1049. The archive and the figure
above follow a different, fixed order of anonymous IDs.

The same decoder accepts hand-written programs. An author can assign
the same integer to two cells within a parent and move them together.

```python
from affinity.generate import plan, translate
from discovery.geometry import decode, written

z = written()  # no planner or encoder
z["groups"][0]["regions"] = [7, 7]
manual = decode(translate(z, 0, 0, 6, -8))

g = plan("boat above cat", 23)
moved = translate(g, 1, 0, 8, -6)  # group 1, region containing cell 0
assert g["groups"][2] == moved["groups"][2]
image = decode(moved)
```

Each ID binds a set of explicit cells in one parent in one pose.
It controls their common brightness variation and which coordinates
move together. The editor writes into the actual scene. The decoder
draws the resulting coordinates, colors and gains. No correspondence
between identically numbered regions in different poses is assumed.

In [the frozen edit test](EDITS.md) every edit changed the image.
No changed pixel fell outside the union of old and new bounds rounded
out to codec tiles. Other cell coordinates stayed fixed. But the largest
region contained a median **77.5%** of foreground cells, with a median
of five regions per first subject. In 16 images it was the entire
subject. The median edit changed 15,228 of 65,536 pixels. Gaps can open
where a region moves. These are coarse handles. The held-out test of
preserving a visible sibling across views still needs to pass.

[Every edit](../run/affinity/edited.zip) ·
[Per-image membership and changed pixels](../run/affinity/edits.json) ·
[Browser checks](check_browser.py)

## Check every full image

| Set | Frozen sheets |
|---|---|
| 64 original and 16 lesson terms | [1049](../run/affinity/singles-0.png) · [2671](../run/affinity/singles-1.png) · [3943](../run/affinity/singles-2.png) · [5821](../run/affinity/singles-3.png) |
| 100 pairs, both directions | [1–25](../run/affinity/pairs-0.png) · [26–50](../run/affinity/pairs-1.png) · [51–75](../run/affinity/pairs-2.png) · [76–100](../run/affinity/pairs-3.png) |
| Native 256 × 256 | [All 520 PNGs](../run/affinity/images.zip) · [Prompts, seeds and IDs](../run/discovery/key.json) · [New image hashes](../run/affinity/manifest.json) · [Previous 520](../run/contours/focus/images.zip) |

Compare with [Figure 1](https://arxiv.org/pdf/2612.12225#page=2) and
[Figure 3, final column](https://arxiv.org/pdf/2612.12225#page=7).
A chair at 1049 has separate slats. A bird at 2671 has a head, beak
and contrasting plumage. At 5821 the mouse has become a computer
setup. At 1049 the orange looks like a train. The phone draws nearly
the same shape for all seeds. The zebra usually lacks its head and
legs. The new tree at 5821 includes a hard rectangular edge. These
are examples of recurring problems across the sheets. In the paired
scenes the directions reverse while unrelated fragments float against
diffuse backgrounds. There is no convincing shared surface, lighting,
material detail or anatomical continuity comparable with the paper.
The parser failed [all 32 reference attempts](../run/affinity/reference-results.json).
The [eight input strings](../quality/reference.json) include three full
captions and five reconstructions from visible fragments. No replacement
prompts or viewer judgments were used.

| Full images | Flat area, prior → new | Fine contrast | Coarse contrast | Grid discontinuity ratio |
|---|---:|---:|---:|---:|
| 256 original | 11.33% → 11.04% | 3.43 → 3.64 | 9.86 → 10.59 | 2.62 → 2.54 |
| 64 lessons | 9.85% → 9.54% | 3.44 → 3.71 | 9.91 → 10.78 | 2.60 → 2.53 |
| 200 compositions | 15.16% → 13.86% | 3.88 → 4.22 | 9.92 → 10.51 | 2.84 → 2.77 |
| 400 separate COCO photos | 5.99% | 10.20 | 21.64 | 1.01 |

Fine contrast increased and the grid is slightly less apparent.
The average number of distinct normalized silhouettes per term stayed
at 2.99 out of four. Average pairwise Jaccard distance fell from .334 to
.301, a change of −.032 [−.054, −.011]. All comparisons use the
[previous defocused condition](../contours/FOCUS.md). Both inferred
support and material pooling changed. These statistics cannot establish
recognizability or attribute a change to a particular component.
[Per-image features](../run/affinity/stats.npz) ·
[Paired estimates](../run/affinity/report.json)

## What did the motion model learn?

Use ten RGB frames apiece from 32 earlier OVIS training videos. Follow
a four-pixel grid with forward and backward Lucas–Kanade tracking.
Remove the dominant similarity transform. Sample pairs with similar
or differing residual motion in matched distance bins. The fit used
127,678 samples of each type, including possible repeats. A regularized
linear discriminant predicts agreement using two scales of color,
texture, shared motif histograms and contrast along the intervening
path. The [weights](../run/affinity/weights.json) are integers in
units of 1/4096. The [training inputs to the solver](../run/affinity/moments.json)
weight clips equally and then eligible bins equally within each clip.

On the other 32 clips, 31 had usable comparisons. Clip `8466eeb2` had
none. The probability of scoring a coherent pair above a contrasting
one within a clip and distance bin was .511 [.482, .537] for color,
.532 [.506, .558] for five endpoint features and .587 [.564, .612]
for all twelve. The full score improved by .055 [.037, .074] over
endpoints. The target is inferred motion. Texture affects tracking,
and independently moving surfaces can coincide in speed. This provides
no new evidence of recovery after occlusion.
[Counts and AUC by video](../run/affinity/motion.json)

## Does this locate the named object in a new photo?

Probe six positions along each timed stroke. Combine the strongest
three votes at each site with two candidate partitions inferred from
RGB and a distance penalty. Relax the estimates across similar colors.
On a disjoint COCO shard, freeze [all five predictions](../run/affinity/proposals.npz)
before accessing masks. Among 2,932 photos, 2,093 supplied 3,616
photo-word queries across all 80 words. The exact-name, area-filtered
evaluation joined 2,357 to non-crowd polygons in 1,719 photos for 64 words.
Use the union of matching instances, so the test can reward grouping
several instances at once.

| Condition | Intersection over union | Precision | Recall | Centroid hit |
|---|---:|---:|---:|---:|
| Previous timed stroke | .3201 | .5353 | .5244 | .6376 |
| Expanded procedure, motion score removed | .3294 | .5222 | .5575 | .6334 |
| Endpoints alone | .3337 | .5089 | .5900 | .6288 |
| Reversed full score | .2941 | .4852 | .5143 | .5899 |
| Full score | .3295 | .4967 | .5997 | .6342 |

**The attribution test failed.** The gain over the prior method was
.0094 [.0053, .0136]. Removing motion scoring left essentially the same
overlap, a difference of .0001 [−.0032, .0033]. The full method trailed
endpoints by .0042 [.0022, .0062]. Versus the prior, recall rose 7.53
percentage points while precision fell 3.86 points. Expansion explains
much of the increase in coverage. The prespecified full method stayed
in the generator. [All estimates](../run/affinity/localization.json) ·
[All matches](../run/affinity/matches.json)

[Exploratory follow-up](DIAGNOSIS.md) after looking at the results found
that **433 of 564** matches with overlap below .10 had at least one
stroke point inside the requested object. Of 2,357 matches, 1,298 had
at least half their stroke weight inside. Their mean overlap was .438
[.425, .451], versus .183 [.170, .195] in the other 1,059. These are
descriptive splits, sensitive to size, ambiguity and strokes that follow
a boundary. Counts refer to individual matches. All photo estimates
average matches within each photo first. All 95% intervals use 4,000
bootstrap draws with seed 734721 over photos, clips, terms or pairs.
[Pointer results](../run/affinity/diagnostic.json) ·
[All measurements](../run/affinity/pointers.json)

## How the model generates a scene

1. Retain the [frozen split](../run/discovery/challenge.json) of 6,060
   eligible training photos and 128 lesson photos. Use timed speech
   and pointer traces to estimate support. For each word consider up to
   20 prioritized observations and form modes of three independent
   photos. Register their silhouettes and brightness by the earlier
   [bounded alignment](../contours/fit.py).
2. Score adjacent foreground cells in each aligned view with the
   shared motion predictor. Merge neighboring cells using agreement
   across views and a size-dependent bound, then merge small fragments.
   Pool material parameters over each resulting region using confidence
   and detail energy. All three views have positive mixing shares
   (.070 to .831). Reduce opposing edge responses. The merge rule,
   mixing formulas and rendering procedures are programmed.
3. Store a 48 × 48 field of nine signed bytes per cell, a 16-bit region
   index per cell, and a 32 × 32 environment field of eight bytes per
   cell. This is substantial per-mode memory. The [base model](../run/affinity/base.npz)
   has 379 modes from [567 source IDs](../run/affinity/base-sources.json).
   The [new entries](../run/affinity/lessons.npz) have 96 modes from
   [109 of 128 IDs](../run/affinity/lessons-sources.json), six to eight
   contributors per term. [Shared hashes](../run/affinity/retention.json)
   and all 256 original programs were unchanged after adding the lessons.
   Naming accuracy remains unknown.
4. Draw once from the learned parameters for each word and seed.
   Realize color, orientation, shared exposure, region brightness
   and background in the editable program. The earlier
   [spatial coefficients](../run/discovery/spatial.json) determine
   direction. The placement rule uses sampled extents. A single
   [renderer](../discovery/geometry.py) draws all programs. Rendering
   needs no photos, masks, search or reader.
5. [Source resemblance](../run/affinity/resemblance.json) remains a risk.
   Map all 720 subject occurrences back to the canonical grid and
   compare the foreground to all three contributors. Closest mean
   absolute RGB error, averaged by word on a 0–255 scale, was 42.24
   [41.03, 43.47] before registration and 30.37 [29.41, 31.38]
   after. The smallest registered error was 16.09. Pooling and
   quantization alone cannot rule out memorization.

**Next priority.** Identify which stretch of a gesture follows the
named object, especially when it visits several surfaces. Test a
competing explanation based only on object scale. Hold the generator
fixed when separating mistakes in reference, boundary and rendering.
Keep all words and seeds.

## Reproduction and costs

In a separate checkout, follow the [previous staging instructions](../contours/README.md#reproduction-and-cost)
through the defocused baseline. Keep the original caches, narration
files, OVIS metadata, training weights and annotation archive. The
[new split](../run/affinity/split.json) records the clip paths, IDs
and hashes for shard 7 and the timed narratives. The last command uses
Playwright and Chromium. Refitting overwrites outputs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m knowledge.fetch ovis --limit 32 --workers 4
python3 -m affinity.data
python3 -m affinity.motion
python3 -m affinity.solve < run/affinity/moments.json | cmp - run/affinity/weights.json
python3 -m affinity.validate
python3 -m affinity.localize
python3 -m affinity.fit
python3 -m affinity.score
python3 -m affinity.render
python3 -m affinity.report
python3 -m affinity.audit
python3 -m affinity.edits
python3 -m affinity.diagnose
python3 -m affinity.inspect
python3 -m affinity.check_browser
```

[Ledger and freeze commits](../run/affinity/ledger.json) ·
[File digests](../run/affinity/hashes.json). Runpod solved the linear
coefficients from aggregate statistics. Active compute was estimated
at $0.00065. The worker was explicitly stopped and verified exited.
Local replay matched byte for byte. All image processing ran on the
existing Cloud CPU.
