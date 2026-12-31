# What the weight inspection shows

**Much of the wrong object is already encoded in the pose.** The local
detail code also damages the image. The two problems need separate fixes.
This [audit](WEIGHTS.md) keeps the previous, bounded and regrouped models
frozen. It covers all 80 nouns and 475 poses per model. These are
development results. None of the measures below is recognition accuracy.

[Inspect weights offline](../run/consensus/weights.html) ·
[See where the three observations agree](../run/consensus/agreement.png) ·
[Full study](README.md) · [All per-pose measurements](../run/consensus/weight-rows.json)

![First six single subjects with controlled changes to the stored weights](../run/consensus/weights.png)

The requested hat still looks like a vehicle with the neighbor table
disabled. The tree contains a person, the skateboard includes its rider
and the bus is still recognizable with all fine pattern gains set to zero.
The outlines alone show how the rider and board have become one region.
The RGB8 column bypasses the final codec on the entire scene. The other
interventions hold opacity, placement and background fixed. Each example
is the original draw from the regrouped model at left, followed by the
same draw with the indicated change.

## Where the word enters

The generator has no deep network. A single template or a single filter
is insufficient to describe a word. During learning a filter, gesture and
boundary procedure help select support. Observations then form pose
parameters. At generation the prompt and seed select a pose and its
values become editable scene coordinates. The decoder receives the
coordinates. It cannot look back at the word and correct an earlier
mistake.

We [reconstructed](filters.py) all 80 filters from the 96 × 96 shared
[precision matrix](../run/recurrence/weights.json), the mean and
the per-word moments. If the observed mass is n, the estimate mixes
in 12 / (12 + n) of the common pattern. The median mixing fraction
is 23.9% for the original words and 70.8% for the lesson words. These
are values *before* whitening and generic subtraction. The actual
structural response uses 1.5 times the word direction minus 0.75
times the generic direction. During training the encoder removes
the observation's own contribution. Here we use the full weight
on separate photos.

The table gives the probability in percent that a random target site
scores above a random site on another labeled category in the same
image. Exclude overlap, give ties half credit and average mentions
within a word before averaging words. Generic uses the common direction,
exchanged uses the next word alphabetically within the split, and
specific subtracts the generic response from the full response. The
next three controls zero only the indicated feature group. Diagonal
zeros all off-diagonal precision weights. We apply these interventions
before any gesture, clipping or spatial segmentation.

| COCO train shard | Eligible mentions | Generic | Exchanged | Actual | Specific | No orientation | No contrast | No relative light | Diagonal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [13](../run/consensus/recurrence-filters.json) | 1,726 | 51.95 | 50.66 | 60.84 | 61.21 | 56.99 | 58.75 | 60.43 | 54.86 |
| [16](../run/consensus/coherence-filters.json) | 1,823 | 50.47 | 48.41 | 60.24 | 61.09 | 55.04 | 59.53 | 60.24 | 54.71 |
| [14](../run/consensus/extent-filters.json) | 1,757 | 50.87 | 48.88 | 59.95 | 59.24 | 55.31 | 58.67 | 60.08 | 55.33 |

Orientation mattered on all three panels. The gain over removing
orientation was 3.85 [0.88, 6.62], 5.20 [2.82, 7.41] and 4.64
[2.51, 6.95] percentage points. The paired 95% intervals for
relative light all included zero. Against *all* non-target sites the
actual scores reached 75.15%, 74.60% and 74.92%. Distinguishing one
object from another is harder than finding prominent structure.

Of 8,090 original mentions, 1,209 lacked a usable target mask and 1,575
more lacked a usable competitor. The 16 lessons receive no accuracy
score. We recorded responses for all 10,568 mentions, including
lessons. The three original channels on shard 13 differed from the
earlier archive at 312 out of 10,543,104 entries, all by one unit of
1/4096. The eight-channel replay was used consistently. See the
[hashes](../run/consensus/filter-hashes.json), [actual directions](../run/consensus/filters.npz)
and [scoring code](activation.py).

## Which observation dominates?

In the regrouped fit the base color mixture is fixed at roughly
54%, 27%, 19%. The average fine-detail weights are 61.5%, 22.9%, 15.6%.
The signed gradient cosine of the fused surface with each of its own
inputs is 0.908, 0.348, 0.238. This strong preference for the first
observation comes from the programmed mixing rule. The data did
not establish that this observation was more reliable. On the original
379 poses, points in the first observation land on the named category
54.40% of the time versus 54.34% for the mean of the other two.
The paired difference is 0.06 [−2.65, 2.87] percentage points, with
missing labels receiving no credit. This does not prove equivalence.

After registration the average pairwise correlation of fine grayscale
residuals inside the regrouped shapes is just 0.003 at a blur radius
of one pixel and 0.068 at nine pixels. A location on the right
category can still be the wrong part. Different instances can have
different textures even where parts do correspond. Agreement at
these scales is weak evidence for transferring fine detail.

## What gets lost in the code?

The [replay](weights.py) regenerated all 1,425 foreground tensors
exactly. Each 48 × 48 cell stores a motif ID, three color levels,
three signed gains, opacity and dispersion. Each occupied cell uses a
learned 4 × 4 motif. Region IDs and mesh nodes are separate. We
compared the input to quantization with the continuous tile rendering,
the final codec and several changes to the stored parameters.
All comparisons use sites with opacity at least 16 out of 31 before
scene placement. Averages give each pose equal weight within a word.

| Fit | Motif choices changed by votes | RGB error before final codec | After codec | After codec without votes | Gradient cosine with votes | Without votes |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 61.0% | 8.57 | 9.30 | 8.86 | .798 | .821 |
| Bounded | 64.0% | 7.54 | 8.20 | 7.79 | .814 | .838 |
| Regrouped | 64.6% | 7.33 | 7.96 | 7.56 | .815 | .839 |

The [table](../run/discovery/neighbors.npz) learned to predict the
offset and type of the *strongest* of eight nearby patterns
([training target](../assemblies/relations.py)). The
[encoder](../discovery/learn.py) adds all eight neighbors' votes
to every local score with a fixed multiplier of 0.18. That changes
the question the table answers. Removing it improved reconstruction
in all three fits. The regrouped difference in absolute RGB error
is −0.402 [−0.422, −0.380] on the byte scale. The corresponding
change in gradient cosine is +0.0245 [0.0231, 0.0260].

Of 398,835 active cells in the regrouped fit, 87,022 had zero local
gains, 224,662 had maximum absolute local gain one or two and 87,151
had stronger detail. Pool cells within a word for this breakdown.
Votes changed 88.8%, 67.3% and 37.5% of choices respectively.
A changed ID with zero gains can be completely invisible. Votes
zeroed all three gains in 11.0% of the weak group. The exponential
of the motif histogram entropy was 58.8 out of 64 types with votes
and 58.1 without, giving little indication of collapse onto a few
motifs. See the [vote decomposition](../run/consensus/votes.json)
and [full intervals](../run/consensus/signals.json).

## What changes in an actual image?

We [changed](intervene.py) one group of parameters at a time across
all 320 single subjects. Every unmodified render matched the archive
exactly. All local changes stayed within decoder blocks touching
the projected subject. The bypass changes the entire readout including
background. Measure the following effects inside the projected subject.

| Change | Mean absolute RGB difference from ordinary generation | Pixels with any change |
|---|---:|---:|
| Disable neighbor voting and refit gains | 2.94 | 55.9% |
| Zero dispersion | 5.30 | 73.1% |
| Zero motif gains | 7.65 | 81.1% |
| Replace cell colors with a common mean | 26.63 | 98.2% |
| Permute the same cell colors | 36.22 | 98.6% |
| Neutral silhouette | 42.68 | 98.7% |
| Bypass final codec | 4.47 | 94.6% |

[Intervals by original and lesson words](../run/consensus/effects.json) ·
[Individual trials](../run/consensus/interventions.json)

These changes have different magnitudes by construction. They describe
sensitivity, not a percentage of identity explained. The images show
why improving the codec alone is inadequate. The next identifying
test should withhold part of an object and ask whether the remaining
parts predict its position and appearance in another instance better
than a nearby patch or the same parts assigned to the wrong role.
Keep wrong assignments visible and avoid assuming the best-ranked
source has the right geometry.
