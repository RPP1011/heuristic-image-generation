# Matching the same parts across photographs

A similarity rule learned from video transfers to pairs of photographs.
The category average rose from 5.50% for unchanged coordinates to
9.77% within the main tolerance. The rule also divides generated subjects into
smaller editable regions. The motion test could not distinguish these
regions from ones made with misplaced motion evidence. **Persistent
parts remain unproven. The images remain far below DreamLite2 quality.**

[Generate and move a region](STUDIO.md) · [Frozen design](PROTOCOL.md) ·
[First six scenes](../run/transport/native.png) ·
[First six reversals](../run/transport/reversals.png) ·
[Edit examples](../run/transport/edits.png) · [Cost and failures](../run/transport/ledger.json)

![First six trials in archive order, comparing the three fits](../run/transport/native.png)

## Inspect every generated scene

The first four links per row cover all 64 original and 16 newly taught
terms, in order, at the four frozen seeds. Each pair link covers 25
pairs with both directions. Each archive contains 520 complete 256 × 256
images. The [test definition](../discovery/review.py) maps IDs to prompts.
These are ongoing development comparisons on an established suite.

| Fit | 1049 | 2671 | 3943 | 5821 | Pairs 1–25 | 26–50 | 51–75 | 76–100 | Full images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Earlier fit | [80](../run/recurrence/singles-0.png) | [80](../run/recurrence/singles-1.png) | [80](../run/recurrence/singles-2.png) | [80](../run/recurrence/singles-3.png) | [50](../run/recurrence/pairs-0.png) | [50](../run/recurrence/pairs-1.png) | [50](../run/recurrence/pairs-2.png) | [50](../run/recurrence/pairs-3.png) | [ZIP](../run/recurrence/images.zip) |
| New matches | [80](../run/transport/aligned/singles-0.png) | [80](../run/transport/aligned/singles-1.png) | [80](../run/transport/aligned/singles-2.png) | [80](../run/transport/aligned/singles-3.png) | [50](../run/transport/aligned/pairs-0.png) | [50](../run/transport/aligned/pairs-1.png) | [50](../run/transport/aligned/pairs-2.png) | [50](../run/transport/aligned/pairs-3.png) | [ZIP](../run/transport/aligned/images.zip) |
| New matches and materials | [80](../run/transport/singles-0.png) | [80](../run/transport/singles-1.png) | [80](../run/transport/singles-2.png) | [80](../run/transport/singles-3.png) | [50](../run/transport/pairs-0.png) | [50](../run/transport/pairs-1.png) | [50](../run/transport/pairs-2.png) | [50](../run/transport/pairs-3.png) | [ZIP](../run/transport/images.zip) |

Compare the complete sheets with [DreamLite2](https://huggingface.co/papers/2612.12225),
especially Figure 1 on page 2 and the last column of Figure 3 on page 7.
Use the [reference protocol](../quality/PROTOCOL.md). The paper supplies
a visual reference only. Its pictures never enter training or generation.

* **Shape and detail.** The paper's curled cat has legs that meet the
  body and fur that follows the form. Here, even when an airplane or
  fruit has a plausible outline, internal edges frequently split or
  double. Thin structures, faces and markings break apart. The bus in
  the first six has a recognizable profile. The hat is a jumble of edges.
* **Light, surfaces and setting.** The paper shows sunlight across the
  cat and window seat, faces lit by a shared environment and distinct
  leaves along a trail. Many generated surfaces look mottled, with
  conflicting highlights. Subjects often float over blurred rectangles
  without a contact shadow. Higher contrast makes some seams more visible.
* **Prompt fidelity.** The first tree includes a conspicuous person.
  In the eight-shot rows, objects merge with nearby figures or backgrounds
  and several poses look like fragments of a photo. Small subjects in
  pairs can be hard to distinguish even when their centers are correct.
  Unlike the two pandas resting on a shared branch in Figure 3, the
  generated subjects seldom appear to interact.

The grammar accepts one known noun or two joined by a learned spatial
phrase. All 32 [Figure 3 attempts](../quality/reference.json) in each
of the [alignment](../run/transport/aligned/reference-results.json)
and [material](../run/transport/reference-results.json) runs failed.
These cover three complete captions and five descriptions of visible
fragments, each at four seeds. We made no simplified substitutions.
No human ratings were requested. Nameability, recognition of both
subjects and blind retention after eight examples remain unmeasured.

## How the correspondence was learned

We took 58,444 [tracks](../run/transport/counts.json) from 32 OVIS
training clips. Each example compares a forward and backward consistent
point with a distractor 8–48 pixels away. Target brightness and sometimes
contrast polarity vary. [Features](features.py) include oriented gradients,
relative brightness and color, and gradient energy in nine neighborhoods
at three scales. A [nonnegative fit](solve.py) estimates twelve
[weights](../run/transport/weights.json) from clip-balanced
[moments](../run/transport/moments.json). The full method favors
reciprocal matches then lets nearby cells vote on a displacement.
A control directly picks the strongest destination per cell under
the same positional preference.

We evaluated every ordered pair in the large SPair-71k test split.
The [split](../run/transport/split.json) has 481 image entries, 479
distinct JPEG hashes and no exact hash in the generator training
photos. Hashes cannot rule out re-encodings. The task is conditional
on the benchmark supplying a pair. The matcher saw two full RGB frames
resampled to 128 × 128. No class, crop, box, landmark or flip hint.
[All six fields](https://github.com/RPP1011/Heuristic-Learning/tree/9d126b5/latent_programs/run/transport)
were frozen on a 16 × 16 grid at 1/64 pixel precision before reading the
test annotations. Scoring interpolates displacements at annotated points
and measures error in original target coordinates.

| Method | Within 5% | Within 10% | Within 20% | Full minus method at 10%, percentage points, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Same coordinates | 1.38% | 5.50% | 17.80% | +4.27 [3.27, 5.35] |
| DIS optical flow | 1.84% | 5.53% | 16.65% | +4.24 [3.20, 5.40] |
| Direct learned match | 4.32% | **10.34%** | 23.53% | −0.57 [−0.84, −0.28] |
| Uniform weights with voting | 2.76% | 8.32% | 21.53% | +1.45 [0.95, 1.95] |
| Scrambled descriptors with voting | 1.40% | 5.55% | 18.47% | +4.22 [3.13, 5.43] |
| Learned weights with voting | 3.53% | 9.77% | 23.37% | — |

Tolerance is a fraction of the longer target box side. Average landmarks
within pairs, then pairs within categories, then all 18 categories equally.
The full estimate at 10% is 9.77% [8.03, 11.76] across 12,234 pairs and
88,328 landmarks with no exclusions. Intervals resample categories 4,000
times at seed 734721. Images recur across pairs. Learned weights helped,
but voting reduced precision relative to direct matching. We retained
the planned full method for generation. [All categories and intervals](../run/transport/landmarks.json)
and [every distance](../run/transport/distances.npz) are available.

The optional [viewer](explore.py) opens the complete test in file order.
Click a source point, switch methods and toggle the reference. It verifies
all distances against the saved results. Photos stay in the local cache.
The underlying benchmark is [SPair-71k](https://cvlab.postech.ac.kr/research/SPair/)
by J. Min, J. Lee, J. Ponce and M. Cho, 2019. See also their ICCV 2019
paper *Hyperpixel Flow: Semantic Correspondence with Multi-layer Neural
Features*. This study uses the dataset and its test protocol conventions.

## What changed in the generator

We kept all 475 triples, their reflections and estimated supports from
the [earlier fit](../recurrence/README.md). [Registration](register.py)
combines the earlier silhouette estimate with the learned displacement,
using round-trip consistency and similarity to limit corrections. Adjacent
cells that need different shifts or have different confidence are less
likely to be linked. The second variant uses the same geometry and
estimates broad color and two levels of signed detail separately. Three
different observations contribute with positive weights. Generation
uses only a prompt, seed, fitted programs and the shared renderer.
No observation images or benchmark files ship in the generator.

The [outline change](../run/transport/aligned/report.json) averaged
5.49% [4.87, 6.15] of the union of occupied cells. Changing materials
then changed [zero outline cells](../run/transport/report.json). Fine
contrast rose from 3.85 to 4.26 for original words, 4.11 to 4.56 for
new words and 4.34 to 4.88 for pairs. This measures high-frequency
energy, which can include false edges and noise.

All 256 original programs per variant stayed identical with lessons
enabled. The [shared weights and original poses](../run/transport/retention.json)
stayed fixed. All [100 reversals](../run/transport/geometry.json)
preserved everything except subject translations. All 200 center orders
were correct. Overlap above a quarter of the smaller subject occurred
twice in the previous fit and once per new fit. These are program checks.

### Are the smaller regions meaningful?

Across all poses, [median region count](../run/transport/bindings.json)
rose from 5 to 11 and median largest share dropped from 75.8% to 31.1%.
The mean paired change in that share by word was −38.7 percentage points
[−40.9, −36.5]. The effective count, one divided by the sum of squared
region shares, rose from a median of 1.67 to 5.54.

We [specified a check](MOTION.md) using all 32 reserved OVIS clips,
previously used to evaluate earlier methods. We used all 96 non-overlapping
three-frame histories with a fourth frame available. We [froze partitions](../run/transport/regions.npz)
over each whole frame, with uniform support. We projected regions back
to reference cells by inverting the fitted mean pose shift. Forward and
reverse tracking in the next frame yielded 40,468 eligible hidden sites
out of 110,592 candidates. No triple was skipped. This check uses RGB
tracks, which can fail on occlusion and textureless surfaces.

We hid alternating four-cell square blocks. Mean motion in revealed
cells used Gaussian distance weights with six pixel standard deviation
and six times the weight inside the same region. A shifted control
rolls the displacement and confidence maps by half the image along
each axis. All methods predict the same points.

| Partition | Mean regions | Error in pixels | Within 2 px | Error on 18,792 moving points | Error reduction from switching to full on moving points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial smoothing | — | 1.005 | 88.50% | 1.950 | +0.045 [0.019, 0.068] |
| Previous | 13.0 | 0.995 | 88.58% | 1.921 | +0.015 [−0.015, 0.043] |
| New alignment, previous grouping | 12.4 | 1.003 | 88.31% | 1.941 | +0.036 [0.006, 0.066] |
| Regular grid | 19.8 | 1.046 | 87.85% | 1.989 | +0.084 [0.053, 0.116] |
| Shifted evidence | 24.1 | 0.999 | 88.48% | 1.906 | +0.0004 [−0.048, 0.039] |
| Full | 20.2 | 0.992 | 88.59% | 1.905 | — |

[All estimates](../run/transport/flow.json) use clip means with 4,000
paired clip resamples. [All held predictions](../run/transport/flow.npz)
include the site and clip. Neither population passed the comparison
against every control. This measures interpolation from neighboring
observations. Recovery through occlusion and edits that preserve a
visible sibling in a different view remain separate unsolved tests.

### Why the stronger detail still looks wrong

An [additional check](DETAIL.md) measured signed detail in the
common interior of each training triple. This concerns agreement on
the fitting data. Every pose had common support. The table shows
[means over 80 words](../run/transport/detail.json). The fourth column
compares the two registrations with paired 95% intervals. The last three
columns show the amplitude of the mixed detail divided by the input
amplitude under the new registration, before quantization.

| Scale, px | Earlier cosine | New cosine | Difference | Simple mean | Earlier material | New material |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .0104 | .0026 | −.0079 [−.0093, −.0063] | .579 | 1.005 | 1.182 |
| 3 | .0420 | .0132 | −.0288 [−.0325, −.0252] | .584 | .978 | 1.143 |
| 9 | .1067 | .0623 | −.0444 [−.0507, −.0382] | .610 | .920 | 1.048 |

Uncorrelated detail would leave about .577 after averaging. At one
pixel, the three photos are almost there. The new material amplifies
the signal even though the edges line up less well at every scale.
The photo correspondence gain is insufficient reason to replace
the earlier registration. The next useful test is to fit a shared
outline separately from view-dependent detail and measure how well
it predicts a fourth observation before increasing contrast.

### Moving the geometry by hand

The [edit script](edits.py) moved the first subject's largest region
eight local pixels right and six up. In [520 trials](../run/transport/edits.json)
every edit changed pixels, with no changes outside the union of
the old and new bounds rounded to four-pixel cells. The median edit
moved 263.5 cells and changed 7,104.5 pixels. This measures edit
locality within a program. [All eight-shot trials before and after](../run/transport/lessons.png)
and [every edited image](../run/transport/edited.zip) are available.

We tested the browser on a fresh scene and five frozen scenes,
including a reversal. A six-pixel region move survived material
switches, undo and JSON reload. The programs matched the Python
decoder exactly. Mean absolute color differences between browser
and Python renders stayed under 0.10 on a 0–255 scale.

### Failure log

The [first generation run](https://github.com/RPP1011/Heuristic-Learning/tree/ed3045d/latent_programs/run/transport)
kept aligned RGB in unsigned bytes. A negative residual then wrapped to
a bright value. The mean brightness of a checkerboard rose from 50 to
161.36. We preserved both failed archives, all edits and the initial
video partitions. We [fixed the types](https://github.com/RPP1011/Heuristic-Learning/commit/e820b50)
before any withheld motion scores. Lab receives byte RGB. Warped samples
use floats before filtering and subtraction. The checkerboard now
retains its mean. We regenerated all poses, images and edits and froze
[corrected clip partitions](https://github.com/RPP1011/Heuristic-Learning/commit/fed2864)
before measuring withheld motion. Landmark fields and the learned
weights were independent of this rendering path.

## Source resemblance and reproduction

Across all 720 generated subject instances, we measured the closest
of three contributing observations using mean absolute RGB error
inside each high-opacity pose. Averaged by word, error was 39.80
before and 29.16 after registration for the [new alignment](../run/transport/aligned/resemblance.json).
It was 40.29 and 28.80 for the [new materials](../run/transport/resemblance.json).
Some results remain close to a single contributor. These figures
establish neither independence from training photos nor recognition.

The [portable generator](STUDIO.md) needs only the fitted weights and
code. To rerun the study, work in a separate checkout from
`latent_programs/` on Linux with Python 3.12. The following commands
overwrite generated outputs. Stage the [prior RGB, narratives and
supports](../recurrence/README.md#reproduce-the-study) through
`recurrence.propose train`. Keep the committed membership lists,
prior fits, frame paths, spatial grammar and background programs.
Use PyArrow for staging, DejaVu Sans for the figures and, optionally,
Playwright with Chromium at `/usr/bin/chromium` for editor tests.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m knowledge.fetch ovis --limit 32 --workers 4
python3 -m transport.data
python3 -m transport.learn
python3 -m transport.solve < run/transport/moments.json | cmp - run/transport/weights.json
python3 -m transport.predict
python3 -m transport.fit
python3 -m transport.score
python3 -m transport.motion
python3 -m transport.flow
python3 -m transport.bindings
python3 -m transport.detail
python3 -m transport.render
python3 -m transport.report
python3 -m transport.edits
python3 -m transport.lessons
python3 -m transport.audit
python3 -m transport.explore
python3 -m transport.check_matches
python3 -m transport.check_browser
python3 -m unittest transport.test_transport
python3 -m transport.bundle generator.zip
```

Open `cache/transport/scenes.html` for all 520 editable scenes and
`cache/transport/matches.html` for all 12,234 test pairs. The viewer
uses a recent browser with DecompressionStream support. For download
integrity see [SHA-256 hashes](../run/transport/hashes.json) and
[run history](../run/transport/ledger.json). The only Runpod job
received anonymous moments and a standard-library solver. Local
replay produced identical bytes. The worker was verified exited.
Estimated active compute cost was below $0.002.
