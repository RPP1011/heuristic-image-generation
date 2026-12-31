# Drawing from spoken words

Type a term or join two with a spatial phrase. The generator writes an editable
program and renders it at 192 × 192. **The images are still blurry.** The
experiment supports learning local visual structure. It does not establish
recognizable whole objects or reliable tracking through occlusion.

![Fixed word prompts and controlled changes](../run/assemblies/prompts.png)

## Try it

Run from `latent_programs/` with Python 3.12. The published weights are enough.
All generation runs locally. No account, training data, neural network or GPU
is required.

```bash
python3 -m pip install -r assemblies/requirements.txt
python3 -m assemblies.browser
python3 -m assemblies.generate 'boat above water' --seed 23 --aligned --blend --out drawing
python3 -m assemblies.generate --read drawing/state.json --out replay
python3 -m assemblies.generate --read run/assemblies/by-hand.json --out manual
python3 -m assemblies.generate --words
python3 -m unittest assemblies.test_generator
```

Open `cache/assemblies/studio.html` locally for the interactive version. The
browser embeds the aligned weights, 256 sets of random choices per slot and
the same decoding equations. It defaults to blending. It exports PNG and
editable JSON. The Python CLI accepts arbitrary nonnegative seeds, defaults
to the unregistered fit and uses separated regions unless asked to blend.
Use `--aligned` to match the browser. Five parity cases produced identical
JSON and mean pixel differences under 0.0001 on a 0–255 scale. Floating point
rounding can differ. The [browser check](check_web.py) also exercises edits,
an unknown term, narrow-screen width and the blind review flow.

**Grammar.** Use a single learned token such as `elephant` or two such as
`a bird left of a train`. Other connectors are `right of`, `above`, `below`,
`beside`, `next to` and `and`. The parser supplies the rough arrangement.
Within each region, the sampler supplies learned colors and local patterns.
The 1,026 terms include function words, attributes and scene words. They
are not 1,026 confirmed object concepts. Unsupported phrases produce an
error. Free-form descriptions, counts and arbitrary attribute binding are open.

## Read and edit the program

Every group contains a center in four-pixel scene cells, a side length in
the same units and a list of local occurrences. A generated group has 121
occurrences on a 24 × 24 field. A node is
`[x, y, type, r, g, b, dr, dg, db]`. Its first two coordinates place a 4 × 4
window. Its 6-bit type selects a zero-mean, unit-RMS pattern. The next three
values set the RGB5 mean and the last three set signed amplitudes in −16…16.
A type-specific RGB shift in `shared` affects all uses of that type.
Overlaps use a fixed separable [1,3,3,1] window. Each group expands by cubic
interpolation. Smaller fields feather at their edges. Optional blending uses
normalized squared-sine weights across overlapping groups. The shared
[codec](../codec.py) quantizes each 4 × 4 output tile into RGB5, a pattern
from the frozen 256-entry book and a gain. This is the only final renderer.

[Write two occurrences by hand](../run/assemblies/by-hand.json). Change
`groups[0].nodes[0][3:6]` to `[10,27,16]` or set
`shared["12"] = [-16,15,12]`. The first edit changed 1,856 pixels on the
left and zero on the right. The second changed 1,856 on each side. Moving
the first parent up six cells changed 4,608 on the left and zero on the
right. This checks addressability. The author chose the grouping.

![Scope of manual edits](../run/assemblies/edits.png)

## Learning and sampling

1. Collect RGB-only 16 × 16 windows on jittered grids in 19 MOVi-E train
   clips, 32 OVIS training clips and eight uCO3D preview sequences. Follow
   them through three observations by DIS flow. Keep tracks with initial
   luminance SD above 9, forward/back error below 1.5 px, final windows
   inside the frame and correlations above 0.7 and 0.6 against the first
   window. Pool standardized 4 × 4 block means along each of 67,139
   overlapping tracks. Reduce to 512 weighted clusters locally. On a
   bounded Runpod CPU, fit 64 spherical centroids for 15 rounds and a
   separate six-coefficient motion predictor from the RGB flow Gram matrix.
   [Statistics](../run/assemblies/statistics.json) and [weights](../run/assemblies/trained.json)
   permit an exact replay. A motif is a signed pattern, often just an edge.
2. Use only the fit and revision sources of the [narration study](../concepts/README.md).
   There are 311,147 term observations in 13,349 training photos. For every
   token in at least 12 sources, compare up to 640 pointer-centered crops,
   allowing horizontal reflection. Score similarity by normalized coarse
   lightness, gradients and chroma, with a center-contrast preference.
   Form three disjoint groups of four distinct sources per token. The aligned
   arm registers each group twice against its common mean with displacement
   limited to three cells. Store two signed byte fields per mode, four times
   the mean and four times the half-difference between the two pair means.
   No single-source field, crop, source ID or sidecar is used at inference.
   Only 12 sources directly contribute to a term's three modes. This is a
   serious limit on within-term diversity.
3. At 193,762 interior teaching points, hide all eight disjoint surrounding
   windows. The target is the strongest signed motif response in that ring,
   encoded as one of 8 offsets × 64 types. The predictor only sees the
   center and optionally the word. Count conditional outcomes given a word,
   center type, local luminance/contrast/warmth bin or gradient bin. Smooth
   toward the empirical prior with 250 pseudo-observations for a word and
   600 otherwise. Sum log likelihood ratios plus log prior and normalize.
   No target coordinates enter the predictor. This tests a **fixed window
   task**. The model does not discover where a semantic part starts or ends.
4. Draw a mode with weights 0.55, 0.30, 0.15, then add a uniform signed
   coefficient in [−0.6,0.6] times the variation field. Before rounding,
   each source contributes between 10% and 40%. Sample reflection, boost
   contrast and sharpen. For each overlapping node, score the 64 patterns
   by luminance projection plus 1.5 times a contrast-weighted average of
   nearby log likelihood ratios at the corresponding signed offsets.
   Quantize the winning type and fitted RGB coefficients. Word-specific
   layout weights and motif links are learned. The grammar, addressing,
   filters, mixture schedule and thresholds are programmed.

## Evidence and decision

The [protocol](PROTOCOL.md) records the original tests and exploratory
additions. Previously used evaluation photos are held out of fitting, but
are not a fresh benchmark for the entire repository. No CLIP score entered
training, sampling, selection of examples or model revision.

### What can a frozen reader recognize?

We gave [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523)
128 images, one for each of two seeds (23, 71) and every supported single-token
COCO category. The reader ranks all 64 texts of the form “a photo of a …”.
Sixteen categories were excluded, including multiword expressions. Pairwise
is the probability that the target beats a uniformly selected different
category. The same reader scores all conditions. The final two rows use
the two largest available masked validation examples per category to
select crops for diagnostic input only.

| Input | First of 64 | Top five | Pairwise |
|---|---:|---:|---:|
| Chance | 1.6% | 7.8% | 50.0% |
| Earlier signed response | 2.3% | 12.5% | 53.8% |
| Four-source modes | 10.2% | 25.8% | 71.2% |
| Aligned modes | 10.2% | 28.9% | 71.3% |
| Aligned, no neighbor votes | 9.4% | 25.8% | 69.4% |
| Aligned, zero motif amplitude | 4.7% | 19.5% | 64.0% |
| Aligned, scrambled positions | 1.6% | 5.5% | 56.3% |
| Photo through motif representation | 14.8% | 34.4% | 72.0% |
| Observed photo grid | 52.3% | 77.3% | 92.8% |

![Fixed diagnostic comparisons](../run/assemblies/comparison.png)

Aligned top-one was 13/128, a gain of 7.8 percentage points over the old
decode (95% paired category bootstrap +0.8 to +14.8). Pairwise gain was
+17.5 points [+8.5,+27.0]. Spatial scrambling cost 15.0 points [8.0,22.0].
The gain over removing neighbor votes was 1.9 points [−0.1,+4.0] and over
unregistered modes 0.06 [−3.1,+3.4]. These two additions lack clear independent
support for generation. The old filter used a different resolution and a
different model. The matched ablations are more informative about mechanism.

Only airplane, microwave and skateboard ranked first at both seeds. Sink,
spoon and handbag were among the poorest ranks. Even the re-encoded photo
row loses most recognition compared with the observed grid. In a follow-up,
keeping just the central half by area gave 9/128 first choices, keeping
only the outside gave 2/128. The outside still achieved 60.5% pairwise.
The split is geometric. Context can still explain much of the score.
There are **no human recognition results**. The offline blind review presents
all 64 aligned seed-23 images with four choices and an unclear option.

On 32 disjoint pairs, reversing the spatial phrase swapped the two regions
exactly. Changing the first noun preserved the other region byte-for-byte.
Using side crops, the reader preferred the correct assignment on 25/32
[62.5%,90.6%] and the correct noun substitution on 30/32 [84.4%,100%].
31 pairs never co-occurred in the teaching index, with 25 correct assignments.
The layout is supplied. These scores test the contents of known regions.
The substitution uses an extra distractor that can recur across pairs.
A later overlapping display mode gave the correct swap on 21/32 [50%,81.3%].
It allows side effects in the overlap. The two layouts use different crops.

[Prompts and exclusions](../run/assemblies/prompts.json) ·
[Raw scores](../run/assemblies/scores.npz) ·
[Intervals](../run/assemblies/reader.json) ·
[Post hoc diagnostics](../run/assemblies/diagnostics.json).
Intervals resample categories or pairs 4,000 times. Seeds stay together.

### Does structure transfer?

Equal-word averages, positive bits saved over the matched gradient and local
appearance predictor, with 95% source bootstrap intervals (2,000 draws).

| Domain | Interior questions | Joint gain with word on both sides | Gain on unseen word and center-type pairs |
|---|---:|---:|---:|
| COCO validation | 88,489 in 4,929 photos | 0.100 [0.079,0.119] | 0.085 [0.055,0.115] on 7,062 |
| Open Images | 15,338 in 1,525 photos | 0.111 [0.061,0.159] | 0.130 [0.049,0.213] on 853 |

The requested spoken word actually hurts this particular joint forecast.
Removing it saved 0.098 and 0.133 bits. Against the simple edge model
without language, the full model had no clear advantage. With **neither**
given words, the learned motif saved 0.099 and 0.110 bits jointly. The
marginal gains for offset alone were 0.021 [0.015,0.027] and 0.024
[0.009,0.039], for type alone 0.036 [0.026,0.045] and 0.057 [0.034,0.082].
Reversing directions cost 0.221 and 0.234 bits jointly. These are small
but transferable local regularities. The target itself uses the learned
vocabulary. This is not independent evidence for semantic part discovery.
[Full comparisons](../run/assemblies/hidden.json) ·
[Exploratory marginal losses](../run/assemblies/marginal.json).

### Do the parts persist?

In 31 held-out MOVi-E scenes, follow frame-3 clicks to hidden frames
11, 17 and 23. The causal tracker receives only earlier, non-target RGB
and click coordinates. It chains DIS flow, then extrapolates the last step.
The learned regression uses center velocity, mean neighbor velocity and
color-weighted neighbor velocity, each with and without a forward/back
confidence factor. Its training target was the next RGB flow, never
simulator motion. Geometry supplies initial evaluation samples and scoring
only. Results average clips equally with 4,000 paired clip resamples.

* At true visible coordinates (4,115 observations), motif identity persisted
  27.6% versus 3.0% after cycling click identities. Difference +24.6 points
  [20.3,29.0]. This uses target RGB only to assess stability.
* Predicted positions within six pixels reached 51.8% for the fit, 51.6%
  for chaining, 52.4% for constant velocity and 37.3% for stationary.
  The fit lost 0.63 points [0.17,1.17] to velocity.
* Paint a quantized occurrence at a predicted coordinate using the same
  decoder. On average 14.6% of edit energy fell within six pixels on the
  right instance, versus 1.7% with exchanged bindings, 14.7% for velocity
  and 24.7% at the oracle coordinate. The patch is larger than the scoring
  disk. The score includes clipping and surface boundaries.
* After a definite intervening blocker (427 observations, 26 clips), the
  fit reached 23.2% within six pixels versus 35.6% stationary. Difference
  −12.5 points [−25.4,+0.9]. No evidence of reliable reacquisition.

[Clip IDs and temporal results](../run/assemblies/temporal.json)

**Decision.** Keep the generator as an experimental interface. Retain
local signed offsets as a predictive feature. Do not promote the motion
regression, registration or relation votes as proven improvements to
recognizable generation. Test a higher bandwidth part code first on the
photo reconstruction control. Then test object-centered grouping against
background-matched foils and human judgments on new identities. Avoid
optimizing one category at a time.

## Reproduction and costs

Use the [narration setup](../concepts/README.md) through the index step
for fit, revision, validation and external rows. Keep the committed prior
concept weights and book. The [manifest](../run/concepts/manifest.json)
pins those inputs. Use the [motion environment](../motion/README.md#reproduction)
and the [uCO3D preview loader](../motion/real.py) under the original data
terms. RGB, labels and benchmark reader weights stay in the ignored cache.
Run from `latent_programs/` with one BLAS thread. Rebuild in a scratch copy
to preserve all committed artifacts.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p cache/assemblies run/assemblies
python3 -m motion.real
python3 -c 'from motion.source import get; print([get(s,i) for s,i in [("train",1),("train",2),("test",24),("test",25)]])'
python3 -m assemblies.motion
python3 -m assemblies.fit < run/assemblies/statistics.json | cmp - run/assemblies/trained.json
python3 -m assemblies.train
python3 -m assemblies.train --aligned
python3 -m assemblies.relations
python3 -m assemblies.temporal
python3 -m assemblies.draw
python3 -m pip install onnxruntime==1.32.0 tokenizers==1.0.1
python3 -m assemblies.reader
python3 -m assemblies.diagnostics
python3 -m assemblies.gallery
python3 -m assemblies.browser
python3 -m unittest discover -s assemblies -t .
```

The Runpod fit used Python 3.12 and compressed sufficient statistics.
It is byte-reproducible locally. Feature extraction, pooling and evaluation
used the Cloud CPU. [Ledger](../run/assemblies/ledger.json) ·
[Tracks and SHA-256 digests](../run/assemblies/tracks.json). No background
training job is required. The two offline HTML files are built under
`cache/assemblies/`. With Playwright and Chromium installed,
`python3 -m assemblies.check_web` checks both in memory.
