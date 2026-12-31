# Latent geometry and the open object challenge

Start with geometry you write by hand or generate a scene from a prompt.
The same decoder accepts both. Try a corner drag, moving a parent or editing a
type everywhere. No encoder or source photograph is required for any edit.

![Direct edits, including parent and shared scope](../run/discovery/geometry.png)

**Historical study.** The [new visual quality requirement](../quality/README.md)
takes priority. Human review is deferred until quality reaches the DreamLite2
reference. The archived review files document the original protocol.

## Run locally

From `latent_programs/` with Python 3.12 and the checked-in weights:

```bash
python3 -m pip install -r discovery/requirements.txt
python3 -m discovery.editor
python3 -m discovery.generate 'boat above water' --seed 23 --out drawing
python3 -m discovery.editor --state drawing/state.json --png replay.png
python3 -m discovery.generate --words
python3 -m unittest discovery.test_discovery
```

Open `cache/discovery/geometry-editor.html` in a browser. Everything runs
offline. The browser offers seeds 0–255 and the CLI accepts nonnegative
integer seeds. The browser carries learned weights and random draws.
It computes geometry and pixels on demand. The small floating-point
differences from the Python reference are measurable. On eight hand
programs and four typed prompts the largest mean absolute discrepancy
was 0.028 levels on a 0–255 scale. The four prompt programs matched exactly.
Use Python for quantitative results.

1. Choose **original** in the starter menu. Drag a center or a corner,
   or type a number. One part only affects the selected address.
2. **Parent group** rotates, translates or scales the group around its
   center. **Shared type** affects every occurrence carrying that ID.
   A shared translation is local to each instance. An overlay shows the
   addressed parts. Undo and reset restore prior values.
3. Generate a term or a spatial phrase. The most interpretable relations
   are left of, right of, above and below. For dense groups, click near a
   part to select it. Different parts can overlap after an edit.
4. Switch **Preview** to **Changed pixels only**. Orange marks differences
   from the initial scene. Hide handles to see the change mask unobstructed.
   PNG always saves the current edited image regardless of preview.
5. Save a PNG or the entire editable JSON program. Open JSON reloads this
   version of the representation. Older Word Studio grids use the
   [earlier decoder](../assemblies/README.md).

### Direct program

```python
from discovery.geometry import written, edit, decode

z = written()
one = edit(z, "one", 0, 0, angle=57)
parent = edit(z, "parent", 0, 0, x=55, y=94, width=80)
both = edit(z, "type", 0, 0, warp=[[18, -70], [-5, 10], [24, 28], [-12, 0]])
rgb = decode(both)
```

The [manual programs](../run/discovery/manual.json) use no encoder. The
[scope check](../run/discovery/scope.json) counts changed pixels per quadrant.
Moving one occurrence changed 2,267 in its own region and zero elsewhere.
Shared rotation and resizing changed 1,635 at **each** addressed occurrence
and zero at both siblings of the other type. These tests establish edit
semantics. The human chose which instances to repeat.

The [additional decoder check](../run/discovery/probe.json) replays every
archived image from text, seed and JSON. It moves the part closest to the
first group's local origin eight units to the right in that group's frame.
All 520 Python replays matched the original pixels exactly. Every edit
produced a visible change. Zero pixels changed outside the union of the old
and new bounding boxes rounded outwards to the codec's 4 × 4 blocks.
Median changed pixels were 403.5 on original terms, 350.5 on new terms and
175 on pairs. The codec can change other pixels within touched blocks.
This post hoc check tests spatial locality. A part can be a texture fragment
and the moved region may overlap a neighbor.

## What was learned

* A 64-type signed motif dictionary comes from the previous [RGB track
  fit](../assemblies/README.md). The 256-pattern output book remains
  frozen. Each occurrence records its type, mean RGB5 color, signed
  amplitudes, 5-bit opacity, position, dimensions, angle and optional four
  corner displacements. No image retrieval happens during inference.
* Corners start at ±0.5 on each axis. Sum the occurrence and shared
  corner offsets divided by 100, then apply shared, occurrence and parent
  affine transforms in that order. Angles are clockwise degrees in screen
  space. Parent positions are pixels, local positions are relative to the
  parent and type offsets are percentages. Width and height are pixels
  for an occurrence and percentages for the two other transforms.
  A perspective warp samples the typed motif in the resulting convex quad.
  Coverage uses four samples per pixel. In a joined group, subpixel
  contributions accumulate before compositing over the current canvas.
  The shared RGB5 residual codec produces the final image.
* Use the earlier narration fit and revision pools. Exclude sources
  mentioning the 16 held terms or the specified lexical variants. Train
  on 6,060 remaining photos. Each token with at least four different
  source identities gets two modes. Selection favors earlier, longer,
  repeated mentions and some pointer centrality, then visual agreement
  across two different photographs. This biases the sampler toward
  prominent subjects and can select the context instead.
* At training time initialize a color-based foreground estimate from
  the pointer, fit GrabCut on RGB and register the two fields with bounded
  DIS motion. There are no annotation masks in this fit. Combine appearance
  61/39 and support 67/33. Quantize a 24 × 24 distribution of local
  parameters per mode. Each pattern score uses local projection plus a
  vote from neighboring types at signed offsets. Only the resulting
  quantized statistics survive. The vocabulary uses just four source
  identities per word. A mode can resemble a dominant contributor, and
  the two modes allow limited diversity. Addressable motifs have no
  demonstrated semantic names.
* Learn direction distributions from timed pointing. Combine position
  relative to image center with 0.65 times the shift since two observed
  words earlier. Pool normalized vector direction and length. The fitted
  angles for left, right, above and below were 175°, 6°, −96° and 113°.
  The sampler uses these directions, concentration, mean displacement,
  generated support extents and a random translation. The two fields
  share one canvas. Syntax, centering and the size and separation formulas
  are programmed. The four directions have no hard-coded screen slots.
  In particular, an absolute pointing bias can still explain part of a
  relative phrase. See [statistics](../run/discovery/spatial.json).
* Add 16 learned entries from eight pointed narratives each by the same
  procedure. The [hash check](../run/discovery/retention.json) preserves
  the 1,198 original entries and all shared weights. All 256 original
  test programs matched before and after adding the entries. No forgetting
  in those programs is established. Human naming remains unmeasured.
  The resulting 1,214 entries include modifiers and function words.

## Evidence and open requirements

**Goal open.** The [frozen protocol](PROTOCOL.md) and
[challenge](../run/discovery/challenge.json) define four seeds, held sources,
aliases, controls and scoring. Two independent motion rounds missed the
thresholds. A successful coordinate edit or external reader cannot stand in
for three human votes.

### Blind human review (deferred)

After a future model clears the quality requirement, freeze its own archive.
The original command was `python3 -m discovery.review --bundle`.
Only distribute `cache/discovery/blind.html` to independent reviewers.
It holds opaque IDs, an image, a flag indicating whether one or two
responses are requested and the archive fingerprint. It contains no
prompt list, label choices, score or answer key. Participants type short
English nouns without feedback and choose relative direction for a pair.
Each gets a different random order. Save and resume locally. Do not
recruit anyone who saw the labeled gallery. No ratings have been collected
or simulated. No external messages were sent.

The scorer requires three complete files with distinct anonymous participant
codes for the exact same archive. The organizer must verify independence.
It accepts either noun order when the direction matches. Missing ballots
are incomplete evidence and explicit unclear answers count as incorrect.

```bash
python3 -m discovery.review --ballots first.json second.json third.json
```

| Target | Required evidence | Status |
|---|---|---|
| Original terms | 128/256, including 40 terms correct on ≥2 seeds | Deferred for quality |
| Unseen compositions | 140/200, both nouns and direction correct | Deferred for quality |
| New concepts | 26/64, with ≤5 percentage points of base loss | Deferred for quality |
| Hidden motif and offset on two sources | Positive lower 95% bounds | Passed |
| Reappearance within six pixels | ≥60% and positive gains over both controls | Missed |
| Held-frame edit preserving sibling | ≥80/100 | Missed |

[Unlabeled images](../run/discovery/images.zip) ·
[Answer key for organizers](../run/discovery/key.json) ·
[Labeled contact sheet for developers](../run/discovery/gallery.png).
The sheet uses every term at the first frozen seed and the first three
pair reversals. Results include fragments, wrong subjects, and clutter.
A pointed word such as “fork” may evoke the food next to it. Pair placement
can succeed even if a subject cannot be named. The 100 unordered pairs
cover 63 distinct terms. They never co-occur as literal tokens in the
13,349 source captions. This does not rule out unnamed co-occurrence.

### Single-subject diagnostic

After freezing all images, run the [same CLIP reader](../assemblies/reader.py)
on single subjects only. It selected 24/256 correct among 64 possible
labels, versus 22/256 for the prior aligned decoder on identical words and
seeds. The estimated change was +0.8 percentage points with a paired 95%
interval of −4.7 to +6.6 across nouns. This leaves improvement uncertain.
For new terms it scored 11/64 among 16 labels. The smaller choice set makes
the two percentages incomparable. No reader scores influenced training,
sampling, composition or spatial evaluation. See [scores and revision
ID](../run/discovery/diagnostic.json) and [raw scores](../run/discovery/reader.npz).

### Hidden structure

Fit on uniformly sampled interior points in the 6,060 photos. Predict the
strongest of eight hidden neighbors and its type, with no word or missing
location supplied. The baseline uses the same local luminance, contrast
and warmth bins and 64 quantized gradient bins in place of the center
motif. See [per-domain scores](../run/discovery/hidden.json).

| Source | Photos | Joint bits saved | Offset alone | Type alone |
|---|---:|---:|---:|---:|
| COCO shard 39 | 2,931 | .112 [.103,.121] | .019 [.016,.021] | .037 [.033,.042] |
| New Open Images | 400 | .120 [.095,.147] | .020 [.013,.027] | .040 [.028,.052] |

4,000 paired photo resamples, 16 points per photo. Reversing the learned
offsets cost .237 and .239 bits jointly. The target uses the motif
vocabulary itself. These results concern local regularities only.

### Recovery and edit transfer

| Frozen test | Returns | Model | Stationary | Velocity | Held edits | Exchanged |
|---|---:|---:|---:|---:|---:|---:|
| [34–37](../run/discovery/temporal.json) | 1,085 across 58 clips | 59.4% | 42.0% | 32.5% | 71/100 | 7/100 |
| [42–45](../run/discovery/second/temporal.json) | 963 across 53 clips | 58.2% | 46.0% | 33.3% | 73/100 | 6/100 |

The tracker follows initial RGB coordinates. A robust quadratic flow
estimates camera motion from forward/backward checked tracks. A local
search compares colors and the source motif at predicted positions.
A second path matches moving RGB patches with a velocity prior. In the
first round, five virtual neighbors stabilize a moving patch. In the
second, nine neighbors vote for a displacement with subpixel refinement.
The motion gate uses RGB on both sides of the initial click. Ground-truth
depth, geometry, instance labels, and occlusion flags only select queries
and score them. The held edit uses the source motif and a separate program
with two occurrences. It measures transfer of the edit itself. It does
not reconstruct the entire held scene.

Recovery permits the returning RGB frame. The velocity control extrapolates
without it. Adjacent chaining including current RGB scored 32.6% and 32.8%.
The model gains over stationary were +17.4 and +12.2 percentage points
(95% clip intervals [10.3,25.0] and [5.4,19.5]). Gains over velocity were
+26.9 and +24.9 points ([19.1,35.0] and [16.3,33.9]). Both model means
fell below 60%. Hiding all three query frames and extrapolating gave
57.1% and 56.6%. Stationary surfaces returned at 73.0% and 71.5%.
Moving surfaces returned at only 10.7% and 24.5%. The datasets differ,
so these numbers do not isolate the effect of changing trackers.

For the 100 edits, withhold all three target frames and interpolate when
a later observed frame exists. The model changed the sibling region on
four and two trials respectively. Static placement achieved 32 and 40 hits.
All trial records are available for [round one](../run/discovery/edits.json)
and [round two](../run/discovery/second/edits.json). The simpler bound
control happened to reach 60.7% recovery on the first sample. It was
not the locked primary and reached 56.6% on the second. A further
[parallax experiment](VOTE.md) reached 64.0% and 79/100 on old development
clips and did not advance to another fresh test.

**Decision.** Keep direct geometry editing and the predictive local offsets.
Do not declare object acquisition or dependable motion persistence. Address
articulated motion, background leakage and generalization beyond two modes
before treating these bindings as object parts.

## Reproduction and costs

The editor, generator, manual checks, archive replay and blind review
need only the three dependencies above. Full training and motion evaluation
also need the original repository. Use a separate clone for re-training
because the commands below write to the evidence paths. Prepare the
[narration and RGB caches](../concepts/README.md) through the fit and
revision splits, including `ln0.jsonl` through `ln3.jsonl`, `open.jsonl`
and `open96.jsonl`. Follow the [motion setup](../motion/README.md) for
MOVi-E. Keep both frozen challenge files, the 64-type dictionary and the
output book from this revision. Run from `latent_programs/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m discovery.corpus
python3 -c 'from motion.source import get; from knowledge.fetch import coco; [get("test",i) for i in (24,25,34,35,36,37,42,43,44,45)]; coco(39)'
python3 -m concepts.encode_open run/discovery/open-ids.txt run/book.npy cache/discovery/open.npz
python3 -c 'from discovery.corpus import gestures; gestures()'
python3 -m discovery.spatial < run/discovery/gestures.json | cmp - run/discovery/spatial.json
python3 -m discovery.hidden
python3 -m discovery.learn
python3 -m discovery.manual
python3 -m discovery.temporal
python3 -m discovery.temporal --second
python3 -m discovery.gate
python3 -m discovery.review --draw
python3 -m discovery.report
python3 -m discovery.probe
python3 -m discovery.editor
python3 -m unittest discover -s discovery -t .
```

`discovery.freeze` records the first challenge from the prepared inputs.
The [second challenge](../run/discovery/second/challenge.json) records
the disjoint replication. ZIP timestamps change the deck fingerprint
on redraw. Always use `--bundle` with the published ZIP when collecting
ballots. In the full repository, run `python3 -m discovery.diagnostic`
with the [reader dependencies](../assemblies/README.md) for the optional
diagnostic. With Playwright and Chromium at `/usr/bin/chromium`,
`python3 -m discovery.check_browser` checks the offline pages, coordinate
parity, center dragging, change mask, JSON reimport and a narrow viewport.

Runpod fit the gesture directions and encoded 400 public RGB inputs on a
bounded CPU worker. The worker was confirmed stopped within 171 seconds.
Estimated active compute at the posted rate of $0.14/hour was $0.00662.
The [ledger](../run/discovery/ledger.json) records timing, caps, billing
status and the commit sequence. The remaining work ran on the cloud CPU.
