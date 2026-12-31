# Writing one scene grid

[Offline editor](../run/confluence/studio.html) ·
[Generate from text](STUDIO.md) ·
[Detailed prompts](../run/confluence/examples.png) ·
[Manually specified scenes](../run/confluence/manual.png) ·
[Protocol](PROTOCOL.md) · [Run log](../run/confluence/ledger.json)

**The decoder receives one grid.** A subject, its parts and the surrounding
scene constrain that grid together. Moving a subject can change its
surroundings. The geometry remains editable before inference. An edit to
one final token affects only its 4 × 4 cell. No background image, subject
image or alpha channel enters the decoder. There is no image composition
or finishing step after decoding.

The change makes the computation more transparent. It leaves major
quality problems. Some scenes still look like floating objects against
a blurred field. Some poses contain only a fragment of the intended
subject. The method cannot infer which object should hide another.

## Writing a detailed prompt

> A red airplane above a blue airplane. A small white clock right of the red airplane.

The final phrase refers back to the first airplane. Try moving the clock
in the editor, then change its linked regions. Compare both ways of
drawing poses from the dropdown. Run the [local planner](STUDIO.md) to
write new descriptions. Explicit articles, references, sizes, color
binding, graph constraints and the solver are programmed. Direction
axes, default relative sizes, color evidence, the component vocabulary
and observed poses are inherited estimates. The grammar has no knowledge
of lighting styles, actions, materials beyond color or camera directions.

Across the [320 three-subject comparisons](../run/confluence/triples.json)
using every word and all four seeds, the desired size order was present
in 44 base descriptions and 320 after specifying sizes. The increase
was 86.25 percentage points (95% paired interval 82.5 to 90.0 over 80
starting words). Both versions obeyed the two directional constraints in
every case. The size test measures the longest side of the projected
high-confidence observations. No measured footprint was clipped or
overlapped. This is a test of the planner. Recognition remains unknown.

All 320 red-to-green substitutions changed at least one image pixel. Other subjects retained
exactly the same observations. The common solve changed at least one
pixel in their observed blocks on 194 trials. The total was 7,369
of 5,291,296 pixels (0.139%). The denominator counts all 4 × 4 blocks
containing at least one of the other subjects' observations. It can
include nearby unobserved sites. This spill matters for precision edits.

[Seed 1049](../run/confluence/three-1049.jpg) ·
[2671](../run/confluence/three-2671.jpg) ·
[3943](../run/confluence/three-3943.jpg) ·
[5821](../run/confluence/three-5821.jpg) ·
[All 960 images](../run/confluence/triples.zip) ·
[Statistics](../run/confluence/stats.json)

## How the field is produced

1. [Measure](measure.py) coarse, 16 × 16 color statistics from the exact
   three photos, mirrors and inferred supports that supplied each
   [competing-word pose](../claims/README.md). Prior work kept an older
   estimate at the same index after the membership changed. Estimate
   exterior statistics using the existing inpainting and registration
   method on training observations. The shared data come from the 6,060
   permitted COCO photographs. Each of 16 additions uses eight designated
   observations. The earlier 64 words and shared weights remained
   [byte-identical](../run/confluence/retention.json). No new training.
2. The [joint sampler](joint.py) has one discrete setting proposal per
   available pose per occurrence. Its prior selects an occurrence uniformly
   and then uses normalized weights 0.81 to the power of the pose index.
   The experimental version connects every pose to that shared setting by
   a Gaussian factor on the means and centered differences of 12 exterior
   blocks. Sum out each pose exactly, sample the setting, then draw poses
   conditionally. The default uses independent discrete draws following
   the adverse color result below. Both apply a quarter of the ambient
   color difference and share the continuous field. Neither learns a new
   distribution of whole scenes.
3. [Resolve references and positions](../tableau/grammar.py). A constraint
   carries position, local pattern, RGB5 observations, signed gains and
   region identity. Only sites with original reliability at least 16 of 31
   supply measurements. Transform their spatial moments into integer sums
   and counts. Existing pose fields supply evidence without drawing any
   object or background. Multiple observations of a site have equal rights.
4. [Solve](field.py) a least-squares graph with a 128 × 128 lattice of
   color moments and 16 × 16 coarse variables. Observations have weight
   18, fine neighbor differences 0.14, bilinear edges across resolutions
   0.32, and the coarse prior 52. The same edges transmit information in
   both directions. Use 32 iterations from 15.5. Project the four local
   moments in each cell directly onto the 256 shared signed patterns.
5. [Decode](code.py) only the resulting 64 × 64 × 5 integers. The
   [existing codec](../codec.py) expands a pattern with one strength and
   three means in each disjoint cell. The field has 110,592 logical bits
   at 27 bits per cell. Storage uses five bytes per token before JSON
   overhead. Editable constraints, region IDs, pose libraries, environment
   measurements and weights are additional state. The token grid alone
   cannot recover the editing hierarchy.

## Does the setting help?

The [frozen forecast](forecast.py) predicted mean RGB5 at the hidden
subject for every noun in every image in COCO shard 39 using only the
four-pixel outer rim of a 32 × 32 grid. This band is half as wide as the
outer descriptor blocks used for generation. The rim can contain parts of
the subject. Assessment masks entered only [scoring](score.py), after
prediction. The target averages at least four masked central sites.
5,891 image and word combinations covered 64 exact category names.
The remaining 16 names lack eligible matches. These cohorts were used
for development previously.

| Expected squared error, lower is better | Original prior | Setting-conditioned | Rolled correspondence |
|---|---:|---:|---:|
| Original colors | 32.58 | 34.67 | 33.27 |
| Quarter ambient adjustment | 31.64 | 33.78 | 32.16 |

Conditioning poses increased error by 2.08 (paired 95% interval 0.81 to
3.96). Adjusting light alone reduced it by 0.94 (0.05 to 1.88). These
are [word averages](../run/confluence/scores.json) with 4,000 paired
resamples. Color prediction does not evaluate pose identity. The
conditional draws changed 307 of 720 pose choices across 269 prompts.
Retain that version as an experiment. The RGB-only [missing tile
study](../echoes/README.md) separately failed its location criterion.

## Manual controls and failure cases

The [manual writer](manual.py) needs no prompt. It can directly set
token values or use existing pose 0 twice with explicit transforms,
color and illumination measurements. For the earlier zebra example,
replacing only the lower subject's points restores recognizable legs.
It also changes its material. For a bird the same substitution removes
almost the entire silhouette. These two words were chosen in the
[earlier investigation](../bisect_pose/README.md). The full comparison
covers [all 80 nouns](../run/confluence/edits.zip).

On 80 two-occurrence prompts, removing the second subject changed the
coarse estimates by 0.294 RGB5 levels on average. Increasing the coarse
measurements by four levels with clipping changed occupied sites by just
0.039 levels. This weak response reflects the strong observation weights.
Freezing coarse estimates changed unobserved sites by 0.254 levels.
Doubling the solver iterations shifted any coefficient by at most 0.000835
levels. Quantization still changed up to six tokens per image. Every
[linked region edit](../run/confluence/interventions.json) changed
pixels. Conflicting observations are symmetric, so intersecting subjects
can produce implausible colors. This is an unsolved visibility problem.

## Visual assessment

| All trials and seeds | Original 64 | 16 additions | 100 pairs in both directions |
|---|---|---|---|
| Shared scene, independent poses | [256](../run/confluence/base.jpg) | [64](../run/confluence/novel.jpg) | [200](../run/confluence/pair.jpg) |
| Setting-conditioned poses | [256](../run/confluence/coupled/base.jpg) | [64](../run/confluence/coupled/novel.jpg) | [200](../run/confluence/coupled/pair.jpg) |

[Default images](../run/confluence/images.zip) ·
[Experimental images](../run/confluence/coupled/images.zip) ·
[Default manifest](../run/confluence/manifest.json) ·
[Experimental manifest](../run/confluence/coupled/manifest.json)

Both versions kept the same points and setting for each of the 100
reversals. Reordering measurements gave identical tokens on all 520
trials per version. There were 520 different default grids. One word
used the same pose in all four single-word trials, rising to three words
for the experimental method. The finite library has real repetition and
source resemblance risk. See [pose provenance](../run/confluence/base-sources.json)
and [lesson provenance](../run/confluence/lessons-sources.json). New
draws do not guarantee novel geometry.

Inspecting the sheets and native examples against DreamLite2 Figures
1 and 3 shows far less coherent perspective, lighting, anatomy and
scene detail. Clocks, planes and some fruit have readable silhouettes.
The car has a cut edge. The tree and bicycle resemble fragments.
Several birds have blocks of unrelated material. Clutter inside the
inferred shapes persists and settings seldom imply a supporting surface.
All [32 descriptions and seeds](../run/confluence/references.json) failed
parsing, including the visible excerpts of truncated reference captions.
No word was silently substituted. No human review has been requested.

On original single words, blank tiles rose from 6.84% to 15.5% versus
the historical layered model. Fine contrast fell from 3.61 to 2.82.
Across pairs it rose from 3.88 to 4.14. Block discontinuity for original
single words rose from 2.76 to 3.83. The same measures on 400 validation
photos were 5.99% blank, fine contrast 10.20 and discontinuity 1.01.
The [paired results](../run/confluence/quality.json) and
[alternative](../run/confluence/coupled/quality.json) show this is a
control improvement with substantial quality regressions. More detailed
prompts alone cannot solve these problems.

## Reproduce from the repository

The [standalone package](STUDIO.md) covers inference only. Regenerating
the research results also needs the existing caches from claims,
discovery and knowledge. Preserve the original split hashes and produce
the forecasts before joining labels.

```bash
python3 -m confluence.measure
python3 -m confluence.forecast
python3 -m confluence.score
python3 -m confluence.trials
python3 -m confluence.interventions
python3 -m confluence.gallery
python3 -m confluence.studio --out run/confluence/studio.html
python3 -m unittest confluence.test_confluence echoes.test_ring
python3 -m confluence.check_browser
python3 -m confluence.check_server
python3 -m confluence.bundle one-scene.zip
```
