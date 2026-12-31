# Change a subject’s color without changing its pose

Use a prompt such as **a red boat left of a blue cat**. The generator
can now assign colors to each subject independently. The palette
comes from RGB under spoken color words and pointing gestures.
The eleven words and their grammatical role are supplied. Their
colors are inferred. Both the color and the shape remain editable.

[Open the four-scene editor offline](../run/pigments/try.html) ·
[Type a prompt or edit a saved scene](STUDIO.md) ·
[Every prompt and seed](../run/pigments/suite.json) ·
[All 560 PNGs](../run/pigments/images.zip)

![Unselected examples in original order at native resolution](../run/pigments/native.png)

## What was learned

Of the 6,060 original COCO 2017 train images, 2,036 produced 3,231
distinct photo and word observations using Localized Narratives.
An observation is a quantized distribution of Lab colors near the
timed gesture. The model compares it to the same pointer shifted
half a frame and to the other ten terms, balancing their frequencies.
The [palette calculation](palette.py) emphasizes colors concentrated
under that word. It stores one lookup table and a separate
[swatch list](../run/pigments/swatches.json) for every target noun.
There are no programmed hue intervals.

![Unfiltered reference colors and photo counts](../run/pigments/palette.png)

For generation the model drops every photo where anyone said the
exact target noun token. This tests reuse across words. Unmentioned
objects and synonyms can still be present. The original subject bank,
positions, contexts and shared renderer stay fixed. A programmed rule
finds a dense color in each subject’s cells and changes the RGB of
similar cells. It keeps some intensity variation and uses region
membership as a soft preference. Setting **Include all cells** removes
this preference. A cell is a small editable patch, and can include
unrelated material because of mistakes in the inferred outlines.

### Can the model assign two words to two gestures?

The [protocol](PROTOCOL.md) uses all pairs of distinct color terms
with different timing in the three [development panels](../reach/README.md).
The two words are given. The task is to choose which belongs at
each location. This uses the full reference bank before the
generation-only noun exclusions. Ties receive half credit and the unit
of analysis is a photo. Intervals below resample photos 4,000 times.

| Panel | Photos / pairs | Same timing excluded | Cyclic vocabulary | Shifted points | Correct assignment, 95% interval |
|---|---:|---:|---:|---:|---:|
| [13](../run/pigments/recurrence-scores.json) | 366 / 775 | 3 | 47.28% | 42.40% | 87.16% [84.05, 90.11] |
| [16](../run/pigments/coherence-scores.json) | 372 / 874 | 7 | 43.88% | 41.53% | 84.27% [80.97, 87.54] |
| [14](../run/pigments/extent-scores.json) | 319 / 684 | 6 | 42.36% | 44.63% | 83.69% [79.97, 87.44] |

The correct mapping beat chance and both controls on all three
panels. These 2,333 comparisons test a word association. They leave
open whether anyone could name the generated objects or identify
a particular part across views.

## What changed in the images

The first of the four original seeds was used for all 80 subjects.
For each of the 100 ordered noun pairs there are two attribute
assignments and both directions. All 520 prompts without modifiers
[replay byte for byte](../run/pigments/preserved.json) against the
[previous generator](../distinctive/README.md), including all four
seeds per word. Reversing direction preserved every non-position
value across 200 colored comparisons. Removing a modifier left the
entire sibling and background programs unchanged. In the 160 single
renders no changed pixel fell outside the changed cells' bounding
boxes rounded out to decoder tiles.

| Group | Images | Mean cells recolored | Mean pixels changed | Mean absolute RGB difference between assignments |
|---|---:|---:|---:|---:|
| Original words | 128 | 97.63% | 23,270 | 19.35 |
| Eight-example words | 32 | 98.50% | 23,945 | 19.04 |
| Pairs | 400 | 98.15% | 17,878 | 14.85 |

Counts include one failed request. **Orange orange** (c076)
eliminated every observation of its color word. The generator emits
a warning and preserves the original, even though the original fruit
looks orange. All other 559 renders changed. Full-image differences
use 8-bit channels on the 256 by 256 grid. The [report](../run/pigments/report.json)
has intervals over nouns or pair seeds. The [per-image record](../run/pigments/manifest.json)
stores counts, hashes and failed requests.

| All trials in frozen order | Full scenes |
|---|---|
| Original words, two colors each | [1–16](../run/pigments/singles-0.png) · [17–32](../run/pigments/singles-1.png) · [33–48](../run/pigments/singles-2.png) · [49–64](../run/pigments/singles-3.png) |
| New words, two colors each | [All 16](../run/pigments/lessons.png) |
| Pairs with both directions and assignments | [1–25](../run/pigments/pairs-0.png) · [26–50](../run/pigments/pairs-1.png) · [51–75](../run/pigments/pairs-2.png) · [76–100](../run/pigments/pairs-3.png) |
| Native size | [First two of each group](../run/pigments/native.png) · [First four reversals](../run/pigments/reversals.png) |

### Can the edit spare a different material?

The default reaches almost the entire subject. In the [follow-up](select/PROTOCOL.md)
the anchor is the RGB at the first quartile of a gesture's timing
mass. Given only RGB, try to change the third-quartile sample of
that same stroke and spare the corresponding sample from the other
gesture. Skip an ordered trial if the queries coincide or either
lies at most four cells from the anchor on the 64 by 64 grid.
Use both orders. Test how much is lost when the competing point is
at least as close. This is an imperfect test of material identity
because people can point to several surfaces while speaking.

The new rule combines a narrower Lab kernel with the similarity
of two distributions over spoken colors. Strength ranges from zero
to one. The broad control uses the original Lab scale applied to a
single point, with no region averaging. Contrast is the target
strength minus the competing strength.

| Panel | Included / excluded | Broad contrast | Narrow alone | Combined target / competitor | Combined contrast | Closer competitor, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| [13](../run/pigments/select/recurrence-scores.json) | 1,061 / 489 | .246 | .241 | .467 / .229 | .238 | .015 [−.065, .094] |
| [16](../run/pigments/select/coherence-scores.json) | 1,183 / 565 | .278 | .266 | .474 / .213 | .261 | .033 [−.053, .119] |
| [14](../run/pigments/select/extent-scores.json) | 975 / 393 | .272 | .272 | .466 / .197 | .269 | .057 [−.041, .158] |

**The selective rule failed.** It spared more competing material
but lost more target coverage. The intervals include zero on all
three distance controls (243, 240 and 214 ordered comparisons).
In the [560 selective renders](../run/pigments/select/images.zip)
the automatic anchor is the old dominant color. The [changed cell
fractions](../run/pigments/select/report.json) fell to 75.65%,
74.30% and 77.31%. The blue apple now has conspicuous orange patches.
The rule remains an optional [manual experiment](STUDIO.md) with
a user-specified cell as the anchor.

![Broad and selective color changes](../run/pigments/select/native.png)

### What the decoder can do independently

The [manual state](manual.py) specifies six abstract cells, with
one color repeated at two intensities and a different marking in each
copy. The model applies its empirical blue to the left group. Change
the corners of one cell next. The marking and the right group's
coordinates stay fixed. Every pixel in the right half stays unchanged.
Replay the [original](../run/pigments/manual-0.json),
[recolored](../run/pigments/manual-1.json) or
[bent](../run/pigments/manual-2.json) coordinates with the decoder.

![Recoloring and warping a manually specified program](../run/pigments/manual.png)

## Remaining quality gap

The [reference](https://huggingface.co/papers/2612.12225) shows
coherent subjects, directed light and textured surroundings in
Figures 1 and 3. Our airplane and apple at seed 1049 have recognizable
outlines. The camera includes a person. The racket colors a player.
The first toothbrush and bird pair contains a large clothed figure.
Surfaces merge, shadows and supports are missing, and many backgrounds
look like enlarged blocks. Different color requests preserve any
unintended subject and repeated pose. The [source resemblance checks](../run/distinctive/resemblance.json)
on the unchanged generator leave a risk of recognizable source fragments.
Our grammar still rejects [all 32 reference attempts](../run/pigments/reference-results.json),
including the five scene descriptions available only in abbreviated
form and three complete prompts at four seeds each. No prompt was
shortened to one noun. The [visual standard](../quality/PROTOCOL.md)
remains unmet. No human annotations were sought. The next generation
problem is separating an object from a person holding it, clothing,
support surfaces and other co-occurring objects across the vocabulary.

## Reproduce

Use Python 3.12 in `latent_programs/`. The tests, generation,
inspection and score reconstruction work without the source photos.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest pigments.test_pigments
python3 -m pigments.bundle generator.zip
python3 -m discovery.editor --state run/pigments/manual-2.json --png example.png
```

For full regeneration use a separate copy and the same
[photo, gesture and timing caches](../reach/README.md#reproduce).
Only the observation and anchor evidence steps read source data.
The browser checks use Playwright with Chromium at `/usr/bin/chromium`.

```bash
python3 -m pigments.suite
python3 -m pigments.observe
python3 -m pigments.palette
python3 -m pigments.score
python3 -m pigments.render
python3 -m pigments.report
python3 -m pigments.manual
python3 -m pigments.select.evidence
python3 -m pigments.select.score
python3 -m pigments.select.render
python3 -m pigments.select.report
python3 -m pigments.studio 'a red boat left of a blue cat' 'a yellow bus' 'a green bridge' 'a purple tree above a pink apple' --seed 23 --out cache/pigments/try
python3 -m pigments.check_browser
python3 -m pigments.studio --all
python3 -m pigments.check_browser --full
```

[Study log and costs](../run/pigments/ledger.json) ·
[SHA-256 checksums](../run/pigments/hashes.json)
