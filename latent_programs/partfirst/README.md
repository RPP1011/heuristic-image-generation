# Can recurring parts produce recognizable drawings?

**Yes for many simple sketches. Transfer to photographs is still weak.** When the program discarded its central example and built a new outline from nine other drawings, a model without a candidate list named 36 of 52 test subjects exactly. The comparison below includes the recognizable ambulance and a piano that every version struggled to communicate.

![Seven test subjects drawn five ways](../run/partfirst/comparison.png)

[Study design](PROTOCOL.md) · [Sketch scores](../run/partfirst/score.json) · [Blind guesses](../run/partfirst/checks.json) · [Hidden stroke test](COMPLETION.md) · [Photo experiment](photos/README.md)

## What was acquired?

Each noun has 48 training examples supplied under that name. The algorithms infer recurring curves or regions, their geometry and positions using the same rules for every noun. Each program is one editable prototype that renders without any source images. Grouping examples by name is supplied supervision. A component can be a line or region without a clear physical meaning. Its identity across viewpoints is unproved.

- **[Consensus from nine drawings](../run/partfirst/consensus.png)** starts from rasters alone. The learner independently skeletonizes each image and breaks its lines at junctions, bends and long intervals. A central drawing selects nine neighbors and a possible reflection for each. It then drops out. The other nine exchange votes on the locations of oriented sites. Their aligned curves produce a new graph, with support from at least three drawings for each retained arc. [Source](consensus.py) · [1,057 curves](../run/partfirst/consensus.json)
- **[No alignment](../run/partfirst/unaligned.png)** keeps the same nine images, reflections and graph extraction, but disables the local displacement updates. It isolates the effect of matching after selecting similar examples.
- **[One retained layout](../run/partfirst/pixels.png)** keeps the central drawing’s graph. Other images supply the geometric votes. This can preserve details such as the divisions of a bee’s body. The result is often close to the central example. [Source](pixels.py) · [1,336 curves](../run/partfirst/pixels.json)
- **[Pen strokes](../run/partfirst/strokes.png)** uses the artist's pen lifts to separate paths. A selected drawing supplies the stroke inventory, likely contacts and 34% of each path's initial shape. The remaining weight is split among matches in other drawings. Every retained stroke combines five or six examples. [Method](STROKES.md) · [336 strokes](../run/partfirst/strokes.json)

The shared [browser renderer](../../docs/renderer.mjs) draws these records as scene geometry. All 256 sketch renders changed visibly when shifting the first component. Every changed pixel lay within that component's old or new footprint. The matching algorithm does not re-solve contacts after an edit.

## Recognition checks

Use the first 96 drawings from each of 64 categories. There are 6,144 distinct drawing IDs and no identical drawing arrays across the split. The first 48 drawings of each category are available to the generators. The next 48 are available only to the evaluator. This split does not guarantee different artists. We developed on 12 subjects and froze the algorithms before running the remaining 52. All numbers below use those 52, with no per-subject choice of method. Each test subject still has its own training examples.

| Method | Blind naming, exact | Fixed reader, first choice | Fixed reader, top five |
| --- | ---: | ---: | ---: |
| Consensus from nine | 36/52 | 41/52 | 50/52 |
| Same nine without alignment | 29/52 | 38/52 | 48/52 |
| One retained layout | 42/52 | 40/52 | 49/52 |
| Pen strokes | 44/52 | 12/52 | 29/52 |
| Pixel arm's central drawing | — | 39/52 | 46/52 |
| Pen arm's central drawing | — | 40/52 | 50/52 |
| Single drawing closest to the group by smoothed ink similarity | 43/52 | 29/52 | 41/52 |
| Simple ink average of 48 | — | 5/52 | 13/52 |
| First training example | — | 30/52 | 42/52 |

**Blind naming** used a separate fresh model context per method. Each received the 52 numbered drawings in a different fixed random order, with no previous conversation, code, subject list or feedback. It gave one English guess per drawing. Only case, surrounding spaces and hyphens are normalized. “Sofa” misses “couch” and “ice cream cone” misses “ice cream.” These single model judgments cannot substitute for human recognition scores. The single-example and photo naming runs were additional diagnostics. [Numbering](plates.py) · [Guesses in order](../run/partfirst/guesses.json) · [Additional guesses](../run/partfirst/extra-guesses.json)

**The [fixed reader](SCORE.md)** compares ink distribution and oriented gradients to the separate test drawings, with all 64 labels as candidates. Guessing yields 1.56% on the first choice. Consensus beat the simple medoid by 23.1 percentage points (paired 95% interval +7.7 to +38.5). Its gain over the same nine without alignment was +5.8 points (−3.8 to +15.4). This misses the prespecified bar for an alignment benefit. There is also no established improvement over the stronger selected central drawing. The blind naming check favors the simple medoid over consensus, so the reader advantage does not establish a general advantage over retrieval.

**Why the pen scores diverge.** The pen matcher centers its drawings, while the original gallery uses top-left coordinates. After seeing the primary scores, we [reframed both sides](checks.py) to the same ink box and reran the reader uniformly. The pen result rose to 40/52, consensus became 40/52 and the medoid remained 29/52. The original scores above remain primary. The post-fit diagnostic shows how sensitive this reader is to framing.

## Do the parts predict anything missing?

The [exploratory completion test](COMPLETION.md) hid one entire stroke from each eligible test drawing. Only the word and visible strokes reached the predictor. It had to decide which template stroke was missing and where it belonged. There were 2,226 eligible drawings across the 52 test nouns. Another 268 contained only one stroke and two had no visible extent after masking.

![Visible strokes, predicted stroke in orange and withheld stroke in green](../run/partfirst/completion.png)

Mean curve proximity on a 0–1 scale reached **0.211**. Adjusting placement from nearby visible strokes helped by 0.0067 (paired 95% interval +0.0029 to +0.0104). The adaptive prediction did not beat a fixed slot chosen from training (0.223) or the original anchor (0.216). Retrieving a similar masked example scored 0.242, a gain over adaptive prediction of 0.0308 (+0.0105 to +0.0510). The shapes contain some useful spatial information. Deciding which stroke is absent remains unreliable. [Predictions and scores](../run/partfirst/completion.json)

## Photographs

The [separate RGB arm](photos/README.md) matched regions within 2,418 training observations across 80 words, starting with the previous weak foreground estimates. The [full gallery](../run/partfirst/photos/gallery.png) contains recognizable results and fragments of people, surroundings and unrelated objects. On 634 held-out observations the photo reader achieved **3.11%** mean first-choice accuracy across 80 words, versus 1.13% for averaging before segmentation and 2.32% for the selected pose alone. The difference from the selected pose was inconclusive. None of the 16 additional lesson words had a first-choice hit.

In a separate [free naming check](visual.py) of the 80 photo prototypes, a model named 14 exactly for matched regions, 3 for averaging first and 16 for the individual selected poses. The photos and drawings differ in data, preprocessing, vocabulary and reader. Their scores are not directly comparable.

## Try the programs

Run from `latent_programs/`. The lab builder needs only Python 3.11+ and the repository. The HTML embeds the fitted programs and renderer. No source drawings, photos, server or model downloads are required. Switch between Sketches and Photos, select a noun, then choose a method. Drag a part or use arrow keys on the canvas and save the edited scene JSON or a 1024-pixel PNG.

```sh
python3 -B -m partfirst.lab /path/to/drawing-lab.html
```

For the study use Python with NumPy, OpenCV, SciPy and Pillow, plus Node 20+. The [photo replication](photos/README.md#edit-and-reproduce) also needs the preceding study's cache. To repeat browser checks use Playwright with Chromium. The fit commands below regenerate the outputs in a separate checkout. The blind guesses are recorded observations. Replaying their scores does not query a model again.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m partfirst.fetch
python3 -B -m partfirst.pixels
python3 -B -m partfirst.consensus
python3 -B -m partfirst.strokes
node partfirst/render.mjs
python3 -B -m partfirst.plates
python3 -B -m partfirst.score
python3 -B -m partfirst.checks
python3 -B -m partfirst.visual
python3 -B -m partfirst.compare
python3 -B -m partfirst.completion
python3 -B -m unittest partfirst.test_acquisition partfirst.test_score partfirst.test_completion
python3 -B -m partfirst.check_lab /path/to/drawing-lab.html
```

The CPU fits took about 61 seconds for both nine-drawing variants together, 53 seconds for one retained layout, 21 seconds for pen matching and 116 seconds for the photo programs. They ran partly in parallel. No paid compute or new neural training was used. Model-based blind naming was evaluation only.

**Credits.** The sketch programs and illustrations are derived from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study changed the original geometry through rasterization, reflection, path matching and pooling. [File prefixes and digests](../run/partfirst/sources.json). The photo arm uses COCO 2017 and Localized Narratives. Raw images and drawing records stay outside the repository.
