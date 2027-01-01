# Twenty new sketch records

[Shared bank](../run/vocab_sketch/bank.bin) · [Neutral gallery](../run/vocab_sketch/neutral.png) · [Poses 1–10](../run/vocab_sketch/poses1.png) · [Poses 11–20](../run/vocab_sketch/poses2.png) · [Measurements](../run/vocab_sketch/readout.json)

The optional sketch style now has **84 named records in 18,318 bytes**. The original [installed bank](../posebank/install.py) keeps its word IDs and all bytes except the subject count. The twenty appended words use 24 of its 29 shared curves. They add 4,430 bytes for names and counts (183), placement (2,040), curve indices (559), pose coefficients (968) and contacts (680). There is one curve table per deployed bank. Use this file in place of the earlier sketch bank. A saved pose still occupies three bytes.

From `latent_programs/`, supply a pose directly with Node.

```js
import {readFileSync} from "node:fs";
import {unpack,recipe,decode,frame} from "./posebank/model.mjs";
import {drawing} from "./partfirst/draw.mjs";
const bank=unpack(readFileSync("run/vocab_sketch/bank.bin"));
const z=recipe(bank,"skateboard",65,-49);
const scene=drawing(frame(decode(bank,z)));
```

## Fit and checks

For each new word, 48 independent drawings supplied pen paths and a category name. The implementation extends the [stroke matcher](../partfirst/STROKES.md) and [pose fitter](../posebank/LEARNING.md). The [initial gallery](../run/vocab_sketch/initial.png) showed a missing wheel on the skateboard, an unhandled saw and a line-like bench. After visual checks of training sketches and rendered examples, [the revised rule](detail.py) mildly favors candidates with at least the median number of recurring strokes among the 12 shortlisted layouts. Each matched trajectory combines 42% anchor with 58% from two to five other drawings. Single paths use the existing five-section pose rule. No per-word authored geometry, pose selection or new curve training enters this expansion.

After freezing the bank, the [84-class reader](CHECKS.md) compared the 20 neutral renders and 80 posed renders against 48 withheld drawings per category. It ranked the intended word first for 10/20 neutral images and 40/80 pose images. Initial results were 11/20 and 39/80. The paired 95% interval for the change across posed images spanned −11.25 to +13.75 percentage points, so the change was inconclusive. In the revised drawings the skateboard has both wheels and the saw has a handle. The bench remains sparse, the rabbit lacks eyes and large pose changes can twist a spoon into a loop. The reader confused drums and lobster with a train in all poses. These are named sketch programs with geometric variation. The exercise does not establish photo recognition or shared anatomical concepts.

## Reproduction

Use Python with NumPy, SciPy, OpenCV and Pillow, plus Node. The report needs the original 64-word gallery at `cache/partfirst/test.json` from the existing [data step](../partfirst/fetch.py). For the new nouns the only download is the bounded prefix fetch. The bank tests work offline from the saved records alone.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m vocab_sketch.fetch
python3 -B -m vocab_sketch.build --baseline
node vocab_sketch/draw.mjs --trial
cp cache/vocab_sketch/renders.gray cache/vocab_sketch/initial.gray
python3 -B -m vocab_sketch.build
python3 -B -m vocab_sketch.report
python3 -B -m unittest vocab_sketch.test_bank
```

The source data are [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) simplified drawings under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted here into averaged curves and motion records. [Category prefixes and hashes](../run/vocab_sketch/sources.json) · [Storage and fitting sources](../run/vocab_sketch/storage.json)
