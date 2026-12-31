# Learning visual meanings from pointing

A word is an identifier. Give it a few positive examples, each paired with a contrasting location in the same image. The learner compiles those observations into a signed score for every cell of a **new** scene. It can explain a choice, accept more observations, or select a region for an explicit edit. All words use the same measurements. We supplied no noun definitions or object templates.

[Protocol](PROTOCOL.md) · [Results and weights](../run/concepts/) · [Learner](model.py) · [Evaluation](evaluate.py)

## Try a new word

From `latent_programs/`, use Python 3.12 and `python3 -m pip install -r knowledge/requirements.txt`. The frozen experiment and the tests work without downloads after dependency installation.

```bash
python3 -m concepts.inspect
python3 -m unittest discover -s concepts -t .
python3 -m concepts edit sky --seed 23 --rgb 4 -2 1
python3 -m knowledge --replay cache/concepts/example/program.json --out cache/concepts/replay
cmp cache/concepts/example/edit.png cache/concepts/replay/after.png
```

Open `cache/concepts/report.html` to explore the learning curves, individual terms, comparison models and category scores offline. To teach a fresh identifier from your own photos, change the coordinates below to your examples. Pick the referent at `--at` and something different at `--other`. Use zero-based **x y** grid coordinates from 0 to 31, with the origin at the upper left. The two points must be at least eight cells apart. The grid spans the entire photo after EXIF orientation.

```bash
python3 -m concepts teach new-01 first.jpg  --at 8 10 --other 23 26
python3 -m concepts teach new-01 second.jpg --at 21 6 --other 11 15
python3 -m concepts locate new-01 third.jpg --at 16 9 --other 5 29
python3 -m concepts edit new-01 --seed 23 --rgb 4 -2 1
```

Each `teach` adds one lesson to `cache/concepts/lesson.json`. A lesson holds a grid digest and 368 integer differences. The learner rejects duplicate grids per term. Choose a different lesson file with `--lesson`. The CLI writes `response.npy`, `response.png` and `prediction.json` under `cache/concepts/example/`. The grayscale view stretches that image's scores. The JSON gives support, the strongest address, and each group's signed contribution to a comparison. Unknown terms have a flat field and no chosen address. The two points are optional at lookup.

The generated edit holds the neutral grammar seed fixed, finds the strongest address, uses the repository's affinity tree to select a subtree near 64 cells, and applies your signed RGB5 offsets. The [program](edit.py) pays for the seed, every selected cell index, list length, three offsets and a gain offset of zero. Decoding the written program needs the existing grammar and pattern book. The supplied change is deliberately simple. The learned operation is choosing **where** it applies.

## What the learner acquires

**Observations.** We align timed speech to the median pointed cell on the most indicated frame, as in [pilot 1](../knowledge/README.md). Choose one other indicated address uniformly among eligible utterances at least eight cells away on the same frame. Keep the first eligible occurrence of each term per image or clip. This human supervision is noisy. A negative point can belong to the same object. The model sees neither the rest of the sentence nor previous pointer locations at evaluation.

**Representation.** [Features](features.py) use the existing quantized RGB5 and gain grid. A point has nine blocks of signed 8-bit measurements. They cover coarse position, point color and gain, brightness and chroma, local edge orientation and strength, pooled appearance in 5×5 and 13×13 windows, their difference, vertical and horizontal contrasts, and directional differences at two distances. The windows, bins, sampling and tree selection are programmed. The descriptor ignores pattern identity. The widths sum to 368.

**Update.** Accumulate the positive descriptor minus the alternative in a signed integer vector. A term's count and this sum are sufficient to update it. For each block, normalize its sum and shrink it when there is little or inconsistent evidence. Also project the sum using the observed contrasts of other words. If the rows of D are normalized contrasts for background terms, weighted by the square root of n/(n+32), the projection is DᵀD times the new sum. A background term needs 24 initial examples. The projection can transfer a preference for particular visual differences. It cannot assign a meaning to a word without any examples.

**Learning the rule.** Five rotations partition word types by the existing SHA-256 buckets. Each term is scored only by the rotation that excluded it. Two fifths supply the dictionary and two fifths calibrate 18 weights, one per block for each comparison method. One fifth remains concealed. Dictionary and calibration terms have no access to the held names in that rotation. Other occurrences of the same objects, synonyms and inflections can appear during training. The experiment measures new word bindings, not the first encounter with a physical category.

Calibration episodes use 1, 4, 8 and all initial examples per eligible type on separate support and query photos. We accumulate cross-products with equal weight per word, solve a ridge system with a 0.025 diagonal penalty relative to each column's second moment, and quantize in units of 1/4096. Query reversal changes the sign of each feature. We fit the positive ordering to +1, equivalent to including both orders with opposite targets. The predicted probability is the sigmoid of twice the score difference. The compiled field is exactly linear in the nine blocks. [Fit code](fit.py) uses only aggregate statistics.

**Revisions.** We keep initial and additional sums separate and freeze the dictionary and coefficients. A revision changes only the terms with new evidence. All arbitrary new identifiers use rotation zero so renaming one cannot change its predictions. [Online replay](replay_lessons.py) assigned anonymous IDs to all 185 eligible original held terms, including non-nouns. Teaching from their first eight real image pairs took 1,480 API calls. Every compiled field matched its batch version exactly and adding other identifiers left them all unchanged. This checks the implementation. The tests on new scenes below measure what those updates mean.

## How a decision works

For each cue, compare the two locations, multiply their signed feature difference by the word's compiled filter and sum. A positive total favors A. A negative one favors B. The magnitude determines the reported probability. For the median correct “car” trial on COCO photo 416885, the nearby patch contributed +0.267, position +0.111, extent −0.101 and the other six cues together +0.149. The total of +0.426 gave A **70.1%**. On photo 313182, the nearby patch contributed −0.258 and the correct location received only **35.7%**. Neither decision relied on a rule describing a vehicle.

The viewer includes [2,442 real decisions](../run/concepts/traces.json), with a median successful and unsuccessful score per eligible term and domain when available. A is the human point for presentation. Swapping the two addresses reverses the score. These probabilities are model outputs. The task does not verify that a person pointed exactly at the object.

## What transferred?

The [primary study](../run/concepts/study.json) freezes one query per word per scene. Eligible words have an entry in WordNet's noun index and at least eight distinct initial teaching images. This filter applies only in evaluation. It includes ambiguous terms and misses some inflections. We average within word, then equally across words. All 523 Open Images terms also appear in the COCO test. Different domains can contain different senses.

| Test set | Terms | Questions | Unseen | 1 lesson | 4 lessons | 8 lessons | All initial | Revised |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| COCO validation | 716 | 88,740 | 50% | 55.4% | 58.6% | 60.6% | 64.5% | 64.8% |
| Open Images | 523 | 14,969 | 50% | 53.0% | 59.1% | 59.1% | 64.3% | 64.2% |
| OVIS video | 127 | 414 | 50% | 56.5% | 57.9% | 56.6% | 59.3% | 59.8% |

The primary measure is probability loss in bits. Each cell below gives savings with a paired 95% interval from 2,000 whole-source bootstrap draws at fixed word weights. Positive favors the proposed change. The report also includes intervals resampling words. Intervals condition on the chosen training examples and have no adjustment for multiple comparisons.

| Change | COCO | Open Images |
|---|---:|---:|
| Eight lessons vs unseen | +0.0508 [0.0449, 0.0568] | +0.0386 [0.0227, 0.0549] |
| Revised vs unseen | +0.1058 [0.0979, 0.1137] | +0.0848 [0.0614, 0.1072] |
| Revised vs unrelated word | +0.1808 [0.1706, 0.1919] | +0.1642 [0.1332, 0.1954] |
| Revised vs position + point appearance | +0.0164 [0.0128, 0.0197] | +0.0227 [0.0114, 0.0335] |
| Add directional relations to pooled context | +0.0034 [0.0020, 0.0048] | +0.0031 [−0.0013, 0.0074] |
| Add the other-word dictionary | +0.0005 [−0.0023, 0.0030] | −0.0059 [−0.0147, 0.0028] |
| Revision vs all initial evidence | +0.0054 [0.0025, 0.0083] | +0.0003 [−0.0084, 0.0092] |

**Acquisition passed the two-image-source test.** Pooled surroundings account for much of the improvement over position and point appearance. The experiments give little evidence that borrowing directions from a dictionary helps. The original pilot's reserved fifth alone saved 0.1157 bits over unseen on COCO (125 words) and 0.0624 on Open Images (91 words). The latter interval [−0.0004, 0.1192] includes zero. OVIS transfer also remained uncertain at +0.0426 [−0.0264, 0.1067] over unseen on 32 clips. Revision did not improve every word. [Per-word scores](../run/concepts/terms.jsonl) include the sparse and unknown vocabulary.

The follow-up [untuned and word-blind controls](../run/concepts/controls.json) test two shortcuts. With the same revised observations, weighting the nine direct groups equally scored 63.0% on COCO and 58.9% on Open Images. Averaging the filters of other calibration words scored 56.4% and 57.3%. At eight examples, the gain over this word-blind field was uncertain on Open Images. A generic preference for salient locations can already beat chance.

### Can it locate anything without a pointer?

The [independent mask comparison](../run/concepts/masks.json) covers 12,605 image-category questions in 4,916 COCO validation images. Each category contributes equally. The score is the probability that a cell inside a noncrowd mask ranks above one outside, with ties split equally. No location or mask is given to the learner. Human annotations supply the question and scoring target only. A compound name adds its component scores, each from its own excluded fold. The missing component “drier” contributes zero.

| Model | All 80 categories | 65 single words |
|---|---:|---:|
| Unseen | 0.500 | 0.500 |
| One teaching image per word, where available | 0.595 | 0.596 |
| Up to eight teaching images | 0.692 | 0.694 |
| Previous locator | 0.696 | 0.699 |
| Position and point appearance | 0.731 | 0.732 |
| Pooled neighborhood | 0.764 | 0.768 |
| Direct comparisons without the dictionary | 0.766 | 0.771 |
| Full, after revision | **0.765** | **0.768** |

The full learner outranked the previous locator on 71 of 80 categories. Mean AUC improved by 0.0689 [0.0639, 0.0737]. It regressed on several categories including frisbees and refrigerators. Some classes had very few examples. The previous locator used a much larger training corpus and a different objective. The test compares the available systems, not their data efficiency.

In the [two-subject follow-up](../run/concepts/bindings.json), supply two disjoint mask regions and two category names from the same image. Across 14,379 questions and 1,318 category pairs, the full learner assigned names correctly 73.2% of the time. The simpler local control scored 71.1%, shuffled assignments 49.0% and the previous locator 75.3%. The loss against the previous locator was 2.16 percentage points [0.15, 4.31]. Identifying an object against its background and distinguishing it from another subject are different abilities.

## Decode the words themselves

```bash
python3 -m concepts decode car --seed 23 --strength 2.5
python3 -m concepts decode new-01 --out cache/concepts/decoded-lesson
```

The second command uses your own lessons. Each run exports positive, neutral and negative **32×32×5 grids** and 128×128 PNGs. `--stage unseen` produces the same neutral grid for all words at one seed. You can also use `--stage initial` for the first batch. Local lessons are cumulative. Use separate output directories to keep multiple runs.

![Paired projections of sixteen word filters](../run/concepts/decoded.png)

[Reverse correlation](project.py) estimates what the filter responds to in the image. We took 37,760 stratified probes across 2,360 anonymous calibration grids. No names, masks, modern image generators or teaching patches were used to construct this projection. At each displacement from a probe we stored the cross-covariance between its descriptors and nearby RGB5 and gain. Each offset used 9,440–37,760 observations. We removed absolute position. [Decoding](decode.py) multiplies this shared array by the actual word filter, divides by the standard deviation of its response, adds or subtracts 2.5 times that result from the mean and rounds to valid codes. A fixed seed samples pattern IDs from the original grammar conditional on local appearance and gain. The book renders the resulting grid. An opposite tile shows a negative response, not a semantic opposite.

**The projections recover some appearance but fail to produce recognizable silhouettes.** To check them without asking the same classifier to judge itself, [compare](../run/concepts/fidelity.json) the signed 9×9 center differences of decoded RGB and gain with real patch differences at the two query locations. Scale each channel by its code range and include offsets valid at both points. This picked the human point on 56.6% of COCO and 58.2% of Open Images trials. Shuffling the word templates scored 51.2% and 53.9%. Replacing the ordered neighborhood with its mean scored 56.4% and 57.7%. Neither ordering advantage was clear. Pattern identity contributes no evidence in this test. The 716-word viewer shows compressed previews. The CLI exports exact grids and lossless renders.

Across [all 3,615 observed terms](../run/concepts/edits.json), substituting another term with the same seed changed the selected address in 3,304 cases. Only 185 distinct seed/address pairs were used. Every edit replayed exactly and preserved unselected pixels. This control checks execution. It cannot demonstrate object-specific geometry.

**Decision.** Keep the new learner available for acquisition and localization. Leave the default generator unchanged. The next discriminating test is to hide a spatially separated part, predict its appearance and position from other visible parts, then check that the same relation transfers to a different subject or view. Compare with the pooled context that explained most of the gain here.

## Reproduction and cost

The [manifest](../run/concepts/manifest.json) records source hashes, fold sizes and encoded grid hashes. The [ledger](../run/concepts/ledger.json) records artifact hashes, stop limits, costs and decisions. The study extends the [first pilot](../knowledge/README.md) without reusing its test questions for fitting.

* Training uses [six pinned COCO shards](../shards.txt) and all four [Localized Narratives](https://google.github.io/localized-narratives/) training files. The original identity holdout was removed. Of 15,793 joined photos, 10,218 supplied initial pairs, 2,360 supplied calibration pairs and 3,131 supplied revisions. Eighty-four had no eligible pairs.
* Both [validation shards](data.py) of the same COCO mirror cover the 4,952 images with annotated instances, excluding 48 images without them. The independent external set uses 1,536 Open Images validation photos. Selection uses the first 96 MiB of complete narrative records excluding IDs in the first pilot's 24 MiB prefix. Of these, 1,527 had eligible pairs. A preliminary run scored the first 488 available images during a service outage. The program was already frozen and was unchanged for the full sample. The separate [OVIS diagnostic](https://google.github.io/video-localized-narratives/) uses RGB and pointing from the same 32 test videos as pilot 1.
* COCO instance annotations and WordNet noun entries via NLTK are evaluation inputs. SHA-256 checks guard both archives. Source photos, annotations, transcripts and videos remain subject to their original licenses. No raw images, masks or narratives are bundled.

The [fitter](fit.py) takes 22,851 bytes of aggregate data. The 18 signed coefficients per rotation use 1/4096 units. The [memory](../run/concepts/memory.npz) is 2,555,817 bytes compressed, including vocabulary, initial and later counts and sums. The optional [visual projection](../run/concepts/projection.npz) adds 3,255,513 bytes. Each exported grid uses 5,120 code bytes plus the array header. Shared files include the 16,512-byte pattern book and 2,337,675-byte grammar. Tree edits also use 27,059 bytes of affinity weights. The previous locator weights only enter the comparisons.

Two bounded Runpod CPU jobs used 4 vCPUs, 8 GiB of memory and a 5 GB container each. Both exited. At $0.14 per hour, the combined compute estimate was about $0.021 before billing increments and storage. The first fit the cross-validated rules. The second encoded all 1,536 public Open Images RGB photos. Its 507 overlapping outputs matched local encoding exactly. The remaining operations used the Cloud workspace CPU. Reproduce the fit offline from the aggregate data with

```bash
python3 -m concepts.fit < run/concepts/statistics.json | diff - run/concepts/rules.json
```

For a source rebuild, run from `latent_programs/` with the frozen shared weights, `curl`, the dependencies above, several GiB of RAM and at least 13 GiB free. Use a separate output directory. Each fetch reuses existing files. The last command in the first block can also run on a bounded CPU pod using the ID file, `codec.py`, the worker script and book. The worker uses only NumPy and Pillow. Copy the resulting `open.npz` back to the cache.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m knowledge.fetch metadata
python3 -m knowledge.fetch coco
python3 -m knowledge.fetch ovis
python3 -c 'from knowledge.fetch import metadata; [metadata(i) for i in (1,2,3)]'
python3 -m concepts.data validation
python3 -m concepts.data ids
python3 -m concepts.encode_open cache/concepts/open-ids.txt run/book.npy cache/concepts/open.npz
```

```bash
set -e
export CONCEPT_RUN=cache/concepts/reproduction
mkdir -p "$CONCEPT_RUN"
for dataset in train validation external video
do
    python3 -m concepts.index "$dataset"
done
python3 -m concepts.prepare
cmp cache/concepts/statistics.json run/concepts/statistics.json
cp cache/concepts/{statistics.json,memory.npz} "$CONCEPT_RUN/"
cp run/concepts/rules.json "$CONCEPT_RUN/"
for step in evaluate controls masks replay_lessons edit traces project decode fidelity inspect
do
    python3 -m "concepts.$step"
done
python3 -m unittest discover -s concepts -t .
```

Compare the output manifest to the frozen one before using the results. A partial download changes the evaluated population. `concepts.check_report` optionally verifies the HTML using Playwright with Chromium at `/usr/bin/chromium`.
