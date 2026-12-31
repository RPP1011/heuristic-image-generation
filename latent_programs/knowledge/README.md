# What does a word predict?

A person points as they describe an image or video. Hide the next point and the patch under it. Can a learner use the spoken word to predict where to look and what it will see? After a second batch of observations, do its predictions improve on independent sources?

**Decision after pilot 1 — keep the experiment separate from the default generator.** We found a small, measurable signal for locating things. Color and texture helped a position predictor in 51 of 80 categories. Reliable acquisition of new words, reusable parts and object generation remain open. We used the same rules for all 2,260 observed words.

[Protocol](PROTOCOL.md) · [Frozen results](../run/knowledge/) · [Prediction code](model.py) · [Edit code](render.py) · [Per-word results](../run/knowledge/terms.jsonl)

## Try it offline

Use Python 3.12 from `latent_programs/`. The first four packages in [requirements.txt](requirements.txt) suffice for these commands. The generated HTML itself needs only a browser.

```bash
python3 -m pip install -r knowledge/requirements.txt
python3 -m knowledge.inspect_words
python3 -m knowledge sky --field color --instead grass
python3 -m knowledge --replay cache/knowledge/example/program.json --out cache/knowledge/replay
cmp cache/knowledge/{example,replay}/after.png
python3 -m unittest discover -s knowledge -t .
```

Open `cache/knowledge/knowledge.html` to browse every word, read the probability of each location, compare losses before and after revision, and inspect category results. Blank scores indicate missing tests. The CLI writes `cache/knowledge/example/prediction.json` with counts, competing distributions, fitted weights, uncertainty, the winning context split if any, and source references when the local index is available. `--prior` supplies the preceding spoken term for prediction. The edit uses the current term alone.

A person can also write a program directly. The following edit preserves the seed, every pattern ID and every pixel outside the selected cells. It changed 64 pixels in this run.

```python
from knowledge.render import Program, replay

z, rgb = replay(Program(23, (17, 18, 49, 50), (4, -2, 1), 1))
```

Cells are row-major indices into the 32×32 grid. Each covers 4×4 pixels. The three signed offsets act on 5-bit RGB. The last offset acts on 4-bit pattern gain. Both clip at the valid limits. A program pays for a seed, list length, every cell address (10 bits each if packed), three signed color offsets and one signed gain offset. The CLI stores explicit JSON. Decoding uses the existing neutral grammar and pattern book. It needs no word memory, source patch or sidecar hierarchy.

## How knowledge changes

1. [Index the observations](observations.py). Take the median pointed cell on the most frequently indicated frame during each timed utterance. Keep words in order, including repetitions. All terms in that interval share the previous aligned utterance's final word and measured properties. Skip intervals with no valid point. `read_at(record)` recovers the full local trace. Speech and pointing are human supervision.
2. [Accumulate counts](model.py). Each field has tables for current term, preceding term, preceding value and ordered word pair. The targets are 16 location bins, 64 RGB bins, four pattern-gain bins, nine pointer directions and nine RGB flow directions. Missing values are excluded. Flow is a displacement estimate between consecutive keyframes. Direction describes the pointer.
3. [Compare eight rules](calibrate.py). Four simple rules use global frequency, current word, previous word or previous observed value. The others pool words with unexpectedly frequent common predecessors, combine word and previous value relative to the prior, specialize that combination under a supported pair, or smooth ordered pairs with the two word distributions and condition on the previous value. A pair needs six observations and enough saved bits to pay for its extra bins and conditioning identity. This is a programmed heuristic.
4. [Fit the votes](fit.py). Cache the Gram matrix and target cross-products once. For each field, enumerate 255 nonempty subsets, solve the nonnegative sum-to-one ridge problem on feasible faces, round to 255 total votes and charge 0.125 per active vote weight in the penalized Brier score. Rule designs, smoothing and penalties are supplied. Counts, associations, accepted splits and mixture weights depend on evidence. No noun templates, text embeddings, class lists, masks, actor names, depth or camera poses enter this learner.
5. Predict before updating. `Knowledge.revise(events)` records the largest surprises, rejects reused source IDs, adds counts, recomputes the accepted rules and invalidates cached predictions. Submit all events for a source together. The 29,002-event update added 68 specializations, retired 26 and reassigned 147 terms. The final memory proposed 155 predecessor groups. **The fitted program gave pooling zero votes on every field.** A split can also have zero influence when its field gives that rule zero weight.
6. [Write an edit](render.py). At fixed seed, score cells by the sum of location, color and detail log likelihood ratios over the prior. Use the highest scoring cell to address an existing affinity subtree near 64 cells. Round the difference between word and prior expectations into RGB and gain offsets. Substitution holds the addresses fixed. This tests the scope of an edit. It does not establish the identity of the selected region.

These choices adapt [failure replay](https://trinkle23897.github.io/learning-beyond-gradients/), [program comparison and inexpensive linear fitting](https://trinkle23897.github.io/beating-neural-nets/) and [interventions on a frozen generator](https://latent-space-programming.github.io/). The pilot measures their effects in this representation. It makes no claim to reproduce the linked systems' performance.

## Evidence and uncertainty

The [manifest](../run/knowledge/manifest.json) covers 170,991 events. Six shards contained 17,592 COCO images. The first narration file had 31,756 image IDs, of which 4,675 joined. We also used 640 keyframes from 64 narrated OVIS clips and 512 Open Images validation photos. These samples favor photographed, nameable things. Video, rare words and abstract meanings are especially underrepresented.

| Independent sources | Initial counts | Choose rules | Revise | Test | External |
|---|---:|---:|---:|---:|---:|
| COCO | 2,718 | 606 | 879 | 472 | 0 |
| OVIS | 19 | 7 | 6 | 32 | 0 |
| Open Images | 0 | 0 | 0 | 0 | 512 |
| Word events | 91,770 | 21,307 | 29,002 | 17,401 | 11,511 |

The existing COCO ID split and official video split take precedence. Hash buckets partition the remaining sources. A separate hash reserves about one fifth of word types during rule selection, including in the preceding word slot. Of 1,417 final terms with a WordNet noun entry, 265 were reserved. A dictionary entry need not be the sense used in speech. Related forms can cross this split. The learner sees all word types in its initial and later batches **after** we freeze the votes.

### Predictions on unseen sources

Mean bits per observation, averaged equally across noun-like types within each row. Lower is better. Savings compare the revised program to the best of four simple rules selected on calibration, always the previous observed value. Brackets give paired 95% intervals from 2,000 resamples of whole sources with fixed inverse word frequencies. The last column compares against the same program before revision. Positive savings favor the revised program. These intervals condition on the fitted model and omit multiple-comparison corrections.

| Source | Field | Types | Bits | Savings over history [95% interval] | Savings from revision |
|---|---|---:|---:|---:|---:|
| COCO | Place | 640 | 2.8273 | +0.0134 [−0.0001, 0.0273] | +0.0029 |
| | Color | 640 | 3.3182 | +0.0153 [−0.0011, 0.0329] | +0.0001 |
| | Detail | 640 | 1.6669 | −0.0002 [−0.0125, 0.0116] | −0.0015 |
| | Direction | 640 | 2.7004 | +0.0205 [0.0044, 0.0368] | +0.0056 |
| OVIS | Place | 175 | 2.6190 | +0.0152 [−0.0162, 0.0483] | +0.0060 |
| | Color | 175 | 2.9925 | +0.0097 [−0.0156, 0.0356] | +0.0107 |
| | Detail | 175 | 1.5236 | +0.0179 [−0.0029, 0.0399] | −0.0026 |
| | Direction | 164 | 2.5389 | +0.0629 [0.0226, 0.1023] | +0.0068 |
| | Motion | 156 | 2.1261 | −0.0063 [−0.0162, 0.0052] | +0.1851 |
| Open Images | Place | 563 | 3.1570 | +0.0223 [0.0074, 0.0376] | +0.0085 |
| | Color | 563 | 3.6277 | +0.0072 [−0.0134, 0.0291] | +0.0066 |
| | Detail | 563 | 1.6727 | +0.0108 [−0.0003, 0.0217] | +0.0042 |
| | Direction | 563 | 2.9879 | +0.0019 [−0.0149, 0.0192] | +0.0171 |

[All controls and intervals](../run/knowledge/study.json) include each rule, hidden and shuffled words, shuffled history, previously unseen pairs, calibration, failures and support bands. For COCO location the 640 types split into 55 unseen, 113 with 1–4 examples, 297 with 5–49 and 175 with 50+. Savings in those bands were −0.0010, +0.0116, +0.0016 and +0.0389 bits. In a choice between the real point and one half a narration away, the program scored 80.87%, history alone 80.08% and word alone 57.33%, with half credit for ties. Pointer continuity accounts for much of the result.

[Acquisition and retention](../run/knowledge/acquisition.json) compare masked memory, initial exposure and revision on the same questions. For reserved terms present in initial evidence, first exposure saved 0.0134 bits on COCO location (98 types), 0.0237 on Open Images (69) and 0.0096 on OVIS (31). **Every first-exposure interval across all fields included zero.** Later evidence helped some retained terms, including Open Images direction (+0.0214 bits [0.0089, 0.0353]). The improvement in OVIS motion after revision still left the learner behind the history control. Only 152 motion events informed the vote fit.

### Exploratory tests after the pointer result

* [Independent masks](../run/knowledge/grounding.json). Remove the pointer and all previous context. Score patches using the words in a category name. For each held-out image and category, measure how often a positive cell outranks a negative one, averaging equally across categories. The 4,515 questions cover 1,783 images and all 80 COCO categories. AUC was **0.6398** against **0.6183** for position alone, a paired gain of **0.0215 [0.0147, 0.0288]**. Appearance alone scored 0.5851, shuffled names 0.5825 and shuffled scores 0.4998. Cars improved from 0.601 to 0.700 over 163 questions. Cups fell from 0.489 to 0.471 over 120. Replacing the background using evaluation masks raised AUC to 0.6618. That intervention supplies privileged information. The score measures patch ranking and cannot establish shape or boundary recovery.
* **Two additional controls on the same masks.** Using only smoothed word counts from this pilot scored 0.6344, a gap of +0.0054 [0.0037, 0.0072] in favor of the fitted program. With history absent, the mixture mainly changes how much each field contributes. The [existing locator](../ground.py) reached **0.6870**, a gap of −0.0471 [−0.0560, −0.0378] for this pilot. We scored the two missing names at chance. The earlier model had 4,193,244 training events and finer location bins. This comparison shows what already works in the repository. It cannot separate the effects of algorithm, resolution and data volume.
* [View transfer](../run/knowledge/views.json). On eight uCO3D previews infer one of 884 terms from the source patch, extrapolate RGB flow from two views and predict a third. Color cost 4.803 bits versus 4.961 with the term hidden and 4.832 with terms permuted. Detail cost 1.551 versus 1.603 and 1.529. Permutation beat the proposed method for detail. These tracks can cross surfaces. There is no proof of persistent identity.
* [Interventions](../run/knowledge/interventions.json). Cycle through eight seeds and pair each word with the one half a sorted vocabulary away. All 2,260 programs replayed exactly and left pixels outside the address unchanged. **1,801 initial edits changed nothing.** Only 816 substitutions changed any pixel, including 527 of 1,417 noun-like starting words. The [eight evenly spaced examples](../run/knowledge/swaps.png) show weak color and gain changes. They fail to render recognizable subjects.

The next useful comparison is simultaneous prediction of hidden patches from other visible patches and motion across many independent scenes. Compare against color, position and flow alone, hold out identities and word types, and score retention before adding capacity. Preserve a fresh confirmation set for any rule suggested by these failures.

## Resources and reproduction

The [training input](../run/knowledge/statistics.json) contains 5,122 bytes of aggregate numbers. [Program weights](../run/knowledge/program.json) take 40 unsigned bytes if packed, excluding code. [Memory](../run/knowledge/memory.npz) uses 687,476 bytes compressed including words, raw counts, source IDs, revisions and votes. Shared files are `book.npy` (16,512 bytes), `grammar.npz` (2,337,675) and, for selecting addresses, `branch_affinity.npz` (27,059). The old `ground.npz` is used only for comparison.

A Runpod CPU pod (4 vCPUs, 8 GiB, Python 3.12, $0.14/hour) fitted only the votes from the aggregate numbers. The job had a 12-second fit timeout, a 420-second container lifetime and a scheduled stop. Creation to requested stop took about 36 seconds, roughly $0.0014 of compute at the listed rate, excluding storage and billing increments. Exit was verified. No raw data went to this pod. Local CPU work handled indexing, counts and evaluation. Repeating the same 2,260 color queries took 0.0066 seconds warm versus 0.5263 seconds cold, with identical outputs. This times memoization only. The separate study took 12.3 seconds after indexing and calibration, excluding downloads, additional diagnostics and rendering.

The existing locator now lazily loads its weights once per model. On a fixed stride through the same questions, 562 calls took **2.249 s before and 0.030 s after** on this machine. The full heatmap bytes matched. All 4,515 question scores were unchanged. This local timing includes the first file read and excludes input preparation. Run `python3 -m knowledge.time_ground` after preparing the data. See the [run ledger](../run/knowledge/ledger.json) for hashes and costs. Instantiate a new model after replacing weight files.

To reproduce the fitted votes without data access, use the standard library fitter with the published numbers. The tests also compare the result with the checkpoint.

```bash
python3 knowledge/fit.py < run/knowledge/statistics.json | diff - run/knowledge/program.json
```

For the pilot from public sources, use a fresh checkout, several GiB of free space, `curl` and the packages above. Downloads stay under ignored caches. One temporary parquet at a time is consumed. Compare the regenerated statistics and manifest with the frozen files before interpreting any score. The following replay preserves published outputs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for source in metadata coco ovis open
do
    python3 -m knowledge.fetch "$source" || exit 1
done
python3 -m motion.real
python3 -m knowledge.observations
python3 -m knowledge.calibrate
cmp cache/knowledge/statistics.json run/knowledge/statistics.json || exit 1
export KNOWLEDGE_RUN=cache/knowledge/reproduction
mkdir -p "$KNOWLEDGE_RUN"
cp run/knowledge/{statistics,program}.json "$KNOWLEDGE_RUN/"
python3 -m knowledge.study
cmp "$KNOWLEDGE_RUN/manifest.json" run/knowledge/manifest.json || exit 1
python3 -m knowledge.acquisition
python3 -m knowledge.grounding
python3 -m knowledge.views
python3 -m knowledge.interventions
python3 -m knowledge.inspect_words
```

The optional `knowledge.check_inspector` smoke test needs Playwright and Chromium at `/usr/bin/chromium`. The full-source path uses `--full` on each fetch and on observations. It selects all 40 COCO shards, all four COCO training narration files, all available OVIS VNG videos and the Open Images validation narratives. This larger path is untested. Use a separate cache checkout and output directory. Recompute statistics for changed inputs and fit a new program on a bounded Runpod job before evaluation. The command there is `python3 fit.py < statistics.json > program.json`. Copy both JSON files to the new output directory. Never reuse a changed source set as a fresh confirmation of an earlier exploratory finding.

### Sources

* [COCO](https://cocodataset.org/) training photos via [pinned Hugging Face shards](../shards.txt) and [Open Images](https://storage.googleapis.com/openimages/web/index.html) validation photos, joined to [Localized Narratives](https://google.github.io/localized-narratives/) by image ID. See Pont-Tuset et al., *Connecting Vision and Language with Localized Narratives*. The Open Images pilot considered 917 complete records in the first 24 MiB. The COCO instance archive and [WordNet](https://wordnet.princeton.edu/) index via NLTK are hash-checked evaluation inputs.
* [Video Localized Narratives](https://google.github.io/video-localized-narratives/) with official video grounding splits, [OVIS RGB frames](https://huggingface.co/datasets/QuanzhuNiu/OVIS_RGBD/tree/131d2a61dfb2130d15a8f766c0b15d5090af5397) and the existing [uCO3D preview selection](../motion/real.py). The latter favors short, compressible videos.
* [Download code](fetch.py) records versions in URLs. The manifest gives shard and narration hashes and hashes of encoded validation and video grids. The [view report](../run/knowledge/views.json) lists source video hashes. Original photos, videos, annotations and dictionary files remain subject to their respective terms. This distribution includes derived statistics and synthetic renders only.

### Keep source traces in less space

All four COCO training narration shards can stay available locally
in about 1.31 GB instead of 5.45 GB. Use
`python3 -m knowledge.narratives 0 1 2 3` from `latent_programs/`
to write verified gzip copies of the cached files. Add `--replace`
to remove each raw copy only after checking its SHA-256 against
the [original manifest](../run/concepts/manifest.json) and comparing
every decompressed block byte for byte. Under low disk space, run
the replace option from the start so only one temporary copy is needed.

Each gzip member covers one MiB of the original stream, except
possibly the last. The adjacent `.offsets` file records compressed
byte positions for fast access by `read_at`. If the index is absent,
the loader can still reach a record by scanning the gzip stream.
Use `knowledge.narratives.source` with the original path to read
the raw bytes in order. Plain files take precedence. To materialize
a raw copy for another application, for example, run
`gzip -dk cache/knowledge/ln0.jsonl.gz` when enough space is available.
