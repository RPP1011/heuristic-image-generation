# Prompt lab

Write an image prompt from one noun phrase or fill the spatial gap between
two subjects. The browser and Node use the same [planner](../../docs/prompts.mjs)
and [caption memory](../../docs/prompt-memory.json). This produces **text
and a proposed relation**. It has no image decoder for arbitrary subjects.
The separate [browser generator](../postcard/WEB.md) covers seven settings.

From the repository root with Node 20 or newer, try

```sh
node latent_programs/promptcraft/generate.mjs "Two striped zebras" --seed 2
node latent_programs/promptcraft/generate.mjs "A blue vase on" --json
node latent_programs/promptcraft/generate.mjs "A brick building ___ a yellow bus" --choice 0
node latent_programs/promptcraft/generate.mjs --seed 27
```

For example, “Two striped zebras” becomes “Two striped zebras in a grassy
field. Keep the main subject in sharp focus. Broad pools of light and cool
shadows.” The count and coat description came from the input. The pairing
of zebra with “in a field” occurred in 357 training images. “Grassy” was
associated with “field” in 1,460 images, independently of the zebra. The
framing and light are programmed suggestions. These counts make no claim
about how often the complete phrase occurred.

The JSON exposes the original input, seed, lookup noun, proposed relation,
evidence, preset choices and ranked alternatives. Blank input samples a
frequent subject. Click a continuation or pass its zero-based index via
`--choice` to select it explicitly. An existing relation takes precedence.
When “and” or a blank joins two noun phrases, the [pair matcher](../../docs/composition.mjs)
checks both directions. See the [27 worked examples](EXAMPLES.md).

## Adaptation from RSI

[RSI's v12 system](https://github.com/lidangzzz/RSI-heuristic-learning/blob/5a7867fab7fb1b91cc06e1866398833899be3612/src/cola_hl/policy_v12.py)
classifies grammatical acceptability on CoLA. This independent implementation
borrows corpus construction counts, separate local and distributional evidence,
character n-gram neighbors, explicit rules and grouped evaluation. It imports
no classifier, fitted coefficients, source code or CoLA examples.

1. The [builder](fit.py) finds a noun, optional participle, preposition,
   determiner and object in English captions. It recognizes a limited set
   of modifiers and uses WordNet to check nouns. Count each distinct triple
   once per image. Keep triples with support from at least three images and
   an object phrase observed at least twice. Store only aggregates.
2. Rank by log count plus 0.02 times positive pointwise mutual information
   in bits, discounted by count / (count + 8). PPMI compares the frequency of
   a preposition and object given the subject to their overall frequency.
   Use seeded sampling over at most five choices. The pair matcher conditions
   on both nouns and ranks by counts alone.
3. The memory contains 8,128 triples for 869 subject heads, 613 nouns with
   modifier counts and 3,383 additional WordNet noun mappings. The latter
   use the first noun sense and at most eight hypernym steps to an anchor
   with multiple observed contexts. For “sparrow”, borrowed evidence for
   “bird” stays labeled. A character 3–5 gram TF-IDF cosine match alone can
   suggest a spelling, never silently substitute it.
4. A clause, negation, unsupported pair or unknown noun can prevent a fill.
   The shipped planner still offers framing and lighting defaults. Its rules
   miss many paraphrases, can misread verb attachments or noun senses, and
   reflect the subject and setting biases of the captions. An unsupported
   `___` stays visible. None of these counts imply physical verification.

## Held-out caption completion

The [protocol](PROTOCOL.md) groups COCO train2017 captions by image before
fitting. The training portion has 473,266 captions from 94,603 images.
The [reserved results](heldout.json) cover 16,201 distinct image–subject
queries from 8,937 images and 1,535 subject types with an extracted event.
Of those queries 15,459 had at least one suggestion, 160 via WordNet.
For each query we hide the continuation. A hit requires matching both the
preposition and object head of an extracted continuation on that image.

| Method | First suggestion | Any of first three | First three, equal weight per type |
| --- | ---: | ---: | ---: |
| Overall popularity | 4.22% | 9.53% | 10.71% |
| Conditional count | 18.79% | 31.42% | 19.81% |
| Conditional count with PPMI | 18.84% | 31.41% | 19.81% |

Conditioning on the subject helped. The additional score gave no clear
gain over counting. Most exact completions were missed, especially with
equal weight per subject. The score measures a particular caption extractor
and ranking, before sampling. It does not measure human preference, paired
gap accuracy or the quality of any rendered image. This separate text
split is unsuitable as evidence on the project's frozen visual benchmarks.

## Reproduce

No install or paid compute is needed for the shipped planner. Rebuilding
uses Python 3.11+ with the standard library. From `latent_programs/`, place
[COCO 2017 annotations](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip)
and [WordNet 3.0](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip)
in `cache/knowledge/` as `annotations.zip` and `wordnet.zip`. The builder
checks digests and reads only the training caption member from the COCO archive.

```sh
python3 -m promptcraft.fit fit
python3 -m promptcraft.fit dev | node promptcraft/evaluate.mjs
python3 -m promptcraft.fit test | node promptcraft/evaluate.mjs
```

The published test has been opened. Use fresh evidence for future selection.
COCO captions are by the [COCO Consortium](https://cocodataset.org/#termsofuse)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The shipped
data are extracted and aggregated. WordNet 3.0 is copyright 2006 Princeton
University, distributed under its [license](../../docs/WORDNET-LICENSE.txt).
