# Lexicon · Learning which subjects to draw

**The new vocabulary helped most when captions omitted a familiar name.** Lexicon matched 26 of 96 such images to the correct caption, up from 15 with Vista. On the broad test it gained five matches and lost three. That leaves a large gap to SANA-Sprint, which matched 186 of 192 broad images.

[Run it locally](#try-the-generator) · [Reproduce the experiment](REPRODUCE.md) · [Download full-size examples](examples.zip?raw=true) · [View the scores](results.json) · [Download raw logs](logs.zip?raw=true)

![Fixed sample of mapping decisions with Vista, Lexicon and Sprint renders](changes.jpg)

The last column shows whether the additional Selective rule would accept the change. For example, the system can infer a suitcase from “brief cases” and a phone from “iPhone.” But on broad case 37, “Snow mountain” introduces a person. A high association in sports photographs is weak evidence for what belongs in a landscape. In case 3, a fedora becomes a separate object instead of sitting on the ostrich's head. [All new mappings on the broad and implicit sets](changes.json)

## Paired 1024 × 1024 benchmark

Each of 192 new prompts was rendered at two seeds with four CPU variants and one-step SANA-Sprint 1.6B, for 1,920 benchmark images. Candidate captions and seeds were the same for all methods. OpenCLIP ranked the original, unmodified prompt against the other captions in its test set. The first three columns count images where the requested caption ranked first. The final columns count CPU programs with no foreground layers. Model exposure to these prompts during Sprint training is unknown.

| Method | Broad /192 | Pairs /96 | Implicit /96 | Broad background-only | Implicit background-only |
|---|---:|---:|---:|---:|---:|
| Vista | 60 | 54 | 15 | 36 | 54 |
| Ancestry | 60 | 55 | 16 | 32 | 46 |
| Caption | 61 | 56 | 27 | 26 | 24 |
| Lexicon | 62 | 57 | 26 | 26 | 30 |
| SANA-Sprint | 186 | 94 | 91 | — | — |

- [Broad gallery](fresh.zip?raw=true) covers 48 PartiPrompts and 48 COCO validation captions.
- [Pair gallery](natural.zip?raw=true) covers 48 additional captions with two explicitly named objects.
- [Implicit gallery](focus.zip?raw=true) covers 48 captions without a literal COCO category or baseline alias. At least two other captions of each source photograph name a prominent annotated category. Some selected captions do not imply that object. This set is a diagnostic for contextual inference.
- Extract each ZIP and open `viewer.html` offline. Switch seeds, inspect planned layers and see what evidence led to a substitution.

Compared with Vista, Lexicon changed the broad match rate by 1.0 percentage points [-2.1, 4.7], the pair rate by 3.1 [0.0, 8.3] and the implicit rate by 11.5 [3.1, 21.9]. Brackets show [95% paired bootstrap intervals](results.json) clustered by prompt. Caption alone had one more implicit match than the combined method. The results give no clear reason to prefer Lexicon over Caption on this set.

## Did the right objects appear together?

| Method | Broad named classes /76 | Both pair subjects /96 | Both placed /96 | Implicit target /96 |
|---|---:|---:|---:|---:|
| Vista | 38 | 26 | 3 | 5 |
| Ancestry | 39 | 27 | 5 | 9 |
| Caption | 40 | 26 | 3 | 24 |
| Lexicon | 40 | 27 | 5 | 21 |
| SANA-Sprint | 65 | 86 | 37 | 63 |

Faster R-CNN uses a 0.5 confidence threshold. The placement check additionally compares the relative offsets and size ratio to one valid reference photograph. The implicit target is only a proxy for the original scene. See [measurement details](REPRODUCE.md) and [geometry results](compare.json).

## Does abstaining prevent unwanted subjects?

We checked the new proposals against non-crowd instance annotations on 24,293 captions from 4,856 other COCO validation images. The non-neural parser operates on each caption alone. We can check COCO category proposals against the photo, but cannot score LVIS-only categories here.

| Method | Proposals | Checkable | Supported | Unsupported | Support rate |
|---|---:|---:|---:|---:|---:|
| Ancestry | 1,420 | 774 | 596 | 178 | 77.0% |
| Caption | 2,980 | 2,980 | 2,393 | 587 | 80.3% |
| Lexicon | 3,539 | 2,915 | 2,347 | 568 | 80.5% |
| Selective | 1,342 | 1,284 | 1,177 | 107 | 91.7% |

Selective gave up 1,170 supported proposals while dropping 461 unsupported proposals. Even a correct photo association can add a subject the user never requested. For instance, 4,003 of 4,915 training images linked to “snow” had a qualifying person instance. That says little about whether “snow” is a name for a person. [Support intervals](support.json)

The Selective rule was developed after inspecting traces. We verified all 384 selective outputs by rendering and matching their PNG hashes to Vista or Lexicon before reusing the corresponding score. Selective matched 60 broad, 56 pair and 19 implicit images. Its decisions use no neural scores. [Selective results](routing.json)

## What if the planner had the answer?

This diagnostic deliberately leaks one category from the source photograph. Vista received either the original caption, the caption plus that category, or the caption plus a different category from a fixed permutation. The two injections have the same category frequencies. Retrieval always uses the original prompt.

| Input to Vista | Appended category in plan | Source category detected | Correct caption first |
|---|---:|---:|---:|
| Original | — | 5/96 | 15/96 |
| Source category added | 96/96 | 45/96 | 20/96 |
| Wrong category added | 96/96 | 5/96 | 10/96 |

The source label improved detection versus the original by 41.7 percentage points [29.2, 55.2], but improved caption matching by only 5.2 points [−5.2, 14.6]. Even with the label present in every program, 51 images lacked a confident detection. A label can help without resolving what the object looks like, what it is doing or where it belongs. The labels can also be incidental to the supplied text. [Diagnostic scores](oracle_results.json) · [Raw records](oracle.zip?raw=true)

We separately revisited the 44 background-only renders from [Contour](../contour67/README.md). Lexicon added foreground layers in 16 cases and improved top-one matches from 2 to 8. Selective added six and matched four. These images motivated development and do not count toward the fresh test. [Replay results](backtest.json) · [Raw records](probe.zip?raw=true)

**Next test.** Give the planner the same two object names and change only the relationship, such as wearing a hat versus holding one. Evaluate attachment to the head or hand and whether the rendered objects remain recognizable. This would directly test the failure in broad case 3.

## Quality, variation and cost

| Method | Broad alignment | Aesthetic | Seed distance | Median ms | p95 ms | Peak host GB | GPU GB | USD /1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vista | 0.2393 | 5.289 | 0.104 | 582 | 754 | 0.37 | 0.00 | 0.0403 |
| Ancestry | 0.2392 | 5.374 | 0.107 | 571 | 647 | 0.37 | 0.00 | 0.0382 |
| Caption | 0.2374 | 5.356 | 0.110 | 506 | 694 | 0.37 | 0.00 | 0.0357 |
| Lexicon | 0.2379 | 5.381 | 0.112 | 463 | 595 | 0.37 | 0.00 | 0.0324 |
| SANA-Sprint | 0.3189 | 6.678 | 0.083 | 790 | 821 | 6.77 | 10.92 | 0.0569 |

The aesthetic estimate is a linear head on OpenCLIP features. Seed distance is one minus the cosine similarity of the two image embeddings. A high distance can reflect unstable subject identity. Neither metric measures human preference. We have no human quality ratings.

All 384 images per method had unique PNG hashes. At 32×32 resolution Vista had 12 near-duplicate pairs, Lexicon had seven and Sprint had zero. The programs still reuse drawings and appearance sources, so [the duplicate check](repeat.json) cannot establish novelty against training data.

[Timings](compare.json) cover the same 24 broad prompts and first seed, including PNG writes. The A4000 host had a Xeon Gold 6133 CPU with a 6.8-core quota. The CPU methods used one worker and no GPU. Memory is process peak RSS and peak GPU tensor allocation. At $0.25 per pod-hour, the estimates project average single-image latency to 1,000 images and exclude setup, training, storage, evaluation and idle time. Shared workloads differed, so small speed differences are inconclusive.

## Try the generator

Download [kit.zip](kit.zip?raw=true) and extract it into an empty directory. It includes six portable programs. [examples.zip](examples.zip?raw=true) adds the full-size PNGs. In the extracted directory, run the following commands with Python 3.10.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-28.json --out fireplug.png
python draw.py --replay focus-28.json --layer 0 --tone blue --out blue.png
```

Each PNG is accompanied by a JSON program with source credits, exact text spans, class decisions, layout, drawing data and seed. Keep it with the render. For new prompts add the compressed [fields](../vista65/fields.zip?raw=true), [poses](../gesture64/poses.zip?raw=true), [vectors](../relief60/vectors.zip?raw=true), [strokes](../relief60/strokes.zip?raw=true) and [parts](../parts61/parts.zip?raw=true) archives beside the scripts. Alternatively, from the checkout run `source env.sh` in `scenes/lexicon68`.

```bash
python draw.py "A poodle beside a fireplug" --seed 27 --out scene.png
python draw.py --group focus --case 1 --method vista --out before.png
python draw.py --group focus --case 1 --method lexicon --out after.png
python draw.py --group fresh --case 23 --method selective --out snow.png
```

## How a phrase becomes a drawing

The baseline is [Vista](../vista65/README.md). It has literal COCO class names, aliases, an existing LVIS vocabulary, contextual fallbacks and a renderer with 820 categories. This experiment changes the foreground parser. Background selection still uses the original prompt and avoids the images used in the foreground. A binding can therefore indirectly change the background, pose and layout. The renderer and all its drawing sources are shared. No neural model participates in training, choosing or drawing our images.

- **Ancestry** uses a symbolic dictionary. Starting at the first noun sense, it searches up to six WordNet edges for a unique closest supported category. The compiler records 18,222 phrase paths. The runtime applies a tighter depth limit and grammatical checks. This is supplied linguistic knowledge.
- **Caption** learns associations from captions and instance annotations for 118,287 COCO training images. It counts single terms and adjacent pairs against visible classes, discounts common classes and terms co-occurring with the direct name, and rewards confirmation by other captions. It retains 13,628 candidates before final filtering.
- **Lexicon** combines both signals. It protects recognized spans, considers the longest candidate first and records competing evidence. A modifier rule can treat “orange” as a color across intervening words. The learned substitutions are associations. They need not be synonyms.
- **Selective** is a follow-up control. It can reject an entire sentence's proposed changes. Agreement between sources passes. Ambiguous paths and weak or conflicting associations face stricter tests. Inspect [the rule](selective.py) and [the chosen branches](routes.json).

The six examples use seed A on pair case 19, broad cases 19, 23 and 56 and implicit cases 1 and 28. They illustrate behavior, including failures. The galleries use 208-pixel previews. Scores come from the original full-resolution PNGs.

WordNet 3.0 is distributed under the [Princeton license](WORDNET-LICENSE.txt). The taxonomy compiler reads [LVIS category metadata](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/lvis_v1_categories.py). COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations of traced artwork retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. Source credits are embedded in the galleries and portable examples. SANA-Sprint supplied the separate reference images.
