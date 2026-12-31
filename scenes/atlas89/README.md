# Atlas · Learning where words belong

Can a non-neural generator find visual evidence for words outside a fixed object dictionary? **Yes for some scene materials. Reliable object composition remains unsolved.** Atlas learns word-to-patch associations using only captions and pixels from a curated photo bank. It assembles each output from five different sources. The resulting collages often fracture the subject, and large portions still closely resemble the input photographs.

[Open the word explorer](explorer.zip?raw=true) by extracting the archive and opening `explorer.html` offline. Change the word over one of 24 held-out photographs. The predicted heat map changes while the reference mask stays fixed. Try scenery, materials, colors and object nouns.

## What happens when two objects exchange attributes?

![Eight first-seed tests showing original and swapped prompts in adjacent columns per method](changes.jpg)

For “a green banana and a brown giraffe,” swapping the adjectives leaves Atlas with exactly the same set of words. Its output stays identical. The [paired test](binding_rows.json) found the same behavior on **72 of 72** seeded swaps.

As a diagnostic, Partition renders the two phrases separately, then joins them in two panels. That preserves the local wording and breaks the symmetry. It still struggles to render both objects with the requested attributes. The sheet shows eight evenly spaced trials. [Credits](changes.json)

| Method | Changed / 72 | Correct pairings | Ties | Assignment score |
| --- | ---: | ---: | ---: | ---: |
| Atlas | 0 | 0 | 72 | 50.0% |
| Infill | 26 | 19 | 46 | 58.3% |
| Partition | 72 | 45 | 0 | 62.5% |
| SANA-Sprint | 72 | 49 | 0 | 68.1% |

CLIP assigns both images jointly to the two prompts. Ties receive half credit. Partition's improvement over Atlas was 12.5 percentage points with a prompt-paired 95% interval of 0 to 25 points. This [exploratory test](binding.json) reuses 36 supplemental prompts. Changes to irrelevant details can affect assignment. Partition supplies separate panels and has no shared layout. It is excluded from the primary head-to-head.

## Try it

From a full branch checkout in `scenes/atlas89`, use Linux and Python 3.10. No GPU or neural model is needed for fitting or rendering. Neural models are used by the external evaluators and the reference generator.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash assets.sh
python draw.py "A woman riding a horse on a country path." --seed 2313 --out horse.png
python draw.py "A red train beneath a snowy mountain." --seed 2313 --out train.png
python draw.py --replay horse.json --splice train.json --role sky --out change.png
```

Every PNG comes with an editable JSON program. For the horse example the central photo is 253429, the side strips are 422367 and 147788, and the top and bottom use 35880 and 2211. The program stores source rectangles, matching terms, scores, encoded materials, ownership fractions, credits and an output hash. The roles are positional. A top strip can contain something other than sky.

For standalone replay, extract [kit.zip](kit.zip?raw=true), install the same two packages and run these commands inside the extracted directory. It contains 14 programs from systematic first-seed samples.

```bash
python draw.py --replay fresh-00-atlas.json --out scene.png
python draw.py --replay fresh-00-atlas.json --splice fresh-48-atlas.json --role core --out changed.png
python draw.py --replay natural-16-hybrid.json --layer 0 --toggle --out hidden.png
```

## What the model learned

[Training](learn.py) grouped small regions by color, texture and edge directions. The result is a table relating **1,755 caption terms to 384 visual clusters** across 2,371 photos. The terms are normalized words, including duplicates in meaning and noisy associations. No category labels or masks enter the new fitter. The inherited source inventory can bias what it learns. The prior [Infill generator](../infill88/README.md) still uses labeled masks and layouts.

On 562 withheld images it assigned five-caption bundles to the correct images in 89.4% of all two-image comparisons. This is an easy relative test with overlapping pairs. Picking the right image from all 562 worked only 10 times. Median rank was 65.5.

[Localization](pointing.json) evaluated 2,440 category–image pairs using segmentation annotations only for scoring. AUC is the probability that a mostly-inside patch scores above a mostly-outside patch, with ties split evenly. Random ordering averages .5.

| Region type | Cases | Center prior | Shuffled associations | Atlas |
| --- | ---: | ---: | ---: | ---: |
| Materials and scenery | 1,320 | .361 | .506 | .614 |
| Individual object categories | 1,120 | .663 | .496 | .546 |
| All | 2,440 | .500 | .502 | .583 |

Atlas beats the shuffled control in both groups. The center prior still wins for objects, which are commonly centered in this collection. In the subset whose category words occur in the image captions, Atlas also trails the center prior (.564 versus .622). Correlated context can mimic object understanding.

## Held-out generation at 1024 × 1024

Download a gallery and open `viewer.html` offline. Each includes both seeds, caption ranks, program details and photo credits.

- [Broad test](fresh.zip?raw=true) with 48 Flickr8k and 48 COCO prompts
- [Unrecognized subjects](focus.zip?raw=true) with 32 further captions lacking a dictionary match
- [Person–object pairs](natural.zip?raw=true) with 16 new and 16 previously tested captions
- [Color and texture](confirm.zip?raw=true) with 48 additional T2I-CompBench prompts

![First seed for every twelfth broad prompt](fresh.jpg)

The [primary test](results.json) uses two fixed seeds per prompt and the same inputs for each method. Hits count images whose requested caption ranked first among 96 according to CLIP. Detection requires all named target classes on the eligible 40 COCO prompts. The aesthetic score is a learned proxy. Diversity measures CLIP distance between seeds and can increase when the output goes off topic.

| Method | Hits / 192 | Cosine | Aesthetic | Detected / 80 | Diversity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Infill | 73 | .2534 | 4.84 | 60 | .153 |
| Lexical | 64 | .2423 | 4.23 | 59 | .225 |
| Shuffled | 53 | .2423 | 4.19 | 61 | .194 |
| Atlas | 74 | .2474 | 4.17 | 67 | .196 |
| Route | 77 | .2568 | 4.78 | 60 | .157 |
| Hybrid | 78 | .2545 | 4.71 | 65 | .155 |
| Visual | 5 | .1944 | 4.24 | 23 | .327 |
| SANA-Sprint, one step | 184 | .3193 | 6.44 | 80 | .083 |

**Which evidence helps?** Lexical uses donor-caption overlap and seam matching. Atlas also scores how well each patch matches the words. Shuffled permutes the learned cluster scores. Visual removes direct caption matching. Atlas improved top-1 accuracy over Shuffled by 10.9 points [3.6, 18.2] and over Lexical by 5.2 points [−1.0, 11.5]. Its mean cosine improved by .0050 [.0014, .0087] over Lexical. The five hits from Visual show how dependent the full system remains on caption retrieval.

**Which system should render a scene?** Route keeps Infill when the parser names an object and uses Atlas otherwise. Hybrid also mixes Atlas into the background of recognized scenes. Hybrid gained five hits over Infill, a 2.6-point improvement [−2.6, 8.3], while scoring lower on aesthetics. The main sample included only [nine prompts](coverage.json) with no explicit match.

**Does this extend beyond the dictionary?** On the separate [32 unresolved prompts](supplement.json), hits were 29/64 for Atlas, 26 Lexical, 23 Infill, 4 Visual and 64 SANA-Sprint. The Atlas–Infill difference was +9.4 points [−9.4, 26.6]. On color and texture the ordering reversed. Atlas reached 31/96, Infill 48 and SANA-Sprint 96. Candidate sets differ across tests.

**Do the objects fit together?** On the 16 new pair captions, both subjects were detected in 17/32 Atlas, 25 Infill, 23 Hybrid and 30 SANA-Sprint renders. Relative geometry matched the permissive [reference-box tolerances](pair.py) in 4, 10, 10 and 8 cases respectively. A valid composition can differ from the dataset photograph. [Absolute box scores](position.json) include missed detections as zero.

## Quality, reuse and costs

In a shuffled [thumbnail review](quality.zip?raw=true), I rated the main subject coherent in 2/24 Atlas images, 1 Lexical, 20 Infill and 24 SANA-Sprint. These are [assistant judgments](quality.json), sensitive to resolution and recognizable styles. The patch method can score well on nouns while cutting through faces, objects or limbs.

[Atlas used 657 distinct photos](novelty.json) across 1,280 tile selections for 256 broad and pair outputs. All 256 hashes differed. No within-method pair or registered source matched within .05 RGB RMSE at 32 × 32. However, **40.45% of 574,754 textured 16 × 16 patches** correlated at least .95 with a registered source patch after aligning the crops. Ownership limits and distinct whole-image hashes still allow extensive reuse. SANA-Sprint's training bank was unavailable for a comparable audit.

[Timing](compare.json) covers 24 matched first-seed requests on an AMD EPYC 9254 host with 5.1 CPU cores of quota, 62 GB host RAM quota and one L4. Only SANA-Sprint used GPU compute for generation. Times include PNG writes. Estimated cost uses mean latency and the full host at $0.69/hour. Setup, fitting, loading, scoring, storage and idle time are excluded.

| Method | Median / p95 ms | Peak RSS MiB | GPU allocated GiB | USD per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| infill | 280 / 601 | 320 | 0.00 | 0.0591 |
| lexical | 184 / 189 | 152 | 0.00 | 0.0352 |
| shuffled | 183 / 189 | 153 | 0.00 | 0.0351 |
| atlas | 186 / 191 | 153 | 0.00 | 0.0357 |
| route | 283 / 605 | 329 | 0.00 | 0.0593 |
| hybrid | 333 / 636 | 330 | 0.00 | 0.0688 |
| visual | 181 / 185 | 153 | 0.00 | 0.0346 |
| SANA-Sprint | 680 / 690 | 6428 | 10.17 | 0.1323 |

A clean refit reproduced the learned bank, localization records and all 2,240 main CPU images byte for byte. The release checks replayed all 14 programs, reversed a core exchange and a layer edit, and verified 168 text-to-image draws. The explorer and all four galleries passed offline Chromium tests.

The next experiment should preserve modifier–noun pairs in a shared scene program and test controlled swaps there. Unconstrained patch replacement is a poor choice for the foreground given the fragmentation and source reuse.

[Reproduction guide](REPRODUCE.md) · [Main plans and scores](logs.zip?raw=true) · [Supplemental plans](confirm_logs.zip?raw=true)

Keep the credits in the galleries and programs with adaptations. COCO annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source photos are credited individually under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Photographic adaptations retain CC BY-SA 2.0. Reference images come from SANA-Sprint.
