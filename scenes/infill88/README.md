# Infill · Can the generator recover a missing part?

A vote across other examples of the same class recovered **75.0% hidden-region IoU** in a controlled test. The improvement in full scenes was much less certain. Correct first-place caption matches rose from 88 to 93 of 192, while SANA-Sprint reached 188. The main gap remains large.

[Download the shape lab](lab.zip?raw=true) and open `recovery.html` offline. Drag the divider to compare predictions with the original, switch methods and inspect neighbor scores and photo credits. The peach region marks the part that was hidden.

![Eight masked examples including a microwave, scissors, zebra and fork](recovery.jpg)

## Run it

The CPU generator learns from annotated photographs using counts, geometry and nearest examples. No neural model guides training, generation, sampling or selection. The reference and evaluators use separate neural models. See the [reproduction guide](REPRODUCE.md) for the pinned environment and refit.

From a full checkout of this branch, in `scenes/infill88`, run the following on Linux with Python 3.10.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash assets.sh
python draw.py "A woman riding a horse on a country path." --seed 2313 --out horse.png
python draw.py --replay horse.json --method cutwork --out before.png
python draw.py --replay horse.json --layer 0 --place .68 .62 .57 --front --out moved.png
```

The example selects the person and horse from photo 147788, then combines scenery from 553232 and 243845. Each PNG has an editable JSON program containing the parsed request, source rectangles, masks, other examples, placement, texture data, coverage, credits and image hash. New prompts use the full generator.

For an offline comparison without a checkout, extract [kit.zip](kit.zip?raw=true). With the same two Python packages, run the following inside the extracted directory.

```bash
python draw.py --replay case-00.json --out repaired.png
python draw.py --replay case-00.json --method cutwork --out before.png
python draw.py --replay case-00.json --method weave --out redrawn.png
```

The kit contains eight cases selected across the range of added mask area among changed renders. These illustrate how the operation works. The galleries include every output, including unchanged cases.

## What changed

[Cutwork](../cutwork87/README.md) chooses segmented subjects, sometimes together, and repositions them over scenery. Removing another object can leave holes. A source photograph can also end partway through a subject. [Infill](complete.py) identifies those possible gaps, retrieves up to seven similar shapes from other photos and paints supported additions. All six methods use identical initial layers, scenery and geometry.

| Method | Operation |
| --- | --- |
| Cutwork | Preserve the original foreground |
| Close | Fill short gaps by morphological closing and extend the nearest visible color |
| Vote | Infer shape by weighted agreement and extend the nearest visible color |
| Infill | Use the same shape and supply color detail from up to three matched donors |
| Blend | Mix 36% donor appearance into the visible subject and use donor color for additions |
| Weave | Replace the full subject texture with the donor mixture while retaining the anchor silhouette and color statistics |

### What the shape test shows

The [challenge](challenge.py) masks a band, an edge and an interior patch on each of 463 photographs excluded from the shape index. It supplies the true class, tight rectangle and occluder. This setup makes recovery easier than estimating the extent of a clipped subject in a generated scene.

| Hidden region | Mirror | Single match | Vote / Infill |
| --- | ---: | ---: | ---: |
| Band | .463 | .770 | .796 |
| Edge | .395 | .591 | .616 |
| Interior | .321 | .819 | .839 |
| All 1,389 trials | .393 | .727 | .750 |

[Mean hidden IoU](recovery.json) increased by .0237 over one match, with a paired 95% bootstrap interval of [.0179, .0296]. Color error went the other way. Mean absolute error rose from 31.59 for nearest visible color to 33.71 for Infill and 43.62 for Weave on a 0–255 scale. Shape voting is the part with clear evidence of benefit on this task.

## Full scenes against SANA-Sprint

Browse [96 new broad prompts](fresh.zip?raw=true), [48 additional captions](confirm.zip?raw=true), [32 person–object pairs](natural.zip?raw=true) or [32 reused action prompts](focus.zip?raw=true). Extract a gallery and open `viewer.html`. Both seeds, ranks, Infill programs and source credits are available. The sheets and galleries show reduced previews of the 1024 × 1024 outputs.

![Systematic first-seed sample from the broad test](fresh.jpg)

The [main set](holdout.json) has 24 Flickr8k, 24 complex T2I-CompBench and 48 COCO captions, two seeds each, matched across methods. Hits count images where the requested caption ranks first among all 96 under CLIP. Detection requires every eligible named category at confidence .5 or above in a 27-prompt subset. Diversity is mean between-seed CLIP distance. It can increase when generation drifts away from the prompt. Aesthetic scores are model estimates.

| Method | Hits / 192 | CLIP cosine | Aesthetic | Detected / 54 | Diversity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cutwork | 88 | .2571 | 4.74 | 43 | .134 |
| Close | 89 | .2570 | 4.74 | 43 | .135 |
| Vote | 89 | .2571 | 4.75 | 43 | .134 |
| Infill | 93 | .2568 | 4.75 | 44 | .135 |
| Blend | 87 | .2546 | 4.73 | 40 | .128 |
| Weave | 66 | .2471 | 4.46 | 34 | .118 |
| SANA-Sprint, one step | 188 | .3182 | 6.49 | 54 | .085 |

[Infill changed 101 of 192 images](effects.json). Against Cutwork the hit rate rose 2.6 percentage points, with a prompt-paired 95% interval of −0.5 to +6.3. Mean cosine fell .00022. The hit-rate gap to SANA-Sprint was 49.5 points [40.6, 58.3]. See [all methods and paired intervals](results.json).

The [additional set](supplement.json) uses 24 Flickr8k and 24 COCO prompts because too few unused complex prompts remained under the exclusion rules. Among 48 candidate captions, Infill scored 53/96, Cutwork 52, Weave 48 and SANA-Sprint 94. The interval for Infill's change over Cutwork was −3.1 to +5.2 points. The aesthetic proxy improved by .040 [.009, .072]. The two tests have different candidate sets and difficulty.

### Where the gap remains

- **Vocabulary.** [The parser](coverage.json) matched an explicit object in 60/96 broad prompts. Infill scored 79/120 on these renders and 14/72 on the rest. SANA-Sprint scored 118 and 70. This split is exploratory. Prompt source and difficulty differ substantially. On the additional set only five prompts lacked a match, with Infill scoring 5/10 on them.
- **Composition.** For the 16 new person–object pairs, both were detected on 22/32 Infill and 30/32 SANA-Sprint renders. Relative placement met the loose tolerance on 12 and 10 respectively. The other 16 pairs are reused. [Absolute box overlap](position.json) averaged .127 versus .167 across the 96 eligible category instances in the broad and pair sets with misses scored as zero. Many other placements can satisfy a caption. On the reused action set both objects appeared to the detector in 29/64 versus 63/64. That test says little about whether the action itself was correct.
- **Visual quality.** I rated the main subject coherent on 20/24 Infill thumbnails, 19 Cutwork, 6 Weave and 24 SANA-Sprint. This is a small assistant review with shuffled method order. Recognizable styles, low resolution and correlated outputs limit it. See [review sheets](quality.zip?raw=true) and [ratings](quality.json).
- **Reuse.** Infill used 199 foreground photos across 256 broad and pair images. In 78 of 114 multi-layer scenes all foreground layers came from one photo. All 256 image hashes differed, and no pair or source photo fell below .05 RMSE at 32 × 32. In textured 16 × 16 anchor-interior patches, 6.33% correlated at least .95 with the registered photo. Weave reduced that to .014% at substantial cost to recognition. These [checks](novelty.json) cannot rule out copying, especially from other donors. SANA-Sprint's training set was unavailable.

The next priority is testing whether phrases outside the 80-class inventory can directly select and compose scene elements. The current fallback can force a landscape or unfamiliar object into an unrelated familiar class. A useful control would hold the background and seed fixed and change only the phrase, checking whether the right subject changes without destroying the scene.

## Resource use

[Single-worker timing](compare.json) covers the same 24 first-seed requests on an AMD EPYC 9254 host with 5.1 CPU cores of quota, 62 GB RAM quota and one L4. Only the reference uses GPU compute for generation. Times include PNG writes. Mean latency at $0.69/hour for the host gives the following estimates, excluding installation, loading, training, storage, idle time and evaluation.

| Method | Median / p95 ms | Peak RSS MiB | GPU allocated GiB | USD per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| cutwork | 198 / 253 | 254 | 0.00 | 0.0389 |
| close | 235 / 374 | 253 | 0.00 | 0.0477 |
| vote | 276 / 516 | 340 | 0.00 | 0.0586 |
| infill | 270 / 518 | 342 | 0.00 | 0.0580 |
| blend | 322 / 500 | 339 | 0.00 | 0.0662 |
| weave | 311 / 506 | 340 | 0.00 | 0.0651 |
| SANA-Sprint | 683 / 690 | 6399 | 10.17 | 0.1335 |

A clean refit reproduced all 1,920 main CPU renders and 1,389 recovery records byte for byte. The [release checks](checks.sh) also exercise 144 renders from text, all 48 kit variants and layer edits. The four galleries and the shape lab passed offline Chromium checks.

[Reproduction guide](REPRODUCE.md) · [Main logs](logs.zip?raw=true) · [Confirmation logs](confirm_logs.zip?raw=true) · [Recovery trials](recovery.zip?raw=true)

Keep the credits in the galleries and programs with adaptations. COCO annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source photos are credited individually under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Photographic adaptations retain CC BY-SA 2.0. Reference images come from SANA-Sprint.
