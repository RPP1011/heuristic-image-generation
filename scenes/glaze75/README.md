# Glaze · more subjects and an inspectable shading model

**The best tradeoff was adding subjects only when the old planner missed them.** Extend filled 22 of 40 empty broad-test images. Retrieval rose from 77 to 82 of 192, with uncertainty spanning zero. SANA-Sprint reached 169. The five CPU methods and one reference produced 2,304 primary images at 1024 × 1024. The follow-ups below use separate scores.

[Browse the broad comparison](fresh.zip?raw=true) or [inspect the paired color assignments](natural.zip?raw=true). Extract each archive in its own folder and open `viewer.html`. Select a prompt and seed. The layout control shows nominal object bounds, and the color gallery can swap the two adjectives. Both viewers work offline.

![A color modifier lost inside a multiword name, then restored in a post-hoc correction](repair.jpg)

## Try it locally

Extract [kit.zip](kit.zip?raw=true) and run these commands in the extracted folder with Python 3.10. The kit includes the trained decision trees, 852 flat source drawings, and five complete scene programs. No GPU or neural framework is needed.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --method illustration "A whale and a red balloon" --setting coast --out sea.png
python draw.py --replay sea.json --layer 0 --replace shark --tone pink --out edit.png
python draw.py --replay natural-06.json --trace 72 72 --out pair.png
python draw.py --vocab
```

The lightweight illustration mode uses only the new materials and simple backgrounds. To try the color correction above, also extract [bind.zip](bind.zip?raw=true) here and run `python bind.py natural-06.json --out corrected.png`. [examples.zip](examples.zip?raw=true) contains the original five renderings and their programs.

For the full hybrid planner, use a checkout of this branch with the sibling experiments present. From `scenes/glaze75` run the following.

```bash
source env.sh
bash archives.sh
python draw.py --method extend "A cat next to a blue balloon" --seed 27 --out hybrid.png
python draw.py --case 6 --out cat.png
```

The JSON records matched words, source names, colors, control points and placement. On a new material, `--gain` scales the predicted channel shift and `--warp` scales the displacement grid. The trace shows the first tree's path at a 144 × 144 source coordinate. Transparent pixels have no shading prediction.

## What changed

[Joint](../alloy71/README.md) deforms and combines pairs of photographic regions, arranges them with learned statistics and uses procedural people and scenery. The new parser links 1,695 phrases to 852 named drawings from [Microsoft Fluent Emoji](https://github.com/microsoft/fluentui-emoji/tree/1ffb34c752ecf5d402f04cfb4b392c77f57c54bc). These are existing designs. The generator learns a local shading operation from paired flat and color editions. Each subject uses a model trained on the other four families. The model has no access to the target color edition at inference.

Across 852 illustrations, mean absolute channel error on sampled opaque pixels was 27.23 for the flat source, 20.81 for a model using only color and chroma and 20.29 for the full model. Most of the reduction came from palette mapping. Shading is not a learned model of object geometry.

Extend adds missing subjects. Glaze also replaces existing matches. Flat follows Glaze's plan without the predicted shift. Neutral uses Glaze's shading and removes explicit color overrides from new materials. Each active variant deforms the drawings, fits a simple layout and uses the same background as Joint. Scenes with articulated figures keep their original rendering. The integration changes placement as well as vocabulary. Only contrasts among Glaze, Flat and Neutral hold the new geometry fixed.

## Broad results

Each of 48 DrawBench prompts and 48 COCO validation captions received two seeds. The first columns count images whose correct caption ranked first among all 96. Detection requires all requested annotated classes on the 68 eligible COCO images. The aesthetic estimate is a model prediction. Seed distance measures variation between two image embeddings. Larger distances can reflect errors.

| Method | DrawBench / 96 | COCO / 96 | Total / 192 | Detection / 68 | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 37 | 40 | 77 | 41 | 5.354 | .118 |
| Extend | 37 | 45 | 82 | 39 | 5.488 | .115 |
| Neutral | 29 | 45 | 74 | 20 | 5.651 | .090 |
| Flat | 39 | 44 | 83 | 18 | 5.548 | .091 |
| Glaze | 34 | 46 | 80 | 20 | 5.613 | .091 |
| SANA-Sprint | 78 | 91 | 169 | 64 | 6.482 | .100 |

Extend's gain over Joint was 2.6 percentage points (paired 95% interval −1.6 to +7.3). On just the 22 newly populated images, correct retrieval rose from one to six. Sprint got 18. Glaze improved the aesthetic estimate over Flat by 0.065 (0.040 to 0.092) but lost three caption hits. It also treated some scenery as a separate object. A desert, for instance, can appear as a small landscape icon next to a shark.

![Broad set, first seed of every twelfth prompt](fresh.jpg)

## Do colors follow the right objects?

The T2I-CompBench test uses 48 pairs of color-reversed prompts at two shared seeds. Each row reports retrieval among 96 captions, preference for the correct assignment over its reverse, and how often **both** assignments won for one pair and seed.

| Method | Retrieval / 192 | Correct assignment / 192 | Both / 96 | Identical swaps / 96 |
|---|---:|---:|---:|---:|
| Joint | 65 | 119 | 30 | 8 |
| Extend | 75 | 114 | 26 | 2 |
| Neutral | 58 | 91 | 10 | 40 |
| Flat | 80 | 104 | 19 | 2 |
| Glaze | 78 | 105 | 19 | 2 |
| SANA-Sprint | 115 | 115 | 22 | 0 |

OpenCLIP shows weak assignment discrimination even for Sprint. For a visual check I inspected shuffled columns for the first seed of every third pair. I marked both objects and colors clear in 5/16 Joint, 6/16 Extend, 8/16 Glaze, 9/16 Pigment and 15/16 Sprint images. This is one assistant's subjective check. Styles are recognizable, some examples were seen previously, and the small sample cannot establish a preference ranking. Inspect the [sheets](review.zip?raw=true), [ratings](ratings.json) and [column key](shuffle.json).

### Follow-ups after seeing the images

Pigment recolors the shaded output and keeps strongly contrasting details. It got both assignments right on 19/96 development pairs with seeds, the same as Glaze. On 24 additional prompt pairs with two seeds, Pigment got 5/48 versus Glaze's 4/48. There is no convincing gain. See the [follow-up sheet](binding.jpg) and [results](contrast.json).

The parser could also treat “black cat” as a single name and never send black to the color control. [Bind](bind.py) restores the adjective while retaining that drawing. The median foreground color landed nearest its requested palette entry in 234/246 Glaze layers, 244/246 Pigment layers and 246/246 corrected layers. This post-hoc check covers only eligible isolated materials. It excludes missed nouns, unmatched color requests, legacy objects and occlusion. The red apple's leaf also turns red. Part-level color control is still missing.

## Novelty and cost

A silhouette lookup identified the original drawing in 436 of 500 Glaze material uses across both tests. Only 88 distinct drawings were used. Glaze produced 382 distinct PNGs in 384 cases, with ten near-duplicate pairs. Sprint had 384 distinct PNGs and zero near-duplicate pairs. The source audit shows substantial template dependence. Novelty against Sprint's training data remains unknown.

| Method | Median / p95 ms | Estimated USD / 1,000 |
|---|---:|---:|
| Joint | 449 / 782 | .0310 |
| Extend | 449 / 788 | .0316 |
| Neutral | 439 / 586 | .0296 |
| Flat | 417 / 562 | .0283 |
| Glaze | 445 / 605 | .0298 |
| SANA-Sprint | 976 / 998 | .0666 |

The 24 matched cases ran on one EPYC 7702 host with a 27.2 CPU quota, 31 GB RAM quota and RTX 2000 Ada. Glaze used 361 MiB peak RSS and zero GPU memory. Sprint used 6.10 GiB RSS and 10.17 GiB allocated GPU memory. Costs apply $0.24 per host-hour to mean elapsed time including PNG writes. Startup, storage, idle time and evaluation are excluded. Host load and warmup conditions varied.

[Reproduction instructions](REPRODUCE.md) · [Primary scores](results.json) · [Timing](compare.json) · [Shading](fit.json) · [Coverage and source audit](audit.json) · [Duplicates](repeat.json) · [Primary logs](logs.zip?raw=true) · [Follow-up logs](follow.zip?raw=true)

Retain the [Microsoft MIT notice](FLUENT-LICENSE.txt) and the image credits in the JSON files. COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted photographic artwork retains [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. SANA-Sprint supplies the reference images.
