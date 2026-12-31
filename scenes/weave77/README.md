# Weave · learning shapes and combining photographic detail

**The new shape model generalizes better than a single example. The texture combinations still look like collages.** Weave made it harder to identify an entire source photograph, yet 74% of its high-detail patches closely matched a contributing image. On 192 broad requests, Weave retrieved the right caption 79 times, the strongest heuristic variant 88 and SANA-Sprint 170.

[Offline texture inspector](studio.html?raw=true) · [Portable Python kit](kit.zip?raw=true) · [Broad gallery](fresh.zip?raw=true) · [Two-object gallery](natural.zip?raw=true) · [Reproduction](REPRODUCE.md)

![A failed cat rendered from three registered images. Color coding shows how the cuts miss the face.](studio.jpg)

The cat illustrates a structural problem. Each photograph has recognizable eyes, ears and fur. The chosen regions keep pieces of the ears and fur while dropping most of the face. Agreement on the outline does not imply agreement about where the eyes belong.

## Try it

Save the HTML inspector and open it offline. Select one of 13 objects from six replayable scenes. Switch texture rules, display the estimated support for each source, and preview changes to the first shape axis. The inspector shows the 192 × 192 working grid before scene effects. It also writes the corresponding replay command.

Extract the Python kit, then run these commands inside the extracted folder. The kit contains the six programs, relevant model records, source crops and credits. Rendering uses CPU only.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-02.json --out original.png
python draw.py --replay natural-02.json --layer 0 --axis 0 1.5 --mode pool --out smooth.png
python draw.py --replay natural-02.json --layer 0 --order 2 0 1 --out rearranged.png
```

For new prompts, work inside `scenes/weave77` in a checkout of this branch on Linux with Python 3.10. The scripts use the existing banks elsewhere in the repository. Each scene has a full-resolution PNG and a JSON program.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
bash archives.sh
python draw.py "A red car parked next to a bus" --seed 71 --out street.png
python draw.py --case 11 --method anchor --out dog.png
python draw.py --case 11 --method weave --out mixed.png
python phase.py "A red car parked next to a bus" 71
```

The final command writes `phase.png` and a scene record that depends on the full repository. It runs the separate follow-up. The portable kit supports the original experiment.

## What the generator learns

The [view compiler](fit.py) fits 974 groups across 820 categories. Each group has two, three or seven photographic examples. The complete [model archive](models.zip?raw=true) occupies 3.9 MB in addition to the existing imagery. It stores a mean signed-distance field, up to two shape variations and local estimates of how closely each photograph agrees with other members of the group. Subject labels and viewpoint groups come from existing data. No neural model scores or chooses a source for the generator.

[Weave](weave.py) samples a shape, warps up to three distinct photos into that frame and looks for boundaries where the sources agree. It spreads changes in color and illumination across a wider region than changes in texture. The placement, pose and background logic remains the earlier [Joint](../alloy71/README.md) system.

| Variant | Texture rule |
|---|---|
| Joint | Previous two-source gradient fusion with its own shape |
| Anchor | Transfer the first ranked texture onto the learned shape |
| Pool | Average the registered images |
| Bands | Assign roughly equal-area strips by learned support |
| Seam | Move the boundaries to avoid strong edges and disagreements |
| Weave | Blend the seam result at several spatial scales |
| Phase* | Preserve one source's large edges and borrow color, contrast and fine texture |

Phase was designed after inspecting the first renders. Its results are exploratory. Anchor through Phase use identical object outlines, positions and candidate sources. Each of the 546 ordinary object occurrences in Weave draws at least 10% of its fine detail weight from two or more photos. The median largest share is 36.4%.

### Predicting an unseen example

For each of the 234 seven-member groups, refit on six photographs and exclude the seventh. The mean silhouette achieved **76.9% intersection over union**, compared with 72.1% for a uniformly chosen example and 75.0% for the central training example. The mean's gain over the central example was 1.9 percentage points, with a 95% category-bootstrap interval of 1.2 to 2.5. This tests an unseen example of a known view.

The local texture estimate reduced mean absolute error on a coarse grid from 30.61 for random selection to 27.86. One globally representative image achieved 27.59. Averaging all six reached 23.49 but blurred detail, which hurt recognition. [Held-out results](held.json) · [Per-view evidence](held_rows.json)

## Matched 1024 × 1024 comparison

The primary test used 96 broad prompts, 48 two-object prompts and two seeds for every method. It produced 2,016 primary images. Phase reused the same prompts for 288 additional images. Both galleries above include every request. Extract each ZIP separately and open `viewer.html`. The galleries use thumbnails. Hashes and metric inputs refer to 1024-pixel originals.

| Method | Caption first / 192 | All targets / 82 | Aesthetic proxy | Seed distance | Both objects / 96 | Both and close layout / 96 |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 80 | 51 | 5.471 | .130 | 53 | 11 |
| Anchor | 88 | 55 | 5.523 | .135 | 48 | 7 |
| Pool | 73 | 40 | 5.417 | .111 | 26 | 4 |
| Bands | 81 | 51 | 5.378 | .125 | 41 | 8 |
| Seam | 80 | 52 | 5.370 | .126 | 44 | 7 |
| Weave | 79 | 51 | 5.333 | .121 | 46 | 8 |
| Phase* | 87 | 54 | 5.592 | .128 | 41 | 7 |
| SANA-Sprint | 170 | 82 | 6.506 | .099 | 84 | 36 |

The first four columns use the broad set, split evenly between DrawBench and COCO validation. OpenCLIP ranks the correct text against all 96 captions. A separate detector checks every named target on 41 eligible prompts. Quality uses a LAION aesthetic proxy. Seed distance measures embedding change and can increase with artifacts. Weave's broad retrieval difference from Joint was −0.5 percentage points (95% interval −6.8 to +5.7). Phase's apparent 4.2-point gain over Weave was also inconclusive (−0.5 to +8.9).

The two rightmost columns use 48 additional COCO validation captions. Layout compares the relative size and locations of two detected boxes with the annotated example. Where a class repeats, the largest annotation supplies its target. Among the ten images with only one annotated instance of each class, Weave detected both in four and matched layout in zero. Sprint detected both in ten and matched layout in six. That subset is too small to generalize.

In a [label-hidden review](review.zip?raw=true) of 24 second-seed examples, I rated 21 Sprint images visually coherent, one each for Anchor and Phase, and zero for Joint and Weave. This was one assistant's thumbnail assessment. Style often revealed the reference. The test did not ask whether every prompt detail was correct. [Individual judgments](review.json)

![Every twelfth broad prompt, first seed, including failures](fresh.jpg)

## Does it still copy photographs?

| Method | Isolated class correct / 408 | Nearest source contributed / 546 | Median nearest correlation | Local patches ≥ .95 | Local patches ≥ .995 |
|---|---:|---:|---:|---:|---:|
| Joint | 290 | 469 | .724 | 63.4% | 20.1% |
| Anchor | 325 | 526 | .904 | 100% | 100% |
| Pool | 245 | 386 | .721 | 24.4% | 4.0% |
| Bands | 289 | 105 | .626 | 81.7% | 77.7% |
| Seam | 286 | 106 | .629 | 81.7% | 76.6% |
| Weave | 294 | 124 | .649 | 73.9% | 48.2% |
| Phase* | — | 504 | .838 | 58.1% | 22.0% |

The isolated test ranks 80 category names for eligible objects. An outline alone reached 59 of 408. Phase was added after this classifier run. Source recovery searches 3,585 crops and their reflections using normalized low-resolution luminance. Local recovery compares 12 × 12 high-detail regions directly to the registered input photos. The number of available contributors varies by method. Near-identical local structure can survive a large change in whole-image similarity. These diagnostics measure reuse and cannot certify originality.

All primary methods produced 288 unique files apiece. Each CPU method had 19 near-duplicate pairs across those files. Sprint had zero. The nearest CPU pair came from “Rbefraigerator.” and “Matutinal.” The [failure inventory](difficulty.json) found that 22 broad images had no foreground and **82 missed the right caption across all seven heuristic methods**. Sprint got 67 of those 82 right. Even a hindsight selector among these renderings could reach only 110 of 192. The next useful test is whether better text interpretation and object relationships change that ceiling.

## Time and cost

All runs used the same Xeon Gold 6133 host with a 6.8 CPU quota, 31 GB RAM quota and one RTX A4000 16 GiB. Single-worker timings use 24 matching broad cases, include PNG writes and exclude model loading. Host load and warmup differed. Estimated costs apply $0.25 per host-hour to mean elapsed time. They exclude setup, evaluation, storage and idle time.

| Method | Median / p95 ms | Peak process RSS | GPU allocated | USD per 1,000 |
|---|---:|---:|---:|---:|
| Joint | 656 / 898 | 375 MiB | 0 | .0465 |
| Anchor | 661 / 872 | 382 MiB | 0 | .0458 |
| Weave | 746 / 1,019 | 379 MiB | 0 | .0519 |
| Phase* | 756 / 1,027 | 378 MiB | 0 | .0525 |
| SANA-Sprint | 822 / 860 | 6.20 GiB | 10.17 GiB | .0588 |

[Full reproduction](REPRODUCE.md) · [Primary scores](results.json) · [Primary logs](logs.zip?raw=true) · [Timing](compare.json) · [Follow-up](follow.json) · [Isolated objects](isolation.json) · [Source patches](local.json) · [Repetition](repeat.json)

Retain the source-photo credits in the portable JSON and galleries. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations of the photographs retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The separate comparison images come from SANA-Sprint.
