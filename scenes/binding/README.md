# Binding colors to parts and sitters to seats

**Experiment 30.** Can the same heuristic generator paint the requested part while preserving its surroundings, and can it place a sitter on the visible seat? These are independent switches on [experiment 29](../regions/README.md). The generator, including all selection, uses no neural models. SANA-Sprint and the neural evaluators run in separate processes.

## Try it

Run `python build.py` from `scenes/binding` and open **binding_study.html** in Chromium. The build requires only Python 3.10+ and the repository. Once built, the HTML runs offline. The default runs both changes for inspection. **Color only** performed better overall on caption retrieval. Choose **Comparisons** to see both sides of each color swap with the same seed, then **Open in generator** to edit the scene at 1024 × 1024. There are [CLI, Node and reproduction instructions](reproduce.md).

| Option | What changes |
|---|---|
| Previous renderer | Unmodified region-and-detail method |
| Color only | Resolve part modifiers, select a compatible view and paint within labels. Resolve a limited eyewear ambiguity. |
| Seating only | Select and position a chair or bench, then place the sitter relative to the seat mask. |
| Color and seating | Apply both passes before rasterization. |

![Development examples for a dog, bicycle, bottle and laptop with changed pixels on the right](interventions.jpg)

### What the color operation actually controls

In [binding.js](binding.js), the part vocabulary comes from existing PACO annotations for 23 categories. An “eyed” modifier can refer forwards to an animal. A following “with” clause typically refers back to an object. The parser removes recognized part modifiers from the whole-object color search. It selects among three inherited views using part availability, area-weighted donor registration cost and a small preference for the original seeded view. The chosen mask and texture get the same deformation. The operation adds source shading to the requested RGB color.

The [development probe](interventions.json) holds the seed fixed and changes only blue to red. On “A blue eyed dog panting as he walks by,” 990 output pixels changed, down from 116,953. On the bottle, 4,655 changed, down from 90,961. The right column shows every changed pixel for the combined method. Each row compares red and blue **within** a method. Switching methods can change which view is used. A tight edit can still miss its intended target if the donor texture and label disagree. The dog can be in the wrong pose and the bicycle wheels can look solid.

These are supervised part labels, separate from the unlabeled color regions. There is no new semantic segmentation model or automatic discovery of the concept of an eye. The parser is limited to simple local phrases and cannot reliably handle nested clauses or repeated referents.

### How seating works

For a supported caption mentioning a sitter and a chair or bench, the renderer scores the visible seat, legs and back. It uses a fixed silhouette for the surface, estimates a contact point from the horizontal median and vertical 88th percentile of its seat label, and fits the group inside the camera frame. A person uses an existing learned sitting pose, scaled by seat width. Cats and dogs are anchored at the lower edge of their box. The rule accepts at most three foreground objects. It has no 3D depth or physical contact solver. A third object can lose its original spatial relationship. Couches stay on the old rendering path.

## Evaluation

The [frozen list](prompts.json) includes 96 captions, each with two seeds. There are four heuristic conditions and a one-step bfloat16 SANA-Sprint 1.6B reference. Every condition rendered all 192 images at 1024 × 1024 without rejection, reranking or guidance from the scoring models. The gallery uses 256-pixel previews. The [sampling code](prompts.py) excludes earlier validation images and normalized training caption matches. No sampled COCO validation image is in our source gallery. Reference pretraining overlap is unknown.

- **Color swaps** use 16 authored pairs. Reversing the colors leaves every other word and both seeds fixed. Twelve pairs target parts, four target whole objects.
- **Seating** uses 32 new COCO validation captions with annotated people or pets and furniture. The filter tests co-occurrence plus a posture word. A chair may be incidental, as in the caption about people sitting on elephants.
- **Random** uses 16 other COCO validation captions without a category filter.
- **Open** uses 16 authored challenges covering landscapes, fantasy objects, text, media, lighting and composition.

The development probe is disjoint from this comparison. This is a targeted test suite with limited statistical power. The [blind ballot](blind.py) can collect human judgments. No human scores are included.

![Five first-seed examples in identical column order, including the swapped bottle and an open scene](scenes.jpg)

## Comparing the outputs

Each entry in the first five numeric columns counts images whose original prompt ranked first against the 96 captions under OpenCLIP ViT-B/32. The aesthetic metric is a LAION linear predictor on the same embeddings. Seed distance is the mean cosine distance between the two images for each prompt. Higher distance can also reflect inconsistent content. These proxies do not establish human preference.

| Method | Swaps /64 | Seating /64 | Random /32 | Open /32 | Total /192 | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous | 25 | 24 | 15 | 6 | 70 | 5.987 | 0.092 |
| Color only | 33 | 24 | 15 | 7 | 79 | 6.040 | 0.083 |
| Seating only | 25 | 20 | 15 | 6 | 66 | 6.014 | 0.084 |
| Combined | 33 | 20 | 15 | 7 | 75 | 6.067 | 0.075 |
| SANA-Sprint | 42 | 54 | 30 | 32 | 158 | 6.706 | 0.088 |

**Color only** has the most retrieval hits among the heuristics. All eight additional correct matches on the swap set came from part descriptions. On the 48 natural COCO captions it ties the previous renderer at 39/96. The combined method reaches 35/96, compared with 84/96 for the reference. The effect is concentrated on authored sentences where the part vocabulary applies.

The [offline report](report.json) includes 10,000 paired bootstrap samples, resampling both seeds together and treating a color pair as one cluster. Overall results preserve the original proportions of the four groups. Combined versus previous retrieval differs by +2.6 percentage points (95% interval −2.6 to +8.3). On color swaps the difference is +12.5 points (+1.6 to +25.0). These intervals are exploratory, without multiple-testing correction.

### Can the scorer tell which color goes where?

For each pair and seed we compared the summed image-text similarity of the correct assignments with the crossed assignments. Ties receive half credit. This removes the advantage of a caption that happens to score highly for both images.

| Method | Part pairs /24 | Whole-object pairs /8 | Total /32 |
|---|---:|---:|---:|
| Previous | 16 | 3 | 19 |
| Combined | 20 | 3 | 23 |
| SANA-Sprint | 20 | 6 | 26 |

The change in assignment accuracy is +12.5 percentage points (95% interval −9.4 to +34.4). The apparent tie on part pairs is too narrow and noisy to claim parity. All 16 whole-object images stayed byte-identical across the heuristic variants. A color-blind layout failure can also cause a poor retrieval rank.

### Seating regression

Mask R-CNN ResNet-50 FPN v2 at confidence 0.50 supplies the top box of each requested class. The alignment check also requires horizontal overlap and the subject's center above the furniture's center. It can fail on a real sitting pose. Neither test proves physical contact.

| Both classes detected | Chair /20 | Bench /30 | Couch /14 | Total /64 | Also aligned /64 |
|---|---:|---:|---:|---:|---:|
| Previous | 2 | 17 | 1 | 20 | 19 |
| Combined | 5 | 3 | 1 | 9 | 7 |
| SANA-Sprint | 18 | 29 | 14 | 61 | 47 |

The new placement ran on 44 of 64 seating draws. The drop in joint detection was 17.2 points (95% interval for combined minus previous −31.3 to −4.7). The control that changed only seating gave the same results here. Couch drawings never triggered the operation.

### Why did benches fail?

In an exploratory [isolation test](isolation.json) we removed the other objects, retained the recorded support box, appearance and background, and rendered each surface again. The denominators below include only draws with active seating, unlike the main comparison.

| Surface | Draws | Previous alone | Previous in scene | Combined alone | Combined in scene |
|---|---:|---:|---:|---:|---:|
| chair | 16 | 4 | 4 | 16 | 13 |
| bench | 28 | 21 | 19 | 4 | 2 |

Occlusion alone cannot explain the bench loss. The scoring rule chose view 2 for all 44 placements. It rewards large, well-separated seat, back and leg regions but cannot judge the coherence of the resulting texture. The bench in the example above has conspicuous gaps and patches of color.

We then [forced all three views](views_test.json) on the same 44 draws. The seat location and sitter scale were recomputed from each silhouette. This isolates the effect of selecting a view **including** its downstream effects on placement. All 44 original choices reproduced the recorded PNG hashes.

| Surface | View index | Draws | Surface detected | Subject detected | Both detected |
|---|---:|---:|---:|---:|---:|
| Chair | 0 | 16 | 0 | 3 | 0 |
| Chair | 1 | 16 | 0 | 2 | 0 |
| Chair | 2 | 16 | 13 | 5 | 5 |
| Bench | 0 | 28 | 14 | 4 | 3 |
| Bench | 1 | 28 | 27 | 3 | 3 |
| Bench | 2 | 28 | 2 | 3 | 2 |

The alternative bench view 1 restored recognition of the furniture but barely changed the number of scenes with both classes recognized. Across all 30 bench images, subject detections fell from 24 to 5. The new pose and scale rules need their own test before this approach can replace the previous composition pass. We did not select a winning view from these scores or rerun the benchmark with a tuned rule.

## Diversity, novelty and cost

The combined heuristic and SANA-Sprint each produced 192 distinct PNG hashes. The old renderer produced 190. Mean seed distance fell from 0.092 to 0.075 with both passes enabled. Two seeds per prompt are weak evidence for diversity. A deterministic view choice can remove useful variation even when every file differs.

For each full image we [compared OpenCLIP embeddings](similarity.json) with 1,288 checksum-verified training photographs from the foreground and fabric libraries. Median nearest cosine similarity was 0.719 for the combined renderer and 0.746 for SANA-Sprint. The nearest match was a recorded donor on 2 combined draws. This screen misses localized reuse and can reward stylistic mismatch. The heuristic explicitly retains recognizable training silhouettes and registered textures. We cannot measure novelty against SANA-Sprint's pretraining images here.

| Warm export | Mean | Median | p95 | Host RSS | CUDA allocation | Est. per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Combined | 173 ms | 172 ms | 219 ms | 1.21 GiB | No CUDA | $0.012 |
| SANA-Sprint | 680 ms | 678 ms | 688 ms | 6.30 GiB | 10.17 GiB | $0.047 |

The two timed replays ran sequentially on the same AMD EPYC 7702 host with an RTX A4000. Both verified all 192 PNGs against their original hashes. The unmodified region studio also reproduced the full previous-renderer control. The browser time includes PNG encoding and program transfer. Reference time includes CUDA synchronization and in-memory PNG encoding. Both exclude startup, storage and evaluation. Codecs differ. Browser RSS sums sampled process trees, which can double count shared pages. Reference RSS is a process high-water mark. CUDA is peak allocated tensor memory. Estimates use the $0.25/hour host rate and measured mean time, assuming continuous use. They are not billing records.

## Evidence and attribution

- [Reproduction guide](reproduce.md), [raw score archive](archive/), [previews](previews/) and [prompt manifest](prompts.json).
- [Offline audit](analyze.py), [paired human ballot](blind.py), [baseline replay](baseline.py) and [browser checks](smoke.py).
- [Inherited representation](../regions/README.md), [annotated geometry](../structure/README.md), [pose atlas](../articulation/) and [reference installer](../reference.sh).

The studio includes image IDs, licenses and source links. Keep the JSON record and library credits with adaptations. Original COCO photo assets use CC BY 2.0 or CC BY-SA 2.0. Photo adaptations here are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
