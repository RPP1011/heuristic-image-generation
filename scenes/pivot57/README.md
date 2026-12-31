# 57 · Pivot

**More precise contact did not reliably improve action recognition.** A rigid object placed at the center of its original bounding box scored 74/96 on paired actions. Translating it toward a joint scored 70/96. SANA-Sprint scored 93/96. The larger issue is that just **3 of 96** broad prompts use the interaction solver. The rest use the older object planner.

[Compare the broad results](gallery.zip) · [Edit a pose](studio.zip) · [Inspect word effects](words.zip) · [Six 1024 px examples with programs](examples.zip) · [Reproduction guide](reproduce.md)

## What did the generator understand?

![One token masked per panel on a held-out prompt about an animal holding an apple](words.jpg)

The first prompt in [the broad test](holdout.json) asks for “a racoon holding a shiny red apple over its head”. For both seeds, masking either “racoon” or “holding” in Wash leaves every pixel unchanged. The generator has a surface for an apple. It never builds an animal or a grip. “Shiny” changes the selected background. A change in pixels can therefore look like sensitivity to the prompt without satisfying it.

[Run the word inspector](omit.py) · [All replacements and measured effects](effects.json)

| Corpus | Word replacements | Pixel-identical | Only background photos or reflection changed | Foreground program changed |
|---|---:|---:|---:|---:|
| PartiPrompts | 498 | 208 | 165 | 105 |
| COCO validation | 562 | 154 | 198 | 184 |
| Total | 1,060 | 362 | 363 | 289 |

Each test replaces one occurrence of a non-stopword in the prompt and rerenders at the same seed. The columns omit some combinations of changes. For 725/1,060 tests, the result was unchanged or only the photo selection or reflection changed. This test measures sensitivity to a specific intervention. It cannot establish a word's meaning across contexts.

Other examples expose problems before any rendering takes place. The request for two colored boxes produces a person. A hot air balloon is interpreted as a hot dog. The planner backs off to one of 80 object categories if its caption associations are strong enough. That fallback can be confidently wrong. In 7/48 PartiPrompts it drew no foreground at all. A useful next experiment would test whether the planner can represent a previously unseen noun phrase by composing familiar parts. Measure whether the described subject appears and whether editing one attribute leaves unrelated objects alone.

## Try it offline

Use Bash and Python 3.10 in `scenes/pivot57` on [experiment/pivot57](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/pivot57). Keep the sibling directories.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
python draw.py 'A woman is riding a horse near a field.' --seed 994863036 --out rider.png
python draw.py --replay rider.json --contact 0 --out apart.png
python draw.py --case 12 --engine center --out center.png
python draw.py --case 12 --engine free --out free.png
python draw.py --set fresh --case 0 --engine wash --out apple.png
python omit.py 'a racoon holding a shiny red apple over its head' --seed 803785617
bash checks.sh
```

Open `words.html` after the word test. Unzip the [pose editor](studio.zip) and open `studio.html` to change the seed, switch between joint alignment and original center, adjust placement, mirror the scene and inspect the joints and silhouettes. The selected joint is circled in red. The editor uses compressed layers and simplified lighting. Its Python command reproduces the measured version. The command-line renderer writes a JSON program beside the PNG. Keep the credits with exported art.

![The joint editor on the first horse case. The horse head fragment shows why template choice matters.](studio.jpg)

## What changed

The generation path is non-neural. The renderer composes photo fragments and annotated shapes. It uses no neural embeddings, generated reference images, detector outputs or candidate ranking by evaluation scores. Neural models are isolated to the reference run and evaluation.

| Method | Operation |
|---|---|
| Straight | Independently place subjects from the [two-source renderer](../splice55/README.md). |
| Stencil | Use a [paired training pose](../stencil/README.md) and warp an object surface to its visible outline. |
| Center | Preserve the synthesized surface's silhouette and aspect ratio at the old object center. Clamp its longer side to 42–155% of the figure span. |
| Pivot | Translate that surface toward a wrist, hip or ankle. The person remains in front. |
| Apart | Keep Pivot's pose and both surfaces, move the object beside the figure and align their bases. |
| Context | Add two caption-selected, masked and inpainted background images to Pivot. |
| Wash | Mix those same backgrounds with the procedural scene, attenuating detail behind the figure. |
| Free | In a follow-up, choose prop sources independently of the pose template, then apply Pivot. |

[The solver](pivot.py) picks the joint of the requested type nearest the original prop mask. It searches two 29 × 29 translation grids around the initial center and the closest point on the new mask aligned to the joint. The cost adds 4.5 times the joint gap, displacement from the original center and 2.7 times excess occlusion. Distances use the longer figure dimension. Occlusion allowances are 5.5% for sitting and riding and 1.6% for other actions. There is no 3D reconstruction. Center, Pivot and Apart share scale, pose, sources, appearance and orientation. Center versus Stencil changes both silhouette and size.

[Mask measurements](contact.json) on 96 action images give a median anchor-to-visible-object gap of **4.42% → 2.70%** of figure span from Center to Pivot. The median hidden fraction of the object falls from **17.31% to 5.46%**. The two masks are within 3% of each other on all 96 action images for both methods. Only 42 Center and 51 Pivot images meet that threshold at the selected joint, measured against the visible portion of the object.

## Interactions at 1024 × 1024

[Action gallery](focus.zip) · [New caption gallery](natural.zip) · [Primary measurements](results.json) · [Free follow-up](follow.json)

The paired test uses 48 previously studied pairs across eight categories. The two captions differ in the action versus standing beside the object. For each seed, assign the two images to the two captions by maximum summed cosine, splitting ties. Straight has 70 ties. The other test uses 48 new COCO validation captions, with 43 activating the interaction branch. Each has two seeds. Detection requires every requested class, including multiple named objects when present.

| Method | Action assignment /96 | Both classes /192 | Prop present /192 | Natural caption first /96 | Natural all classes /96 |
|---|---:|---:|---:|---:|---:|
| Straight | 48 | 159 | 159 | 36 | 87 |
| Stencil | 69 | 81 | 81 | 17 | 46 |
| Center | 74 | 171 | 171 | 26 | 69 |
| Pivot | 70 | 176 | 176 | 26 | 78 |
| Apart | 61 | 173 | 174 | 25 | 79 |
| Free¹ | 65 | 162 | 163 | 29 | 80 |
| Context | — | — | — | 21 | 81 |
| Wash | — | — | — | 24 | 77 |
| SANA-Sprint | 93 | 182 | 186 | 88 | 92 |

Pivot improved detection of both classes over Stencil by 49.5 percentage points (95% interval +40.1 to +58.3). For action assignment, Pivot versus Center gives -4.2 points (95% interval -12.5 to +4.2). Pivot scored 12/12 for horses and just 3/12 for umbrellas. A short distance to one joint can still leave a prop floating or misoriented. On new natural captions, Pivot's retrieval difference from Straight is -10.4 points (95% interval -21.9 to +1.0).

¹ **Free was added after inspecting the first riding example.** The first horse is mostly a head. Two selected crops can omit most of an object even when the renderer preserves their shape. Free used independent donors on 192/192 controlled images and 86/96 natural images. The change did not improve controlled recognition over Pivot. The eight rows below show the first context and first seed for every object. Free is separate from the primary galleries.

![First example of each action, including the independent appearance follow-up](compare.jpg)

## Broad held-out prompts

[Both seeds and all methods](gallery.zip) · [96 prompts](holdout.json) · [Per-image scores](fresh_scores.json) · [Detector outputs](fresh_boxes.json)

Only six of 192 Pivot outputs differ from Straight. The two background variants use the same foreground and the same background sources. The improvement from photographic context in the previous experiment did not repeat here. Broad caption retrieval for Wash versus Pivot changed by -1.6 points (95% interval -6.8 to +4.2). Pivot versus SANA-Sprint was -66.7 points (95% interval -75.0 to -57.8).

| Method | Caption first /192 | Parti /96 | COCO /96 | Alignment | Aesthetic | All classes /84 | Multi /30 | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Straight | 60 | 23 | 37 | 0.233 | 5.269 | 70 | 21 | 0.167 |
| Stencil | 59 | 23 | 36 | 0.233 | 5.258 | 68 | 19 | 0.167 |
| Pivot | 60 | 23 | 37 | 0.233 | 5.270 | 68 | 19 | 0.167 |
| Context | 59 | 23 | 36 | 0.239 | 4.591 | 73 | 22 | 0.215 |
| Wash | 57 | 23 | 34 | 0.237 | 4.646 | 71 | 20 | 0.196 |
| SANA-Sprint | 188 | 94 | 94 | 0.317 | 6.511 | 79 | 27 | 0.081 |

![Every twelfth prompt in the broad comparison, first seed](gallery.jpg)

## Runtime and reuse on the broad test

| Method | Median / p95 ms | Host GB | GPU GB | Per 1,000 | Distinct PNGs | Nearest source cosine, median / p95 |
|---|---:|---:|---:|---:|---:|---:|
| Straight | 245 / 334 | 0.195 | 0.000 | $0.019 | 192 | 0.717 / 0.795 |
| Stencil | 239 / 332 | 0.204 | 0.000 | $0.019 | 192 | 0.718 / 0.795 |
| Pivot | 240 / 333 | 0.208 | 0.000 | $0.019 | 192 | 0.718 / 0.795 |
| Context | 266 / 354 | 0.233 | 0.000 | $0.021 | 192 | 0.718 / 0.823 |
| Wash | 314 / 407 | 0.239 | 0.000 | $0.024 | 192 | 0.732 / 0.823 |
| SANA-Sprint | 601 / 619 | 6.713 | 10.920 | $0.047 | 192 | 0.747 / 0.874 |

[Nearest photos](neighbors.json) · [Source overlap](audit.json) · [Timing log for the reference](reference.jsonl)

The [tile check](audit.py) found matches to one of the two chosen background donors in 18.0% of Context tiles and 2.1% of Wash tiles. It uses 8 × 8 neighborhoods at 160 px, matching at the same location after reflection with per-channel means removed, contrast of at least 10 and RMS error under 7. It excludes filled areas. Attenuating contrast can lower this score without adding novel content. The controlled Pivot images use 156 distinct template pairs and 101 distinct texture triples. All action templates use actor and object geometry from the same original photograph.

## How to read the numbers

Every arm uses the same texts and seeds within each group. There are 3,072 primary PNGs across the three tests and 288 additional Free PNGs. No outputs were rerolled or selected by model scores. [Join checks](join.py) validate the primary files, seed alignment, dimensions, source separation and controlled changes. [Reproduction details](reproduce.md) include weights, the training cache, prompts, fixed digests and offline checks.

- Caption retrieval is OpenCLIP ViT-B/32 ranking the correct caption first among all captions in that set. The aesthetic proxy is a LAION linear head on the same features. These measurements are correlated. They cannot substitute for human ratings. [The review page generator](review.py) offers a label-hidden Wash versus SANA-Sprint comparison on the broad set. No human votes were collected.
- Category presence uses Faster R-CNN with a 0.5 threshold. It checks all requested categories, ignoring number and spatial relationships. Broad detection covers the 42 COCO prompts with [verifiable targets](fresh_targets.json). The 15 with multiple target categories are a subset. The detector can recognize a fragment or an accidental shape.
- Seed distance is one minus the cosine between embeddings of two samples per prompt. Higher values may reflect unrelated changes. The nearest-photo check uses 1,535 attributed training photographs. It cannot rule out reuse of parts or compare against SANA-Sprint's own full training set. Our pipeline explicitly reuses parts.
- Point differences and 95% intervals use 10,000 paired bootstrap samples. The action statistic clusters by the eight object categories. Other controlled metrics cluster by prompt pair. Broad retrieval clusters by prompt within each corpus. Intervals omit model, dataset and evaluator uncertainty. The tests are exploratory. The [cross-host check](reproduce.md) found identical recorded controls but different PNG digests for many of the previous run's images. All comparisons in the tables use new renders on the same machine.
- One AMD EPYC 7702 host with an RTX 4000 Ada Generation (20 GB) rented at $0.28/hour ran every arm. Heuristics use single-threaded CPU operations. The [reference](../motif/reference.py) uses one BF16 step at batch size one. Wall times cover planning or inference through PNG export. Some jobs overlapped. Process RSS is a high-water mark and CUDA numbers are peak PyTorch allocations. Estimated rates per thousand use median times on this rental, excluding initialization, training, evaluation and idle time. CPU inference needs no GPU rental.

## Credits

[COCO annotations](https://cocodataset.org/) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Wardrobe](../stencil/wardrobe.json) and [foreground and background credits](../motif/sources.json) record photographers, URLs and source terms. The adaptations use [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Changes include cropping, masking, resizing, inpainting, warping, recombination and color adjustment. Keep the source credits with exports. [PartiPrompts](https://github.com/google-research/parti) · [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers).
