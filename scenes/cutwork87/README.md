# Cutwork · What happens if the rider and horse move together?

[Relay](../relay86/README.md) assembled the person and horse separately. That made it possible to move each one, but often left the rider floating. Cutwork can keep their source geometry and still expose each mask as an editable layer. It builds a new scene from those foreground pieces, a different training layout and two independently selected scenery sources.

**The speed improved. The quality gap remains large.** On a new confirmation panel Cutwork matched 48 of 96 images to the right caption. One-step SANA-Sprint matched 94. Cutwork still depends heavily on photographed subjects and has a limited vocabulary.

## Try an edit

1. Download [studio.zip](studio.zip?raw=true), extract it and open `studio.html` offline. There are twelve examples. The first starts with “A woman riding a horse on a country path.”
2. Select the horse, resize it or bring it forward. Save the edit. The browser uses a preview with simplified lighting.
3. Extract [kit.zip](kit.zip?raw=true) and place `rider-edit.json` in that folder. From the kit directory, use Python 3.10 to render the original, a version with independently placed subjects and your edit.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay rider.json --out original.png
python draw.py --replay rider.json --method separate --out separate.png
python draw.py --replay rider.json --edit rider-edit.json --out edited.png
```

To generate from **new text**, use the same packages with a full checkout of the branch. The renderer runs offline on CPU.

```bash
cd scenes/cutwork87
source env.sh
bash assets.sh
python draw.py "A woman riding a horse on a country path." --seed 2313 --out horse.png
```

Each command writes a 1024 × 1024 PNG and a self-contained JSON program. In this example, the rider and horse come from separate masks in photo 147788. The background uses masked photos 553232 and 243845. The program records matched words, segmentation IDs, source rectangles, group, position, size, depth and visible pixel counts. The renderer supports `--layer`, `--place`, `--tone`, `--front` and `--toggle`.

## What was learned?

The [caption index](fit.py) estimates which categories co-occur with words in COCO training captions. The [layout bank](space.py) holds 485,015 measured boxes from 115,763 training images. [Extraction](extract.py) gives the renderer 13,858 reusable instance masks in 80 categories from 2,915 photos. [Search](choose.py) retrieves matching instances, a layout, and two masked scenery sources. The search keeps layout, scenery and foreground donors disjoint. When several requested subjects occur in one foreground example, their relative geometry can be preserved.

We wrote the [noun grammar](parse.py), search weights, [placement rules](arrange.py) and [printing operations](paint.py) by hand. No neural network chooses, scores or paints candidates during generation. The trained components are empirical tables. This is a form of compositing, with recognizable photographic fragments. The reference model and external neural evaluators run in separate processes.

| Method | Configuration |
|---|---|
| Unfiltered | Place groups with a simpler search that lacks the extra overlap, cropping and verb checks |
| Separate | Use the revised selection and arrange each mask independently in a grid |
| Linked | Keep masks from one source together in that grid |
| Placed | Fit the groups to a retrieved layout or an explicit spatial rule |
| Lit | Add shared lighting, edge smoothing and shadows |
| Cutwork | Apply the same color, contour and print treatment across the finished scene |

Compare Unfiltered with Placed to assess the selection changes. The other five versions share the exact foreground donors and scenery. The program can therefore show how much a later operation changes the same image content.

## General generation

[Explore all 96 broad prompts](fresh.zip?raw=true) or [open the 48-prompt confirmation set](confirm.zip?raw=true). Extract either archive and open `viewer.html`. Switch seeds, inspect the program and compare the matched reference. The main sheet uses every twelfth prompt, seed A.

![Eight systematic examples across all methods](fresh.jpg)

We used the same prompt and two seed integers for every method, no reranking, and 1024 × 1024 PNGs. The reference is SANA-Sprint 1.6B in BF16 with one step. Top 1 means OpenCLIP ranked the requested caption first across all prompts in that set. Cosine is the image–caption similarity. Aesthetic is a learned proxy. Seed distance is the cosine distance between a prompt's two output embeddings. Differences can reflect failures as well as legitimate variety.

| Broad test | Top 1 / 192 | Cosine | Aesthetic | Seed distance | Detected / 76 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unfiltered | 83 | 0.2546 | 4.4281 | 0.1679 | 66 |
| Separate | 87 | 0.2528 | 4.4237 | 0.1666 | 62 |
| Linked | 82 | 0.2520 | 4.5049 | 0.1697 | 65 |
| Placed | 81 | 0.2527 | 4.4778 | 0.1772 | 65 |
| Lit | 80 | 0.2521 | 4.5282 | 0.1765 | 64 |
| Cutwork | 78 | 0.2548 | 4.7031 | 0.1647 | 60 |
| SANA-Sprint | 185 | 0.3179 | 6.5176 | 0.0838 | 72 |

[Results and intervals](results.json) show a −55.7 percentage point top-1 gap between Cutwork and SANA-Sprint (paired 95% bootstrap interval −64.6 to −46.9). Cutwork scored 16/48 on Flickr8k, 14/48 on complex T2I-CompBench prompts and 48/96 on COCO. The reference scored 47, 45 and 93. Even the strongest heuristic by this measure, Separate, reached only 87/192.

The broad prompts were sampled before the renderer was frozen and a preliminary prompt list was visible during development. We therefore sampled a [separate confirmation set](confirm.json) after freezing. Its ranking pool is smaller, so compare methods within each panel.

| Confirmation | Top 1 / 96 | Cosine | Aesthetic | Seed distance |
| --- | ---: | ---: | ---: | ---: |
| Placed | 53 | 0.2465 | 4.7466 | 0.1447 |
| Cutwork | 48 | 0.2491 | 4.8720 | 0.1454 |
| SANA-Sprint | 94 | 0.3225 | 6.4426 | 0.0809 |

[The supplementary run](supplement.json) also reused Relay's original 96 prompts and seeds. Both systems reached 74/192. The aesthetic proxy fell from 5.104 to 4.742. In a [shuffled thumbnail review](quality.zip?raw=true), I judged the main subjects coherent in 2/24 Separate, 6/24 Cutwork and 24/24 reference images. [Individual grades](quality.json) are assistant judgments. The styles are recognizable and no independent human panel participated.

## Where did the information go?

- **Parsing.** In the second row of the sheet, “jet boarding” became an airplane. An explicit noun matched in only 158/192 broad renders. The other 34 used caption neighbors. The 80-class inventory leaves many concepts unresolved.
- **Selection.** [An exploratory audit](diagnosis.json) found that the revised search reduced foreground masks touching the source boundary from 30 to 18 out of 300. It still selected partial objects when there were no good alternatives. Placed retrieved two fewer captions correctly than Unfiltered.
- **Rendering.** Faster R-CNN tested 82 named class targets across 76 eligible COCO images. All 82 targets had a corresponding layer in the scene plan. It missed 11 after placement and 16 after the final effects. Those effects raised the mean aesthetic proxy by .225 (95% interval .176 to .273), while five fewer images retained every target. The audit does not establish whether the detector or the image was at fault.

## Composition

[Two-category gallery](natural.zip?raw=true) · [Per-image geometry](pairs.json) · [Absolute box overlap](position.json)

The first 16 captions repeat development cases from Relay. Another 16 come from new validation image IDs. Each count below is out of 32 images. Detection requires both named categories. Relative geometry also checks normalized center displacement and size ratio against the annotated example. Mean IoU scores missing detections as zero.

| Method | Previous geometry | New detection | New geometry | New mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Unfiltered | 4 | 20 | 4 | 0.073 |
| Separate | 0 | 22 | 1 | 0.047 |
| Linked | 3 | 22 | 4 | 0.091 |
| Placed | 4 | 21 | 5 | 0.090 |
| Lit | 4 | 24 | 5 | 0.099 |
| Cutwork | 3 | 19 | 5 | 0.090 |
| SANA-Sprint | 5 | 26 | 13 | 0.168 |

Linking subjects improved mean box overlap on new cases by .044 versus Separate, with a wide interval of −.016 to +.103. Cutwork still trails the reference. These tests use one possible framing per caption. A valid alternative layout can have poor overlap.

### Can one phrase reverse the depth order?

[Depth gallery](focus.zip?raw=true) · [All scores](depth.json) · [Trial records](depth_rows.json)

The 16 authored situations use two seeds each. The nouns stay in order while the phrase changes between “in front of” and “behind”. The [manifest](manifest.py) verifies identical appearance sources, layout template and scenery within each pair. A hand-coded rule changes size, height and drawing order when there are exactly two groups. The apple and orange prompt also produced a table. Its two seed pairs stayed unchanged and remain in the denominator.

| Method | Assignment / 32 | Both visible / 32 | Size and height reversed / 32 | Both prefer own caption / 32 |
| --- | ---: | ---: | ---: | ---: |
| Unfiltered | 20 | 16 | 13 | 4 |
| Separate | 16 | 22 | 0 | 0 |
| Linked | 16 | 22 | 0 | 0 |
| Placed | 22 | 19 | 16 | 7 |
| Lit | 25 | 19 | 17 | 6 |
| Cutwork | 23 | 11 | 9 | 5 |
| SANA-Sprint | 21 | 22 | 3 | 0 |

Assignment maximizes total cosine over the two possible matches and gives ties half credit. Reversal requires both objects in both images, with the requested foreground object larger and lower in each. This cue favors our rule and is an imperfect test of depth. Cutwork achieved 23/32 assignment points versus 21 for the reference, yet retained both detections in just 11 pairs. These results provide no evidence of general superiority.

## Originality and resource use

All 256 Cutwork images on the broad and two-category sets have [different hashes](repeat.json). One seed pair fell below .05 RMSE after resizing to 32 × 32. None was that close to a [registered photo](novelty.json) or its horizontal reflection. This whole-image comparison cannot rule out copied parts.

The dependence on source content is explicit. Of 128 multi-object Cutwork images, 106 reused a group of two or more masks and 82 got every subject from one foreground photograph. Across all 256 images the renderer used 212 distinct foreground donors. Of 131,299 textured 16 × 16 foreground patches inside a single visible layer, 7.6% correlated at least .95 with the registered source. Resampling and the print treatment suppress correlation even when a subject remains recognizable. No equivalent source-bank test was possible for SANA-Sprint.

[Warm timing](compare.json) uses 24 paired requests on the same AMD EPYC 9254 host with 5.1 CPU cores of quota and one NVIDIA L4. Only the reference used the GPU for generation. The estimate prices mean request time including PNG writes at $0.69/hour for the whole machine. Setup, loading, training, judging, storage and idle time are excluded.

| Method | Median / p95 ms | Peak RSS MiB | GPU allocated GiB | USD per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Unfiltered | 104 / 121 | 189 | 0.00 | 0.0199 |
| Separate | 108 / 139 | 192 | 0.00 | 0.0209 |
| Linked | 109 / 141 | 192 | 0.00 | 0.0212 |
| Placed | 113 / 143 | 191 | 0.00 | 0.0216 |
| Lit | 121 / 147 | 190 | 0.00 | 0.0229 |
| Cutwork | 201 / 231 | 252 | 0.00 | 0.0388 |
| SANA-Sprint | 690 / 702 | 6387 | 10.17 | 0.1348 |

A fresh build from verified photos and annotations reproduced all 1,920 main CPU images byte for byte. All four galleries and the layer studio passed offline browser checks. The [release checks](checks.sh) also regenerated tables, tested 144 text-to-image samples, and replayed all twelve programs.

[Reproduction guide](REPRODUCE.md) · [Plans, hashes and measurements](logs.zip?raw=true)

Keep the credits in the galleries and programs with adaptations. COCO annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source photos are credited individually under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Photographic adaptations retain CC BY-SA 2.0. Reference images come from SANA-Sprint.
