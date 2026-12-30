# Do learned relations survive rendering?

A relation-aware planner can reverse a spatial arrangement while preserving the source fragments. It still struggles to show what the objects are doing. **The combined planner passed 50/64 box tests, versus 45 for rules alone.** This difference is inconclusive. The 64-prompt comparison with one-step SANA-Sprint shows a much larger gap in image quality and open-ended language.

![Same seed, four layouts or methods, five fixed prompts](relation_examples.jpg)

## Try it

Run `python build.py` from this directory with Python 3.10+ and open `relation_studio.html`. Everything is included in the checkout. No network, packages, training photos or GPU are needed to build or use the offline page.

- **Generate** a scene. Change a relationship, swap the roles, show the boxes and inspect the fitted sample counts, unconsumed words, source credits and program. Export a 1024 × 1024 PNG and keep its JSON for attribution.
- **Compare 64 prompts** across six methods and two seeds. The viewer includes the failed requests and every output, downsampled to 256 px. Open a recorded prompt in the generator to edit it. The reference images are only available in the viewer.

[Inputs](prompts.json) · [Held-out box results](geometry.json) · [Image results](report.json) · [Threshold sensitivity](diagnostic.json) · [Caption intervals](extra.json) · [Raw outputs and logs](results.tgz) · [Run instructions](reproduce.md)

## What the model learns

Use annotated [Visual Genome](https://visualgenome.org/api/v0/api_home) relationships. The [training script](learn.py) maps object names to the 80 supported COCO categories and groups predicate phrases into 16 relations. Those mappings are hand-written. Remove duplicate edges, self-links and objects under five pixels on either axis. Split by image ID before fitting. No Visual Genome photographs enter the pipeline.

For each ordered subject and object, measure absolute horizontal center separation divided by mean box width, signed vertical separation divided by mean height and half the log area ratio. Learn medians by predicate, ordered noun pair and full triple. Retain noun and triple statistics with at least four examples. Interpolate size with noun evidence and shrink triple-specific estimates toward the relation prior with 12 pseudo-observations. Left and right signs come from the parser. The statistic for horizontal separation alone cannot predict facing direction.

Fit 69,650 relationships from 31,730 images and evaluate 17,527 relationships from 8,042 held-out images. Mean absolute error averages the three dimensionless coordinates. Intervals bootstrap images, keeping their edges together.

| Geometry prior | All test edges | Unseen ordered noun pairs, 157 edges |
|---|---:|---:|
| Global median | .574 | .667 |
| Ordered nouns | .377 | .667 |
| Nouns and relation | .363 | .587 |

The mean difference against nouns alone was −.0137 (95% interval −.0155 to −.0118). For unseen pairs it was −.0805 (−.106 to −.055), based on 124 images. The latter comparison has a weaker baseline because it falls back to the global median.

## From prompt to image

A longest-match parser recognizes up to four mentions with counts and colors, links consecutive objects and reverses selected passive predicates. Missing relations default to beside. The editor exposes each directed link. A connected chain cannot represent arbitrary nested clauses. An alias can create an unwanted subject. For example, “passenger airplane” introduced a person in addition to the airplane. The parser recovered exactly two entities and the expected explicit directed relation in 37 of the 40 designed prompts.

All four new methods use the same category and seed to select identical fragments from the previous [encoded surface generator](../surface_parts/README.md). The analysis checks the fragment IDs. The model uses coarse color plus source-specific detail codes. It remains highly dependent on labeled source material.

| Method | Geometry |
|---|---|
| Earlier | Existing phrase simplification, grid placement and original index-based sampling |
| Flat | New parser, objects lined up in mention order |
| Learned | Fitted separations and scales, with orientation, depth ordering, containment lip and size bounds |
| Rules | Neutral initial geometry, then hand-written constraints for direction, separation, contact and depth |
| Combined | Fitted geometry followed by those same constraints |

The **rules versus combined** comparison isolates the incremental effect of learned estimates. Flat and earlier also change other assumptions. The compositor scales existing fragments without articulating joints. The front of a container is approximated by redrawing the lower portion over the contained object. The inherited textures can show traces of earlier contents.

## What the images show

The 64 prompts comprise 20 designed pairs, eight other descriptions and 16 randomly selected COCO validation captions. Two seeds per prompt, with identical seeds for each pair, give 128 trials per method. We excluded exact normalized training captions and previous surface and context prompts. Previous experiments used aggregate COCO validation diagnostics. The designed pairs probe supported vocabulary and informed development of the grammar. Treat them as controlled diagnostics. The random captions are a separate check on generalization. Training overlap for the external reference is unknown.

The first 16 pairs have a screen-space test. External Mask2Former detections identify the highest confidence instance of each requested class, with threshold .30. We test directional offsets, containment, separation or overlap as appropriate. These are [custom criteria](measures.py). No intermediate detector result is supplied to the generator. “Both sides” requires both prompts of a contrast to pass at the same seed.

| Method | Both detected / 64 | Box passes / 64 | Both sides / 32 | Relaxed passes / 64 |
|---|---:|---:|---:|---:|
| Earlier | 42 | 25 | 6 | 27 |
| Flat | 50 | 20 | 0 | 22 |
| Learned | 46 | 30 | 10 | 43 |
| Rules | 47 | 45 | 20 | 47 |
| Combined | 51 | 50 | 22 | 50 |
| SANA-Sprint | 62 | 29 | 5 | 45 |

The combined model improved on the earlier system by 39.1 percentage points (95% paired interval +23.4 to +54.7). It gained eight passes and lost three against rules alone (+7.8 points, −3.1 to +20.3). Bootstrap sampling keeps both seeds and both sides of each contrast together.

**This box test favors explicit separation.** On prompt 16, both reference cups appear to rest on books and both failed the original test. Perspective moves the contact point away from the top of the book's bounding box. On prompt 24 the heuristic can pass by pasting a person across a horse. The [post-hoc check](sensitivity.py) permits more overlap and a wider range of positions. The reference goes from 29 to 45 passes, showing how strongly the comparison depends on the criterion. Neither test establishes physically plausible contact, motion or agency.

## Caption matching, diversity and cost

An external OpenCLIP ViT-B/32 QuickGELU scorer ranks the 64 original prompts for each image. Missing images count as misses. The broad subset includes all eight non-paired descriptions and 16 validation captions. The aesthetic estimate uses the LAION linear predictor on the same image features. Seed distance is one minus image cosine similarity. A change of sources or an error can raise this distance. These proxies are correlated and no human preferences were collected.

| Method | Rank 1 / 128 | Broad rank 1 / 48 | Aesthetic | Seed distance | Median / p95 ms |
|---|---:|---:|---:|---:|---:|
| Earlier | 46 | 19 | 4.45 | .161 | 38 / 45 |
| Flat | 45 | 17 | 4.45 | .153 | 71 / 85 |
| Learned | 53 | 19 | 4.60 | .161 | 71 / 82 |
| Rules | 57 | 19 | 4.54 | .162 | 70 / 82 |
| Combined | 56 | 19 | 4.55 | .159 | 71 / 85 |
| SANA-Sprint | 98 | 48 | 6.74 | .070 | 375 / 385 |

Combined trailed the reference by 32.8 points on top-one retrieval (95% paired interval 19.0 to 47.5 points behind). The ten extra correct trials compared with the earlier system all came from the designed subset in aggregate. The combined model rejected five prompts on both seeds. The earlier system rejected one. The reference rendered all 128. For 18 non-paraphrase pairs, comparing the two possible caption assignments by summed similarity gave combined 25 correct out of 36, rules 28 and SANA-Sprint 24. This small two-choice test has weak sensitivity to swapped roles.

The combined renderer selected 180 distinct source fragments. Two of 59 supported prompts repeated the entire source sequence at the second seed. Source counts alone cannot establish visual novelty. See the [aligned texture study](../surface_parts/README.md) for the shared decoder's dependence on source detail.

Aesthetic and distance use the 118 draws supported by every method. Timings use that intersection after excluding the first matched draw, batch size one. They include parsing and rendering or synchronized text conditioning and inference, excluding startup, file transfer and PNG encoding. The CPU renderer used Chromium on a Core i5-13600K. The separate one-step [SANA-Sprint 1.6B](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers) reference used bfloat16 on a 24 GB RTX 3090 on the same RunPod host ($0.22/hour). The combined browser process tree reached a sampled 1.01 GiB RSS. That sum can double-count shared pages and miss transient peaks. The reference reported 5.97 GiB peak process RSS and 10.17 GiB peak PyTorch GPU allocation. Neural models are confined to the external baseline and evaluation.

### Sources

The aggregate geometry statistics were fitted from [Visual Genome relationship annotations](https://huggingface.co/datasets/jn12/VisualGenome). No Visual Genome images are bundled. The inherited COCO fragments use source photographs marked [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Source records in the viewer and exports include Flickr links and original IDs where the author lookup was unavailable. Adapted illustrations and the comparison sheet are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
