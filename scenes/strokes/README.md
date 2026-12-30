# Can a shared drawing vocabulary describe a new object?

**Shared curves helped once the model knew where to put them.** Withholding 24 entire categories left the renderer able to substitute related nouns, but it usually missed the requested subject. On the separate set of 24 categories with their own layout examples, using learned curves in place of straight segments raised noun identification from 12 to 21 of 48 images. The generator still trails SANA-Sprint by a wide margin.

```sh
cd scenes/strokes
python build.py
```

Open **stroke_study.html** in a browser. Enter “A blue butterfly above a pink flower”, select a stroke and change its curve. The editor displays the normalized pen movement and how many drawings contributed. Compare the vocabulary settings for “A gray owl” using the same seed. The restricted generator in **stroke_studio.html** omits the 24 held-out layout programs entirely. See [reproduction instructions](reproduce.md) for the CLI, Node API, fitting, replay and human comparison tool.

![First seed for all 24 withheld nouns, comparing a semantic substitute, a layout fitted from drawings, and SANA-Sprint](held.jpg)

The contact sheet uses every withheld noun in manifest order. In each triplet, the left image uses a lexical neighbor, the center uses a layout fitted from that noun's own examples, and the right is SANA-Sprint. The substitution is explicit. A bird stands in for an owl. A wrong word sense produces a sandwich for a submarine. No suitable match for mug left an empty canvas. Even the model with examples can choose a poor drawing.

## What was learned

The generator runs offline on CPU. Only the independent reference and evaluation use neural models. Training consumes human pen coordinates from the first 192 records per category in Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset). The game’s recognition flags are ignored.

1. **Pen movements.** Sample strokes at equal path lengths, subdivide at tight turns and express each small curve in coordinates relative to the segment joining its endpoints. Cluster the three intermediate points into 96 commands using mini-batch k-means. Only 297 categories participate.
2. **Layouts.** For each supported noun, cluster smoothed ink maps, choose three central examples from different clusters and align strokes to ten neighbors by minimum-cost matching, allowing pen reversal. Blend the anchor with the coordinate-wise median of nearby matches. Store endpoints and command indices. The anchor supplies stroke count and connectivity. Unmatched strokes can survive unchanged up to resampling and quantization.
3. **Language.** Match names and simple plurals. For an unknown phrase, the [lexical index](lexicon.py) scores known nouns by shared ancestry in WordNet 3.0, penalizing lower-ranked word senses. It stores up to three candidates for 43,221 terms. This is a vocabulary of substitutions. The system has 321 distinct supported categories before extension.
4. **Execution.** A seed selects a layout and changes its coordinates and paint. Reconstruct the local curve at each pair of endpoints, smooth its joins, close small gaps, flood-fill enclosed areas and draw the ink. A small hand-written parser handles color, size, counts and first-pair spatial words. There are at most five objects. The paper, palette and lighting are procedural.

The [audit](audit.json) covers 891 layouts in the alphabet group, 72 layouts in the separate supported group and 72 more in the extension. The two sets of 72 use 92 of the 96 commands. Every command they use occurs in at least two alphabet categories. Of 311 strokes in the supported group, 38 had no matching neighbor. Of 376 in the extension, 36 had no match. The programs retain substantial information about individual drawings.

## Controlled comparison

The [96 prompts](prompts.json) are authored for this study. Each has two seeds, with seeds shared across direction reversals. There are 1,152 full-resolution PNGs across six methods. The previous renderer and SANA-Sprint have their own training histories. The whole-category exclusion applies to the restricted sketch generator only.

| Method | Information available |
|---|---|
| Previous | [Relief studio](../relief) in Combined mode, using its existing photo and region libraries |
| Straight | Restricted model with lexical substitutions, replacing every curve with its endpoint chord |
| Direct | Restricted model with learned curves, no substitutions |
| Transfer | Restricted model with learned curves and substitutions |
| With examples | Transfer plus 192 sketch records for each withheld category, with the same frozen alphabet |
| SANA-Sprint | Independent one-step 1.6B BF16 reference |

The first 24 prompts are 12 direction reversals. Next are 24 subjects with no training drawings, 24 other subjects with layouts whose drawings never contributed to the alphabet, then 24 broader prompts with unusual combinations, actions, photographic requests and lettering. The two noun groups differ in content. The comparison between Transfer and With examples on identical prompts isolates access to category-specific shape examples.

![Example comparisons with all six methods](scenes.jpg)

## Results

| Method | Caption / 192 | Withheld noun / 48 | Supported noun / 48 | Open caption / 48 | Both directions / 24 | Aesthetic | Diversity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous | 40 | 11 | 10 | 14 | 6 | 5.017 | 0.062 |
| Straight | 42 | 10 | 12 | 8 | 22 | 4.027 | 0.067 |
| Direct | 49 | 6 | 21 | 10 | 24 | 4.111 | 0.049 |
| Transfer | 49 | 10 | 21 | 7 | 22 | 4.396 | 0.075 |
| With examples | 60 | 25 | 21 | 7 | 22 | 4.463 | 0.072 |
| SANA-Sprint | 171 | 46 | 48 | 48 | 21 | 6.619 | 0.071 |

The [scorer](score.py) uses OpenCLIP ViT-B/32 for caption and noun retrieval and a LAION linear predictor for aesthetic scores. Caption counts require first place among all 96 original captions. Open caption is the subset of 48 open-ended images. The two noun columns use 48 candidate names with an identical generic prefix, removing all style words. Diversity is mean cosine distance between seed embeddings. The [report](report.json) includes each substituted noun and both seeds' predicted labels.

The raw ranking can give credit to empty pictures. Direct produced no objects on 44 of 48 withheld draws. Its six noun matches include two on plain paper. The other four came from partial noun matches. Transfer left two images empty and got ten matches on nonempty outputs. With examples left none empty and scored 25. The earlier studio sometimes renders an environment with no foreground. The report separately counts hits with an object in the program. SANA-Sprint lacks comparable plan metadata.

- **Learning the layout matters.** With examples improved withheld noun identification over Transfer by 31.3 percentage points, with a 95% interval of +8.3 to +54.2. The extra programs changed no supported-group pixels.
- **Curves matter when the right layout is present.** On the supported group, changing straight chords into learned bends gained 18.8 points in noun identification (+4.2 to +35.4). On the withheld group the difference was zero (−8.3 to +8.3).
- **Substitutions trade off against precision.** Transfer produced fewer empty outputs than Direct but each got 49 caption matches. The new system scored 7/48 open caption matches against 14/48 for Previous. A near-synonym can help while an extra noun can spoil a scene. For example “crescent” added a rainbow to a request for a star and moon.
- **The gap remains large.** Transfer trailed SANA-Sprint by 63.5 points in full caption retrieval (−70.3 to −56.8) and 2.22 points on the aesthetic proxy. Similar two-seed distances do not establish comparable variety or quality.

Intervals use 10,000 paired bootstrap resamples, with the two seeds kept together, direction reversals grouped, and equal weight assigned to each of the four prompt sets. No correction for multiple comparisons was made. A small, hand-authored suite does not measure broad natural-language performance. There are no human ratings.

### Checking spatial composition

For the first 24 prompts, the evaluator splits the canvas horizontally or vertically as requested. Each half is centered on an equal neutral square. The score compares the sum of crop-to-noun similarities for correct and swapped assignments. Both directions counts subject pairs and seeds where the score strictly prefers the right assignment for both captions. Direct got 24/24 and SANA-Sprint got 21/24. The simple half-canvas layout is especially favorable to this test. It does not assess depth, occlusion, actions or object interaction.

Whole-image caption matching did poorly at direction alone. Comparing the two original captions gave Transfer 47.9% and SANA-Sprint 58.3% with half credit on ties. The disagreement with the crop test is a reason to inspect the paired images.

## Reuse and novelty

The [geometry screen](novelty.py) reconstructs each generated pen path, centers and rescales it, rasterizes at 48 pixels, blurs the ink and compares cosine similarity with all available source sketches. It ignores background and color.

| Model | Library | Generated objects | Anchor nearest | Nearest cosine, median / 95th / max |
|---|---:|---:|---:|---|
| Transfer | 61,632 | 328 | 262 | 0.867 / 0.943 / 0.974 |
| With examples | 66,240 | 330 | 271 | 0.865 / 0.936 / 0.970 |

Transfer produced 189 unique PNG hashes and With examples produced 190. SANA-Sprint produced 192. The anchor is still the nearest source for roughly four of five objects. Shared pen movements do not remove dependence on object-specific layouts. The screen cannot measure novelty against unknown SANA-Sprint training data, and pixel differences alone do not establish it.

## Latency and resource use

Warm batch-one exports on the same rented host with one RTX A5000, 192 timed replays each. The CPU model was not recorded. Busy cost extrapolates from mean time at $0.27 per hour.

| System | Median | Mean | 95th percentile | Host memory | GPU allocation | Busy cost per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Transfer on CPU | 287 ms | 293 ms | 366 ms | 0.69 GiB | None required | $0.022 |
| SANA-Sprint on GPU | 493 ms | 493 ms | 504 ms | 6.12 GiB | 10.17 GiB | $0.037 |

Timing excludes model loading, setup, fitting, scoring and storage. The browser exports include UI updates, program serialization and PNG transfer to Python. Reference times include CUDA synchronization and PNG compression at level 1. The different export paths and concurrent host activity limit comparisons. CPU memory is the highest sampled worker and browser RSS sum during bulk generation and can double-count shared pages. The reference uses process peak RSS and peak PyTorch GPU allocation.

All 384 timed replays matched original hashes. The browser smoke test matched 110 additional renders across three builds, exercised curve editing and reset, and checked narrow layouts. A clean build reproduced all three HTML files, the report and the held-out contact sheet. [A separate refit](check_refit.sh) reproduced the restricted checkpoints byte for byte while omitting every withheld sketch file.

## Next experiment

The missing capability is learning how to arrange parts. A stronger test would supply a description of a new subject in terms of familiar parts, withhold all of its examples and test whether the renderer can put those parts together. This would distinguish a learned assembly rule from selecting a related animal or vehicle.

## Sources and credits

The sketch programs and examples adapt [Google Quick, Draw! vectors](https://github.com/googlecreativelab/quickdraw-dataset) contributed by players, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include resampling, clustering, alignment, averaging, recoloring and rendering. Keep attribution with exports. The lexical index uses [WordNet 3.0](WORDNET_LICENSE). Previous renderer examples adapt COCO photographs under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Their authors and sources appear with each comparison in the viewer.
