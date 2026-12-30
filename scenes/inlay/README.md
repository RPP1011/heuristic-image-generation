# 43 · Editable detail and color regions

**Local detail helped recognition. Local color did not clearly outperform an equally weak uniform tint.** On 96 controlled images, the evaluator identified both requested objects in the correct positions 19 times with Inlay, 6 with the previous Fusion model and 56 with one-step SANA-Sprint. On 96 broader PartiPrompts images, Inlay and Fusion both retrieved 14 correct prompts against SANA-Sprint’s 87. This is progress on a component. The gap in open-ended generation remains large.

[Download the offline editor](inlay_studio.zip) and open the HTML. Try *A red airplane above a blue bicycle*. Switch the region map on, select a region and change its texture or paint. The program records the three base sources, regional detail sources and coefficients. [Rebuild the interactive lab](reproduce.md) for direct region selection on the canvas and a two-seed gallery with the evaluator's guesses.

![First two matched direction pairs and first COCO caption](scenes.jpg)

Images reveal errors that the metrics miss. In the color-swap sheet below, Inlay preserves detail around the dog’s eyes but the head has a blue patch. The chair silhouette is malformed, the bicycle loses thin structures and the stop sign lettering is mirrored. A recognizable local texture cannot fix these geometry errors.

## How the renderer works

[Inlay](inlay.js) extends [Fusion](../fusion/) with a program of regional edits. It inherits the noun parser, drawing fallback, paired spatial constraints and three-photo base fields. The masks and aspect ratios are deliberately frozen. The same seed keeps orientation, scene layout, base photo blend and view fixed between conditions. No neural embeddings, denoiser or reference pixels enter the fit or renderer.

1. [Fit a partition](fit.py). Recreate the aligned RGB stack from the same 336 credited training images. Put a graph on the 128 × 128 grid. Neighbor costs increase where smoothed colors disagree across the three sources, with an additional penalty outside the silhouette. Start in the thickest part of the mask and add 15 seeds far from the others by shortest-path distance, discounting very thin areas. Assign each foreground pixel to the closest seed in that graph.
2. Learn two detail choices per region. Subtract blurred brightness from each aligned image and rank sources by local contrast energy. For the two strongest, store a four-bit signed correction relative to the mean high-frequency signal. At runtime, a seed picks one correction per region and sets its gain. The base field still uses all three registered photos. The detail operation can favor one strongly.
3. Choose paint locations. Prioritize larger, neutral midtones with low texture energy. Select the prefix closest to 34% of the visible area. This is a heuristic for paintable surfaces. These regions do not have semantic labels and can cut across anatomical boundaries.
4. Apply color. Map local brightness to a ramp through the requested pigment. Inlay applies 90% strength on the selected regions. Uniform applies 90% times the selected fraction to every pixel. They have the same area-weighted mixing coefficient, although the resulting color distance can differ. The [audit](analyze.py) verifies this equality within 10⁻¹⁰ for every fitted layer. All three new modes use the same local texture choices.

The two earlier controls are **Fusion** with the old global tint and **Natural** with no tint. **Detail** adds regional texture to Natural. **Uniform** and **Inlay** add the two paint policies to Detail. In the code these last three modes are `grain`, `wash` and `inlay`.

## Can you edit just one region?

[The intervention test](intervene.cjs) ran two independent edits on each of 1,792 regions across 56 categories and two fitted views. Switching detail changed 93.3% of the selected pixels overall. Toggling paint changed 99.7%. Every edit changed at least one pixel. None changed alpha or any other region on the logical tile. Scaling and filtering can spread final display changes across a boundary. [Per-region measurements](edits.json)

Across the main benchmark, [316 fitted layers](mix.json) used 88 distinct views, 219 combinations of view and source choices and 256 distinct detail contributors. Among 158 matched layers across two seeds, 74 kept the same view. In those 74 the median area that switched detail sources was 38%. Two repeated all the same choices. No layer took all detail from one source, but a single source accounted for up to 95.1% of the area, with a median of 56.2%. The previous 50% base weight cap does not bound this new detail channel.

## What was held out

The main [manifest](prompts.json) includes 24 noun pairs with two opposite spatial directions per pair, 24 COCO validation captions with annotated relations and 24 more validation captions without that filter. Each has two seeds. Selection excludes pairs from Syntax and Fusion and validation images from the preceding five caption tests. Nouns and relation vocabulary are familiar. This tests new combinations of known classes. All compared systems produce full 1024 × 1024 PNGs.

The separate [PartiPrompts test](broad.py) samples four prompts in each of 12 categories, excluding rows from Ink, Syntax and Fusion. The broad test is deliberately unrestricted by fitted object vocabulary. Related prompts can still be similar in wording. The later color reversal experiment reuses the first seed and both spatial directions. It is diagnostic and excluded from the main test.

## Recognition and color

For the 96 reversal images, split the image at the midpoint of the requested axis, pad each half to a white square and ask OpenCLIP ViT-B/32 to choose among all 48 nouns. Each panel must match the noun at the requested position. Compare with a second pass through the evaluator on grayscale versions. This is an automated diagnostic with potential cropping and color biases. An object spanning the split can affect both predictions.

| Method | Correct panels / 192 | Grayscale / 192 | Both nouns / 96 | Color order / 96 | Both nouns and color / 96 |
|---|---:|---:|---:|---:|---:|
| Fusion | 33 | 52 | 6 | 96 | 6 |
| Natural | 70 | 65 | 15 | 0 | 0 |
| Detail | 89 | 88 | 23 | 0 | 0 |
| Uniform | 79 | 88 | 21 | 0 | 0 |
| Inlay | 82 | 87 | 19 | 73 | 10 |
| SANA-Sprint | 140 | 130 | 56 | 9 | 8 |

Natural and Detail deliberately ignore requested colors on photo layers. Detail improved individual recognition over Natural by 9.9 percentage points in color and 12.0 in grayscale. The 95% paired bootstrap intervals were +4.2 to +15.6 and +5.2 to +18.8 points, respectively. The controls keep the silhouette, registration and base blend fixed. This supports keeping the detail operation.

Inlay improved two-noun recognition by 13.5 points over Fusion, with a 95% interval from +4.2 to +24.0 points. Compared with Uniform, its difference was −2.1 points with an interval from −11.5 to +6.3. There is little evidence that painting particular regions helps recognition more than reducing the amount of tint. Intervals use 10,000 draws of noun pairs within axes, keeping directions and seeds together. They are exploratory, without correction for multiple comparisons.

[Color order](score.py) requires both pigments to have channel dominance over .15, mean excess at least .0015 and centroid separation above .12 frame widths in the requested direction. The test rewards saturated regions and cannot tell whether color belongs to the intended subject. With [looser thresholds](sensitivity.json), Uniform moves from 0 to 72 passes, Inlay from 73 to 94 and SANA-Sprint from 9 to 58. Under the tighter thresholds all three score zero. This is why the combined metric cannot establish superiority.

[Grayscale predictions](gray.json) · [Panel predictions and nearest source matches](attribution.json) · [Paired intervals](report.json)

## Change only the two color words

In a [follow-up](flip.py) on the first seed of all 48 controlled prompts, exchange red and blue while holding the two nouns, direction and seed constant. For each half, measure the change in mean red minus blue over the entire half, signing it toward the new requested color. Require a change of more than one 8-bit level on **each** side. The last column additionally requires both object labels to be correct before and after the swap.

| Renderer | Two-sided response | Both objects correct twice | Response and recognition |
|---|---:|---:|---:|
| Fusion | 48 | 0 | 0 |
| Uniform | 48 | 7 | 7 |
| Inlay | 47 | 5 | 5 |
| SANA-Sprint | 32 | 20 | 16 |

Each column is out of 48. Positive change with no minimum magnitude gave the same response counts apart from SANA-Sprint, which passed 33. The color response measures what happens to the pixels on each side. Background changes can also move this measure. The small difference between Uniform and Inlay does not justify a preference for the more complex paint policy. [Per-prompt results](flip.json)

![First four noun pairs before and after a color swap](reversal.jpg)

## Transfer, appearance and diversity

Top-1 compares each generated image with all captions in its test using OpenCLIP. The main test includes both directions and uses a pool of 96 captions. Parti uses 48. The aesthetic proxy uses the LAION linear head. Seed distance is one minus image embedding cosine. These are automated comparisons, with no human ratings.

| Test and renderer | Top-1 | Image-text cosine | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|
| Main · Fusion | 30/192 | .254 | 4.18 | .082 |
| Main · Natural | 36/192 | .234 | 4.01 | .099 |
| Main · Detail | 40/192 | .237 | 4.22 | .113 |
| Main · Uniform | 41/192 | .239 | 4.25 | .109 |
| Main · Inlay | 42/192 | .252 | 4.28 | .108 |
| Main · SANA-Sprint | 134/192 | .339 | 6.57 | .092 |
| Parti · Fusion | 14/96 | .197 | 3.91 | .100 |
| Parti · Inlay | 14/96 | .195 | 3.94 | .103 |
| Parti · SANA-Sprint | 87/96 | .328 | 6.50 | .090 |

Main retrieval increased 6.25 percentage points over Fusion, with a 95% paired interval from +3.1 to +9.9. Mean alignment slightly decreased. The 12 additional matches came from nine direction images and three relation captions. On unfiltered COCO captions, both versions matched 5 of 48. The intervention applied to 22 of those 48 outputs. On Parti, only 32 of 96 PNGs changed and six remained empty. Local texture is a limited tool for improving arbitrary prompt coverage.

![First sampled prompt per Parti category](broad.jpg)

All 192 main outputs were distinct within both Inlay and SANA-Sprint. The median normalized 32 × 32 RGB RMS difference between seeds was .181 for Inlay and .236 for SANA-Sprint. Median distance to the nearest other prompt was .170 and .215. Neither had a cross-prompt neighbor closer than .01.

In the [source test](attribution.py), the closest of six same-noun photos belonged to the selected triple on 115/192 Inlay panels, versus 109/192 for SANA-Sprint using the same triple as a control. Detail scored 129/192. The test allows either orientation and uses the same image evaluator. This measures resemblance within the 336-source bank. It cannot establish novelty relative to either system’s full training data.

## Cost and verification

| Sequential replay | Mean ms | Median ms | p95 ms | Estimated USD per 1,000 |
|---|---:|---:|---:|---:|
| [Inlay](export_ms.json) | 228 | 224 | 264 | .011 |
| [One-step SANA-Sprint](reference_ms.json) | 680 | 682 | 696 | .032 |

Both ran on the same AMD EPYC 7453 host with one RTX A4000 at $0.17 per hour. The CPU renderer uses Chromium, including PNG export and transfer to Python. The BF16 reference includes CUDA synchronization and in-memory PNG encoding. Inlay’s worker and browser peaked at 1.01 GiB summed RSS, which can double-count shared pages. Reference process RSS reached 6.16 GiB and GPU allocation peaked at 10.17 GiB. The cost projection assumes continuous warm batch-one execution. Setup, fitting, evaluation, storage and idle time are excluded.

Both timed replays reproduced all 192 PNGs per method. A clean rebuild reproduced the editor ZIP, study, lab and first Inlay image. A further 24 controls rendered with the preceding editor matched byte for byte. The separate gallery checks cover live edits, predictions, region picking and mobile layout.

[Reproduce the experiment](reproduce.md) · [Parti scores](broad.json) · [Pixel distances](pixels.json)

[Source photographs and authors](../fusion/sources.json) under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) were cropped, mirrored, aligned, blended, decomposed, quantized and recolored. [COCO annotations](https://cocodataset.org/#termsofuse) and [Google Quick, Draw! sketches](https://github.com/googlecreativelab/quickdraw-dataset) were normalized, resampled and recombined under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
