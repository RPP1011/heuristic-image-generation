# Cut & Join

An offline experiment in learning interchangeable vector fragments. It generates editable illustrations at 1024 × 1024 using a CPU and a browser. No neural model is used for training the generator, choosing parts, parsing text or rendering.

From this directory, use **Python 3.10+** with the standard library to build the studio. Open the output file locally. The weights and source credits are embedded in the page.

```sh
python build.py
```

Alternatively, generate an SVG directly using **Node 20+** without installing packages.

```sh
node generate.cjs "A red bus left of a blue car" 41215 > scene.svg
```

In the studio, choose a family, change just one fragment and toggle **Show sources** to inspect which regions changed. Move the join, bend or taper the object, change its width and mirror it. The JSON export records the final operations, source references and seed. SVG includes that metadata. Keep the JSON with a PNG export for attribution.

## Can half an object be replaced?

![First four GenEval objects. Each row uses the same two sources and the same deformation settings.](vector_samples.jpg)

The first two columns recombine fragments from the same photograph. The last two exchange the second fragment. Column three is what the shipped generator produces. The other three require training data to reconstruct missing pieces. These are the first four single-object prompts in order, seed zero within each prompt, without selection by outcome. The clock faces disagree, the second cow has no visible legs and one bicycle loses the geometry of its wheels. [Photograph credits](sample_sources.json)

## What was learned

- Start with the [previous experiment's](../README.md) 40 labeled COCO train2017 examples per object class. Group four similar silhouettes by overlap, allowing reflection and penalizing incompatible aspect ratios. Search six offsets along each axis. Rank joins using disagreement across masks, local intensity variation, foreground mass balance and the number of transitions across the cut. Repeat with four disjoint sources.
- Align the outer edges near the join and interpolate the innermost columns toward a shared cross-section. Fit up to nine colors per fragment by k-means on the masked image. Approximate connected boundaries with polygons in a 192 × 192 coordinate frame. The bundled model retains only one side from each of 640 source instances. The shared join uses information from all four members of each family. There are no input photos in the checkpoint, but the polygons preserve parts of real objects.
- Within each of two families, independently sample one of two first fragments and one of two second fragments. This gives **eight discrete pairs per class**. Use the geometric mean of source aspects, adjust pigment and warp the path coordinates using the sampled deformation parameters. The join rule, parameter ranges, object layout and shadows are hand-written. The model has no concept of a leg, handle or clock face. A low-detail cross-section can cut straight through an important structure.
- The strict prompt syntax supports 80 categories, a maximum of four instances, 12 colors and a limited set of two-object relations. If parsing fails, the studio offers a visible simplification using [previously learned caption associations](../phrases.json). The CLI prints the suggestion and exits without rendering. On the [48 earlier prompts](coverage.json), two parse directly, 43 have a proposed simplification and three lack one. These are development prompts. An extracted subject does not demonstrate understanding of the whole caption. A yellow bus parked on an empty road in the mountains becomes just a yellow bus.

## Where recognition drops

For each of the first 80 GenEval prompts, take the two sources used by the first seed. Rebuild their discarded halves from the training bank for a diagnostic. Compare both same-source and both cross-source combinations, keeping the parameter draws, split and shared cross-section fixed. The two combinations per prompt share source material. We resample prompts as units for the 95% bootstrap intervals. This diagnostic was designed after inspecting the initial renders.

| Input to the external evaluator | Passes | Rate |
|---|---:|---:|
| Earlier cutout renderer, forced to use those exact photographs | 145 / 160 | 90.6% |
| Vectorized, same-source halves | 25 / 160 | 15.6% |
| Vectorized, exchanged halves | 29 / 160 | 18.1% |

The same-source vectors lost 120 passes and gained zero relative to the cutouts. The difference is −75.0 percentage points (95% interval −81.9 to −67.5). This comparison bundles the effects of vectorization, palette reduction, deformation, layout, reflection and background. It cannot isolate any one of them. Trading halves then gained nine passes and lost five, a difference of +2.5 points (−1.25 to +6.25). The change due to swapping is inconclusive. A photo-trained detector may penalize illustrations even when people recognize them.

Across the four ordinary seeds for each single-object prompt, the shipped model passed 59 of 320 trials. On the first seed, the model passed 16 of 80, both earlier compact methods passed 45 each and photo blend passed 72. Suppressing interior layers and keeping each fragment's base pigment reduced the vector result to four passes. That ablation changes both texture and interior color structure.

## Full prompt list, one seed each

[GenEval](https://github.com/djghosh13/geneval) uses a fixed vocabulary and public prompts used during development. Mask2Former and CLIP operate only as external evaluators. These are in-domain checks and use the first seed (40931 + 4 × prompt index). They cannot establish general text-to-image quality. No new SANA-Sprint run was made for this diagnostic. The [earlier paired study](../context/README.md) evaluated different methods.

| Task | Vector passes |
|---|---:|
| Single object | 16 / 80 |
| Two objects | 10 / 99 |
| Counting | 14 / 80 |
| Colors | 17 / 94 |
| Position | 12 / 100 |
| Bind each color to its object | 7 / 100 |

The six-task macro-average is **0.1411** (76 passes in 553 images), compared with 0.7369 for the earlier blend and 0.7706 for cutouts on the same first seeds. Numeric seeds do not imply matching random variables across renderers. We retain the first-seed comparison separately from the 320-image test.

## Shape reuse and variation

For 320 single-object draws, isolate the 1024 px alpha mask without the shadow, crop to the occupied box, resize independently along each axis to 128 × 128 and compare with all 40 same-class training masks in both horizontal orientations. Take the maximum intersection over union. This discards aspect ratio and ignores interior appearance.

| Renderer | Median best overlap | Draws at or above 0.95 | Exact normalized matches |
|---|---:|---:|---:|
| Photo blend | 0.954 | 184 / 320 | 0 |
| Vector | 0.913 | 57 / 320 | 0 |

The median smaller fragment supplied 46.2% of the masked area before deformation. Each four-seed group used 3.625 distinct source pairs on average. Altering a contour can damage an object, and a new combination of familiar parts can still closely resemble its sources. None of these measurements establishes originality or perceptual diversity.

## Runtime and data

The full 553-image pass took 49.53 seconds including startup and PNG writes, about 89.6 ms per image. Median browser time from composition through canvas drawing was 10.4 ms, excluding PNG encoding, transfer and file I/O. The host reported AMD EPYC 7352, with an RTX 2000 Ada 16 GB for external evaluation. Some jobs overlapped. The CPU renderer needs no accelerator. This is a throughput observation without a matched SANA latency comparison.

The [two checkpoint chunks](model/) concatenate into a single gzip stream containing JSON. Use `python build.py --extract` to read the fragment data and credits. The source records include COCO file and annotation IDs, original URLs and license codes, plus Flickr attribution where returned (523 of 640 authors). The other 117 include links and IDs with missing author names. Code 4 denotes [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) and code 5 denotes [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The vector adaptations and illustration sheet are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

[Reproduction instructions](reproduction.md) · [Paired report](report.json) · [Scores, traces, overlap measurements and logs](metrics.tgz)
