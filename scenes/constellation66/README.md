# Constellation · Can object layouts compose?

**Relative positions improved in the program. The final images still lost recognizable objects.** The new solver reduced average error against validation geometry by 24%, yet it tied the previous method on broad caption retrieval and lost six complete detections. Keep Vista as the comparison baseline. The next experiment should target recognizable foreground shapes and plausible contacts at the sizes requested by the layout.

![Fixed-stride natural caption comparison at the first seed](natural.jpg)

## Head-to-head at 1024 × 1024

All methods received identical prompt strings and two integer seeds per prompt. We rendered 1,920 images in the main comparison. The 96 broad prompts combine 48 PartiPrompts and 48 COCO validation captions. The 48 separate natural pairs have two named classes with unambiguous boxes. A later diagnostic uses 48 synthetic prompts for combinations absent from all COCO training instance annotations. The table includes every render. These are automated proxy measurements, with no human ratings.

| Method | Broad retrieval /192 | Pair retrieval /96 | Both detected /96 | Both placed /96 | Triple retrieval /96 | All three detected /96 |
|---|---:|---:|---:|---:|---:|---:|
| Vista | 65 | 34 | 19 | 4 | 32 | 16 |
| Classes | 63 | 35 | 19 | 3 | 29 | 9 |
| Context | 65 | 36 | 13 | 3 | 29 | 12 |
| Guard | 65 | 35 | 17 | 5 | 35 | 14 |
| SANA-Sprint | 189 | 93 | 81 | 36 | 86 | 51 |

Retrieval counts the correct caption ranked first by OpenCLIP ViT-B/32 within the suite. Detection requires every target class at confidence 0.5 with Faster R-CNN. Both placed additionally requires approximate offsets and size ratio relative to the annotated pair. The source photograph represents one valid composition and can differ from another reasonable response. A detector trained on photos can also miss stylized drawings.

- **Geometry.** On the 88 pair renders with one planned instance of each target, Vista's mean error was 1.057, Classes 0.871, Context 0.781 and Guard 0.806. Guard minus Vista was −0.251 (95% interval −0.436 to −0.077). The error is Euclidean distance between three features of the pair, absolute horizontal separation and signed vertical separation divided by the larger extent, and log extent ratio. The placement check tolerates 0.35 per offset and a factor of two in ratio. It allows horizontal reflection. See [pair.py](pair.py).
- **Visibility.** In the 82 pair renders with an active solver, Guard reduced cases with a predicted occlusion above 25% from 24 to 8. On the broad set the solver applied to just 48/192 images. All eligible named objects were detected in 42/72 Guard images compared with 48/72 Vista and 70/72 Sprint. Guard minus Vista was −8.33 percentage points (−16.67 to −1.39). The broad retrieval difference was 0 points (−4.17 to +4.17).
- **Composition.** All 96 Guard triple renders used more than one training layout. In 64 the program contained exactly the requested three classes and used two different layouts linked by a shared object. The remaining programs contained additional objects or duplicates. Triple retrieval improved over Context by 6.25 points (+1.04 to +12.5) and over Vista by 3.13 points (−4.17 to +11.46). The latter remains uncertain. The exclusion applies only to annotated COCO training combinations. It says nothing about Sprint's training history.
- **Image quality and diversity.** The broad aesthetic proxy averaged 5.26 for Guard, 5.28 for Vista and 6.55 for Sprint. Mean CLIP distance across seeds was .109, .108 and .082 respectively. Higher variation can reflect prompt errors. Each method had 288 unique PNGs across broad and natural suites. At 32 px and normalized RGB RMS below .05 there were three near pairs for each CPU method and zero for Sprint. This limited [repeat check](repeat.json) cannot rule out reuse of training shapes or layouts.
- **Cost.** On the same 24-prompt subset the median / p95 times including PNG write were 281 / 353 ms for Vista, 295 / 364 for Context, 301 / 386 for Guard and 493 / 511 for BF16 one-step Sprint. CPU timing used one generator at a time. The host also ran other evaluation work. Guard used 549 MB peak process RSS on the full broad run. Sprint used 6.62 GB RSS and 10.92 GB allocated GPU memory on the A5000. The CPU generator used no GPU. These timings exclude startup and fitting.

[Main results](results.json) · [Unseen triples](novel_results.json) · [Latency](latency_guard.json) · [Size and detection changes](visibility.json)

The intervals use 10,000 paired prompt bootstrap replicates, keeping the seeds together. Broad retrieval is stratified by source and pairs by person presence. No correction for multiple comparisons was applied. Public prompts may overlap external pretraining.

## Two follow-ups on the same prompts

**Size cap.** In the natural pair test, 15 of the 56 uniquely matched targets that grew by more than 25% lost their detection. I kept Guard's centers fixed and capped growth while preserving actor depth order. Detection of both objects rose from 17 to 23/96, but agreement with the source arrangement fell from 5 to 1. Broad complete detections rose from 42 to 47/72 and triple detection stayed at 14/96. The [size experiment](cap_results.json) is exploratory. [Selected examples](cap.jpg) · [Credits](cap_sources.json) · [Logs](cap_logs.zip)

**Parsing.** The phrase “I can see” inserted a tin can into the drawing, and “a pair of scissors” could produce two copies. The optional [reading.py](reading.py) normalizes a pronoun plus modal and two single-category pair expressions before planning. The [first-seed program audit](reading_audit.json) improved from 32 to 48 exact class lists out of 48. On both seeds, correct triple detection went from 14 to 16/96 and retrieval stayed at 35/96. This is a narrow grammar repair. It does not demonstrate general language understanding. [All edited prompts](reading.jpg) · [Credits](read_sources.json) · [Scores](read_results.json)

## Inspect the result

[All broad prompts](fresh.zip) · [Natural pairs](natural.zip) · [Unseen combinations](focus.zip) · [Full-size PNG examples and programs](examples.zip) · [Raw logs](logs.zip) · [Reproduction](REPRODUCE.md)

Each comparison ZIP contains one offline HTML file. Pick a prompt and seed, then toggle **Layout** to see nominal object bounds. The trace shows the training image IDs and which object linked two arrangements. Bounds describe the program's square extents, not segmentation masks. All evaluation used 1024 × 1024 PNGs. The gallery uses thumbnails.

Extract [kit.zip](kit.zip) into an empty directory. Six embedded programs replay without other downloads. Use Python 3.10.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-24.json --out pair.png
python draw.py --replay natural-24.json --layer 0 --place 0.27 0.52 0.40 --out shift.png
```

The three values set the center and longest nominal dimension in canvas units. The layer's joints move and scale with it. The background and other objects stay fixed. Save the exported JSON with the image for attribution and further edits.

For new prompts put [layouts.zip](layouts.zip), [fields.zip](../vista65/fields.zip), [poses.zip](../gesture64/poses.zip), [vectors.zip](../relief60/vectors.zip), [strokes.zip](../relief60/strokes.zip) and [parts.zip](../parts61/parts.zip) alongside the extracted files. Leave those six archives compressed.

```bash
python draw.py "A cat near a dog" --seed 27 --out pets.png
python draw.py "A bird, a giraffe and a cup" --seed 93 --out group.png
python draw.py --case 24 --method vista --out original.png
```

## How the layout is constructed

The model learns from COCO training boxes and caption terms. It stores 558,094 boxes in 99,557 layouts, indexed by category counts and 3,494 words. All CPU methods start with the [Vista](../vista65/README.md) plan. The field, object identities, colors, shape sources and pose sources are fixed for the four main CPU runs. They use no neural weights, generated reference or neural ranking. A training image used by the foreground or field cannot supply that scene's layout.

- **Vista** keeps the previous placement.
- **Classes** prioritizes coverage, penalizes extra objects and compares the requested subjects' aspect ratios to candidate boxes. It adds seeded noise. If a layout covers only part of the request, the solver finds another layout with a common object, scales and translates it to align that object, then transfers the new positions. Disconnected objects occupy a side strip. Explicit directional phrases can bypass the solver.
- **Context** also weights shared caption terms by inverse document frequency. It uses the same geometric procedure. Relative sizes are compressed with an exponent of 0.78 before fitting the group on the canvas.
- **Guard** starts from Context. It projects the actual object and actor silhouettes at low resolution, checks the painter's depth order and searches over spacing and a size floor. It penalizes hiding more than 15% of a silhouette, shrinking an object and departing from the proposed arrangement.

## Additional comparisons

![Every twelfth broad prompt with seed A](fresh.jpg)

![Every sixth held-out triple with seed A](focus.jpg)

COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The foreground drawings still use traced appearance sources. Heuristic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. The galleries and portable examples contain the corresponding credits. Reference images are separate SANA-Sprint outputs.
