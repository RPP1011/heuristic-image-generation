# Vista · Learning the setting independently of the subject

Vista can remove unrequested objects and draw a setting from text. **The gain is limited to scene cues.** On 96 new broad prompts it tied Gesture and remained far behind one-step SANA-Sprint. Keep it as an experimental rendering option. The next bottleneck is connecting subjects to the scene and to each other.

[Offline broad comparison](fresh.zip) · [Scene comparison](natural.zip) · [Raw evaluation logs](logs.zip) · [Paired intervals](results.json) · [Reproduction](REPRODUCE.md)

Each gallery contains a self-contained HTML file. Extract it, pick a prompt and switch seeds. Regions shows the pre-composition areas for each background. Previews are reduced from 1024 × 1024. The images below use predetermined indices.

## Test results

All six methods rendered the same 144 previously unused prompts twice on one host. The broad test has 48 PartiPrompts and 48 COCO validation captions. The scene test has 48 other COCO validation captions naming a sizable region. Every image was scored. No evaluator participates in the CPU pipeline. The tests are exploratory, with no human panel.

| Method | Broad /192 | Parti /96 | COCO /96 | Scene /96 | Scene noun /96 | Objects /84 | Quality | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gesture | 59 | 24 | 35 | 46 | 14 | 39 | 5.31 | .101 |
| Random | 46 | 21 | 25 | 37 | 7 | 41 | 5.33 | .172 |
| Single | 53 | 20 | 33 | 51 | 20 | 43 | 5.41 | .129 |
| Fusion | 58 | 23 | 35 | 52 | 23 | 41 | 5.41 | .130 |
| Vista | 59 | 23 | 36 | 52 | 22 | 42 | 5.33 | .105 |
| SANA-Sprint | 187 | 94 | 93 | 92 | 58 | 79 | 6.34 | .087 |

Broad and Scene count images where OpenCLIP ViT-B/32 ranked the correct caption first within that test. Parti and COCO split the same broad rankings. Scene noun uses 43 short label prompts. Objects requires all eligible named COCO objects detected by Faster R-CNN at 0.5 confidence. It misses spatial relationships and may penalize stylization. Quality is the broad mean LAION aesthetic predictor score. Seed distance is the mean of one minus CLIP image cosine across seeds. Larger variation can indicate lower fidelity. These measures are proxies and do not establish visual parity.

- **The maps follow the words.** On the scene test, the named category covered at least 7.5% of the unoccluded plan in 91/96 Vista images versus 5/96 Random. Matching the caption improved Fusion over Random by 15.6 percentage points, with a paired 95% interval of +5.2 to +26.0. Adding two maps to Single changed that score by only +1.0 point (−2.1 to +4.2).
- **That signal often disappears in the image.** In the stricter test replacing only the scene word with each possible label, CLIP ranked the original caption first in 6/96 Vista images and 40/96 Sprint images. Substitutions can produce awkward language. Vista improved mean scene caption cosine over Gesture by .0109 (+.0038 to +.0181). Its +6.25 point scene retrieval change remains uncertain (−4.17 to +16.67).
- **The broad tie hides 13 gains and 13 losses.** The difference interval was −6.25 to +6.25 points, resampling whole prompts 10,000 times within each broad source. In a [post-hoc split](coverage.json) the 46 renders with no explicitly recognized foreground word scored 5 for Vista versus 44 for Sprint. Even with multiple distinct foreground words, Vista scored 33/84 versus 82/84. For “two men … pulling their ties” the ties hang separately below the figures. Better backgrounds alone cannot resolve that.
- **Novelty is partial.** In 164 broad Vista fields, the median fraction of cells different from the nearest of the three selected, oriented source maps was 13.4% before painting. Adding two maps changed 8.2% of the cells versus the warped anchor. All 288 images per method were byte-distinct. At a diagnostic threshold of .05 normalized RGB RMS on 32 px thumbnails, there were [8 near pairs](repeat.json) for Vista, 21 for Gesture and none for Sprint. This does not test against every training image or exclude memorization.
- **Cost on one host.** On a matched 24-prompt subset, warm median / p95 times including PNG encoding and write were 382 / 466 ms for Gesture, 491 / 621 ms for Fusion, 515 / 588 ms for Vista and 822 / 860 ms for BF16 Sprint. The CPU subset reran one method at a time while evaluation shared the host. Sprint ran on an RTX A4000 alongside CPU rendering. No startup or data fitting is included. On the full broad run Vista peaked at 388 MB process RSS and used no GPU. Sprint used 6.77 GB RSS and 10.92 GB peak allocated GPU memory. Concurrent work and different hardware paths limit speed comparisons.

## What the model learned

The previous planner sometimes responded to “a mountain” by adding skis or to “a city” by adding a car. Vista can make the landscape itself the subject. Run these examples with seed 27 to compare the previous program, a learned backdrop with the original foreground and the adaptive version. They were chosen for diagnosis and are separate from scoring.

![Six scene descriptions comparing Gesture, Fusion and Vista](demo.jpg)

The generator takes only text and a seed. The new training stage reads COCO 2017 training captions and panoptic annotations. It learns which words predict visible regions and stores 10,211 low-resolution arrangements drawn from 53 background categories. The fit keeps 3,394 terms with positive, regularized evidence for a region covering more than 6% of a frame. For example, *beach* predicts sand, sea and sky with weights 3.04, 2.47 and 1.04. The input photos never enter the new training stage.

1. Reduce each sampled training mask to 40 × 40. Fill foreground holes from the nearest labeled background, then smooth the resulting categories. This can propagate a bad label across an occlusion.
2. Score candidate maps by shared caption words, word-to-region associations and exact class names. Penalize reuse by excluding the foreground and pose sources. Add seeded noise, pick an anchor and find two maps with similar category proportions.
3. Reflect and deform the three layouts, smooth their one-hot masks and combine their votes with weights 0.52, 0.28 and 0.20 to make a 128 × 128 field. A hand-written renderer clips gradients, windows, waves, foliage and other drawing operations to its regions at 1024 × 1024.
4. Reuse the [Gesture](../gesture64/README.md) foreground. The learned background has no source-photo pixels. The foreground can still carry recognizable details from earlier traced objects. The JSON records the sources, word evidence, region map, materials, body joints and drawing instructions.

**The five CPU runs** isolate what changes. Gesture is the previous generator. Random receives no caption cues for its backdrop. Single uses one selected map. Fusion combines three. Those four keep the foreground exactly fixed, verified before scoring. Vista uses Fusion when there is a direct region name or a learned weight of at least 1. It also drops unrequested foreground objects when none of the layers has an explicit word. Otherwise it keeps Gesture's setting.

## Try it offline

Download [kit.zip](kit.zip) and extract it into an empty directory. The six embedded programs replay without any extra data. The [PNG examples with programs](examples.zip) include two broad prompts and four scene prompts, selected by fixed index. Keep the program JSON alongside each image for attribution.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-24.json --out snow.png
python draw.py --replay natural-24.json --swap snow grass --out thaw.png
python draw.py --replay natural-24.json --horizon 0.1 --out shift.png
```

For new prompts, place [fields.zip](fields.zip), [poses.zip](../gesture64/poses.zip), [vectors.zip](../relief60/vectors.zip), [strokes.zip](../relief60/strokes.zip) and [parts.zip](../parts61/parts.zip) in that directory, still compressed.

```bash
python draw.py "A city" --seed 27 --out city.png
python draw.py "A mountain" --seed 27 --out ridge.png
python draw.py "A dog on the beach" --seed 42 --method fusion --out shore.png
python draw.py --case 24 --out snow.png
```

## Fixed-stride comparisons

![Broad prompts at indices 0, 12, 24 and every twelfth prompt thereafter](fresh.jpg)

![Scene prompts at indices 0, 6, 12 and every sixth prompt thereafter](natural.jpg)

COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Heuristic adaptations retain the earlier [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. The galleries and example programs include source credits. See [demo.json](demo.json) for the six diagnostic cases. Reference images are separate SANA-Sprint outputs.
