# Context · Inferring subjects, actions and scenery together

A CPU image generator that uses the same set of related training captions to choose extra subjects, a pose and a setting. It recovered the hidden class in **1,500 of 3,120** masked captions on its first guess. Translating those guesses into convincing pictures remains the harder problem. Context planned both requested categories in 96/96 pair images. An external detector recognized both in 54/96, compared with 86/96 for SANA-Sprint.

[Compare broad prompts](fresh.jpg) · [Compare pairs](natural.jpg) · [Broad gallery](fresh.zip?raw=true) · [Pair gallery](natural.zip?raw=true) · [Reproduce](REPRODUCE.md)

Extract either gallery and open `viewer.html` offline. Switch seeds, toggle **Layout**, then expand the object programs to inspect the selected training IDs, word associations, class frequencies and limb adjustments. The galleries include every image at preview size. The sheets sample every twelfth broad prompt or sixth pair, always seed A. All benchmark measurements use the full 1024 × 1024 files.

![Six non-neural methods and SANA-Sprint on eight evenly spaced broad prompts](fresh.jpg)

## Try it

Download [kit.zip](kit.zip?raw=true) for six editable programs with source credits. Run in the extracted directory using Python 3.10. No model download or GPU is needed.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-00.json --out original.png
python draw.py --replay natural-00.json --layer 0 --place 0.3 0.55 0.4 --out edited.png
python draw.py --replay edited.json --reset-placement --out restored.png
```

For new prompts, run from `scenes/context79` in a checkout of this branch with the same packages.

```bash
source env.sh
bash archives.sh
python draw.py "A skateboarder is doing tricks on a ramp." --method context --seed 42 --out ramp.png
python draw.py --group fresh --case 65 --method coupled --out contact.png
```

The JSON beside the PNG includes the program, registered photos and attribution. For this prompt the literal parser finds no explicit object category. The [caption index](neighbors.py) chooses COCO training image 289076 as its central example. Terms including *skateboard*, *trick*, *park* and *riding* inform the later choices. The program adds a skateboard and a person. In contrast, “Two runners get ready to race on a track” triggers *horse*, *jockey* and *riding*. The resulting collage contains a horse, yet OpenCLIP ranks the right caption first for seed A. A high rank can hide a clear visual error.

## What is learned

[Fit](fit.py) groups training captions for 118,287 images, indexed by 7,713 words, with 316,313 visible image-category links. The 4.6 MB index stores word counts and mask-area summaries. Generation uses no neural features, image scoring or neural text encoding. The independent reference and evaluators run in a separate environment.

[Retrieval](neighbors.py) weights up to 48 neighbors by rare word overlap, repetition across captions and document length. Each class gets weighted occurrence and size estimates. The algorithm selects a central scene using both text score and agreement with the class estimates. Added classes must appear there. The center also gets extra weight when proposing related words. The center supplies evidence. Separate existing libraries supply the surfaces, body keypoints and scenery maps.

[The planner](context.py) supports six variants that share the same [surface renderer](alloy.py).

- **Joint** uses the existing text parser, independent pose and background selection, and pairwise framing.
- **Shuffled** redirects retrieved rows to unrelated training images before inferring classes and related words.
- **Nouns** proposes up to two extra classes. It appends accepted nouns to the planning query. This can also affect default framing and scenery.
- **Scene** uses the extra words only to pick scenery and preserves every foreground layer.
- **Context** uses inferred classes and related words together for the scene and pose queries. The actor and background are still synthesized separately.
- **Coupled** also moves eligible props toward an endpoint suggested by the chosen pose, then uses two-bone inverse kinematics on reachable limbs. It preserves donor identities and background.

## Did the model infer missing subjects?

The [intact-caption diagnostic](subject.json) uses one caption for each of 4,769 other COCO validation images. Ground truth includes every sufficiently visible annotated category, even when absent from that caption. The literal baseline counts explicit matches only. This measures scene prediction before rendering, so an unexpected but plausible addition can still count as an error.

| Object sets | Precision | Recall | F1 |
|---|---:|---:|---:|
| Literal matches | 90.7% | 48.1% | 62.9% |
| Literal plus inferred | 83.6% | 60.5% | 70.2% |

For a harder check, remove the largest named non-person category and its recognized aliases. On 3,120 qualifying captions the remaining words recovered the class 48.1% of the time at rank one, 67.0% in the first three, and 37.6% after the normal acceptance rules. Shuffling retrieved evidence gave 2.4% at rank one. Always predicting the most frequent hidden class gave 4.6%. The paired rank-one advantage over shuffled evidence was 45.6 percentage points (95% interval 43.8 to 47.5).

The [exploratory word filter](filter.json) required an individual prompt word to support each addition across the full training set. Precision on new classes rose from 64.1% to 67.5%. The filter removed 225 unmatched guesses and 233 correct ones. [Routing](gate.json) between Nouns and Joint using this filter gave 66/192 broad hits, below either method. It is available separately in [gate.py](gate.py).

## Image results

Each method generated two seeds per prompt. The broad set uses 24 Flickr8k test captions, 24 complex T2I-CompBench prompts and 48 COCO validation captions. Another 48 COCO captions test named pairs. The prompt sets differ from [Tableau](../tableau78/README.md). An independent rebuild from the training annotations reproduced every one of the 1,728 CPU image hashes. We generated 288 matching reference images with one BF16 step of SANA-Sprint 1.6B.

| Method | Broad top 1 /192 | Cosine | Aesthetic | Seed distance | All objects /80 | Pair top 1 /96 | Both /96 | Both + geometry /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint | 70 | 0.242 | 5.58 | 0.116 | 56 | 54 | 53 | 12 |
| Shuffled | 58 | 0.233 | 5.54 | 0.106 | 55 | 44 | 51 | 10 |
| Nouns | 68 | 0.243 | 5.65 | 0.125 | 59 | 52 | 55 | 11 |
| Scene | 76 | 0.241 | 5.60 | 0.104 | 54 | 53 | 55 | 11 |
| Context | 79 | 0.245 | 5.67 | 0.112 | 58 | 49 | 54 | 12 |
| Coupled | 75 | 0.245 | 5.66 | 0.110 | 59 | 51 | 53 | 9 |
| SANA-Sprint | 186 | 0.312 | 6.45 | 0.081 | 76 | 90 | 86 | 28 |

Top 1 means the image chose the right caption among all prompts in that set under OpenCLIP. Cosine, the aesthetic proxy and distance between seeds are broad means. Diversity can include errors. Broad detection covers only 40 eligible prompts. The last column requires both detections plus relative positions and scale close to one annotated composition. Alternative valid compositions can fail. [Metric definitions and limitations](REPRODUCE.md#what-the-scores-measure).

**The evidence for an overall gain is weak.** Context improved broad retrieval by 4.7 percentage points over Joint (paired 95% interval −3.1 to +12.5), and by 10.9 points over Shuffled (+3.6 to +18.8). It lost five pair hits versus Joint. SANA-Sprint led Context by 55.7 points on broad prompts (46.4 to 65.1). The Flickr8k split was particularly difficult, with only 12/48 for Context compared with 48/48 for Sprint.

[Program traces](measure.json) show that the 58 broad images with inferred subjects account for only one net additional hit over Joint. Context changed the background in 188 images and pose sources in 66. Scene alone gained six hits, while Nouns lost two. These interactions prevent attributing the entire gain to any single component.

## Where do objects disappear?

**People account for most of the pair deficit.** Splitting the pair test into equal halves shows that 26 of the 32 fewer complete detections relative to Sprint came from prompts with a person. The same external detector scored all images. Its sensitivity to stylized artwork can exaggerate the gap.

| Both requested classes detected | Context | SANA-Sprint |
|---|---:|---:|
| Two non-human classes | 35/48 | 41/48 |
| Person and object | 19/48 | 45/48 |

On person prompts, Context's prop was recognized in 37/48 images but the actor in only 22/48. In 18 images the prop was found alone. The reference person was recognized in 47/48. The difference in person detections was −52.1 points (paired 95% interval −68.8 to −35.4). See [the breakdown](people.json).

The [stage audit](stages.json) tracked 144 requested non-human object classes across the pair test. The detector recognized 123 first sources and 117 second sources. Warping the second to the shared silhouette gave 107 detections. Fusion gave 111. Final size, position and styling on gray gave 94. In the full scene this rose to 118. Comparing placement on gray with the finished scene, 30 classes became detectable and six dropped below threshold. Even for the 94 classes with just one planned instance, detections increased from 61 to 73. A full scene provides context and occasionally another depiction of the same class. It also changes the detector's input distribution.

![Eight object examples through registration, blending and placement. Green scores meet the detection threshold.](stages.jpg)

## What the scores miss

- [Contact](touch.json) improved from 11/24 with Context to 18/24 with Coupled on 12 action prompts. The test checks whether an appropriate wrist or ankle comes within 5% of actor size of a prop. It can reward incidental overlap. The stricter pair geometry score fell from 12 to 9.
- In [24 shuffled preview rows](review.zip?raw=true) I judged 22 Sprint examples coherent. Context and Coupled each had 21 visibly broken or disconnected scenes and three with missing main content. The review covered Joint, Nouns, Context, Coupled and Sprint. This is a single assistant inspection at thumbnail size, with styles often revealing the method. [Saved ratings](review.json).
- All methods produced 288 distinct files. Each CPU method had one [near-duplicate pair](repeat.json) and Sprint had zero. Of 78,875 detailed 12 × 12 patches on Coupled object surfaces, 63.1% had correlation at least 0.95 with a registered donor. 20.2% reached 0.995. [Texture reuse](local.json) remains high. These checks cannot establish originality relative to the reference training set.
- The [failure inventory](difficulty.json) found 90 broad misses shared by every CPU variant. Sprint got 88 of those right. Even choosing among all six CPU renders in hindsight would yield only 102/192. The next experiment should hold poses and props fixed while testing how body shape, articulation and appearance affect the recognition of people and their actions.

## Time and resources

The same AMD EPYC 9254 host had a 5.1 CPU quota, 62 GB host RAM quota and one NVIDIA L4. Single-worker times include PNG writes for 24 matching requests with weights loaded. Setup, evaluation, storage and idle time are excluded. Costs apply the $0.69/hour host price to the mean time. The CPU methods use no GPU.

| Method | Median / p95 ms | Peak RSS MiB | GPU GiB allocated | USD per 1,000 |
|---|---:|---:|---:|---:|
| Joint | 279 / 446 | 378 | 0 | 0.0570 |
| Shuffled | 341 / 523 | 407 | 0 | 0.0699 |
| Nouns | 362 / 481 | 411 | 0 | 0.0704 |
| Scene | 328 / 490 | 411 | 0 | 0.0658 |
| Context | 392 / 501 | 411 | 0 | 0.0735 |
| Coupled | 396 / 530 | 410 | 0 | 0.0768 |
| SANA-Sprint | 683 / 696 | 6218 | 10.17 | 0.1338 |

[Scores and intervals](results.json) · [Plans, hashes and raw scores](logs.zip?raw=true) · [Subject test records](subject.zip?raw=true) · [Timing](compare.json) · [Reproduction steps](REPRODUCE.md)

Retain source credits from the portable JSON and galleries. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The separate reference images come from SANA-Sprint.
