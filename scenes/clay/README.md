# Which details help a drawing read correctly?

**The new details helped familiar combinations. The improvement in caption retrieval disappeared on new prompts.** On an independent COCO sample, replacing missing people with articulated figures looks more promising than adding surface effects. Neither method approaches SANA-Sprint.

Open the [reproduction guide](reproduce.md) to build the two offline demos. The first lets you inspect any comparison, edit strokes, change depth and rotate a light. The second selects human poses and places objects using training annotations. Both generators run on CPU. Neither uses neural weights, image generation services, photos or CLIP scores to pick a sample.

```sh
cd scenes/clay
python build.py
python actor.py build
```

Try *A banana with a mug handle* in **clay_study.html**. Change the renderer from Previous model to Hollow handle. Then try *A person holding an umbrella* in **pose_studio.html** and switch between Random pose, Words only and Words and placement. The program view exposes the chosen paths, placement, pose IDs, tag matches and joints. The separate pose prototype still renders at most one person.

## Surface experiment

![First seed for the first appearance of each supported part](roles.jpg)

The [assembly study](../assembly/) learned attachment boxes from 37 manually labeled drawings. It often filled the opening of a handle and moved clock hands without the dial. This experiment keeps its 345 subjects, 96 learned pen movements, parser, source shapes and attachment policy fixed.

- **Hollow** paints the donor handle as a thick loop, leaving the interior transparent.
- **Part detail** also places an inset dial around the two longest hand strokes, draws wheel hubs and spokes, and clips a vein pattern to each wing. These are manually specified drawing rules. The model did not discover those details.
- **Shading only** estimates distance to the layer boundary, smooths the resulting height field, then uses surface normals for diffuse shading and highlights. It has no information about hidden surfaces.
- **Sculpted** combines Part detail and shading. This was the intended full model before scoring. The settings are independently editable in the [renderer](clay.js).

I reused 96 prompts and added 24 new combinations and 24 open prompts. Every method drew both seeds at 1024 × 1024. The [manifest](prompts.json) is fixed. Five of the new combinations used substitutes, including an apple for a lemon and bread for an egg. All remain in the scores. The separate COCO studies below evaluate natural captions that I did not write.

### Main results

Counts are correct top-one matches among **the same 144 captions** for every image. A pair of seeds contributes two trials. Other columns are averages. Higher CLIP cosine indicates greater image and caption similarity. The aesthetic head is a proxy for visual quality. Seed distance is one minus the image embedding cosine between the two seeds. A high value can also reflect inconsistent outputs.

| Renderer | Repeated /192 | Fresh /96 | Total /288 | CLIP | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 53 | 12 | 65 | .255 | 4.53 | .081 |
| Hollow | 58 | 13 | 71 | .256 | 4.57 | .081 |
| Part detail | 69 | 12 | 81 | .260 | 4.74 | .076 |
| Shading only | 44 | 11 | 55 | .247 | 4.25 | .090 |
| Sculpted | 55 | 12 | 67 | .254 | 4.49 | .087 |
| SANA-Sprint | 160 | 94 | 254 | .353 | 6.89 | .082 |

Part detail improved retrieval over Previous by 5.6 percentage points overall, with a paired 95% bootstrap interval of +2.4 to +8.7 points. On fresh prompts alone the difference was zero, with an interval from −3.1 to +3.1 points. I averaged seeds per prompt, kept the original paired edits together and resampled within each group 10,000 times. These are exploratory comparisons without adjustment for multiple testing. The repeated prompts informed the design of the new rules.

The [report](report.json) also contains ranks computed within each split. With the original 96 captions as candidates, the original assembly renderer again scores 53/192 and SANA-Sprint scores 161/192. The 192 previous-renderer PNGs match the earlier study byte for byte. The 192 reference PNGs differ across the earlier A5000 and current L4 runs. The table uses the rerun on this host.

### What became recognizable?

A separate six-way test asks which part the image suggests. It uses generic phrases without the host name and includes every image with one requested part. The test has 16 repeated images and eight fresh images per role. Scores below pool both splits.

| Part | Previous /24 | Part detail /24 | Sculpted /24 | SANA-Sprint /24 |
|---|---:|---:|---:|---:|
| Wheels | 11 | 11 | 8 | 17 |
| Ears | 22 | 22 | 20 | 24 |
| Wings | 2 | 13 | 11 | 22 |
| Smiling face | 22 | 22 | 22 | 22 |
| Handle | 1 | 12 | 15 | 16 |
| Clock hands | 8 | 24 | 24 | 23 |

The improvements on isolated parts extend to some new hosts. For example, on the eight new handle images the evaluator chose handle once for Previous and five times for Part detail. It does not verify the attachment. In the banana example the handle is open but the join still looks tenuous. The [fresh comparison](scenes.jpg) includes a general prompt to show how quickly performance falls outside the grammar.

### Pixel checks

I looked for a bright, low-saturation region enclosed by darker pixels in the predicted handle crop. The region had to occupy at least 5% of the crop. The previous renderer met this criterion in 1/40 images, versus 38/40 for Hollow, Part detail and Sculpted. A pale painted area can fool this test. Inspect the [measurements](pixels.json) alongside the pictures. The different backgrounds and lack of program coordinates make this diagnostic unsuitable for SANA-Sprint.

On the separate [paired color check](binding.json), Sculpted passed 15/16 and SANA-Sprint passed 14/16. The test asks whether red and blue move in opposite directions in the expected vertical order. It requires two regions larger than 0.1% of the image, opposite red-minus-blue changes above 48 channel levels and a vertical centroid difference over 5% of the image height. The test can reward an unrelated change in the scene.

For a common near-copy check I compared downsampled 32 × 32 RGB images. Each query excludes its own prompt and other caption variants of the same controlled host. Sculpted had 287 distinct PNGs in 288 draws, including two empty outputs. SANA-Sprint had 288 distinct PNGs. The median root mean square distance to the closest remaining image was .124 for Part detail, .136 for Sculpted and .189 for SANA-Sprint on a 0 to 1 scale. This measures visual repetition within a run. Different noise, layout or background can change it without adding new content. It cannot rule out training-set copying.

## Random captions from COCO

I froze the renderers before sampling 32 captions from distinct COCO 2017 validation images by seeded shuffle. No language or category filter was applied. The human extension had not been built yet. The [random-caption audit](external/report.json) compares each of the 64 images per method against these 32 captions only.

| Method | Correct /64 | CLIP | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|
| Previous | 15 | .210 | 4.01 | .086 |
| Sculpted | 12 | .202 | 3.76 | .088 |
| SANA-Sprint | 63 | .310 | 6.58 | .097 |

![First eight random COCO captions and first seed, without filtering](external/comparison.jpg)

A [catalog diagnostic](external/coverage.json) cross-checks the caption words against non-crowd object annotations and counts each mentioned category once per prompt. The small alias list found 35 mentions across 23 captions. Of these, 20 had a corresponding drawing in the catalog and 19 were requested by the generated plan. The other 15 included 13 people, one surfboard and one orange. This is a partial count using explicit noun matches. It cannot tell whether an object was actually recognizable in the image.

## Follow-up on people and objects

I drew a separate set of 32 COCO validation captions containing common person words and excluded images in the random audit. This is a targeted follow-up. I inspected the prompts before implementing the pose renderer. The word filter includes a DVD player and a picnic table described as empty of people. I kept both examples. Each renderer uses the same two seeds per caption and the same 32-way retrieval task.

![First eight person-word captions at the first seed](people/comparison.jpg)

The [training script](learn_pose.py) reads the COCO train2017 captions, human keypoints and object boxes. It finds 18,032 candidate images with sufficiently complete poses. It takes a seeded sample of 2,400 tagged poses, each with 13 joints, a training image ID and nearby object boxes. A tag must occur in at least two of the image's training captions. The compiled [pose catalog](poses.json) is about 555 kB. It contains no photographs.

The [actor extension](people.js) builds a figure from connected limbs, a torso and a simple head. It draws every joint configuration directly from a training example. It does not synthesize new anatomy. The word-conditioned modes score a pose by inverse-frequency-weighted tag matches plus overlap with recognized object categories, then sample from up to ten near-best candidates. Words only lays the props alongside the actor. Words and placement also uses the relative training boxes of matching props. The actor path drops lexical substitutes and keeps up to three exact props, so its difference from the base is more than adding a person.

| Method | Correct /64 | CLIP | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|
| Sculpted without actor | 8 | .191 | 3.75 | .083 |
| Random pose | 8 | .213 | 4.39 | .120 |
| Words only | 11 | .216 | 4.46 | .084 |
| Words and placement | 13 | .219 | 4.59 | .087 |
| SANA-Sprint | 61 | .313 | 6.91 | .105 |

The gain over the base is five images. The [paired 95% interval](people/report.json) ranges from −6.3 to +21.9 percentage points. The increase in mean CLIP similarity was .028, with an interval from .017 to .038. The [program audit](people/audit.json) found 62 figure draws using 44 distinct training poses. Only 19 draws aligned at least one prop. The two word-conditioned methods chose identical poses for every seed. The images make the remaining problems visible. The seated figure can hover without a seat, a bus appears next to the person looking out of its window, and a crowd becomes one figure.

The strongest next test is to give the planner explicit contact constraints between a hand, seat or foot and its supporting object. The current planner only has relative boxes, so the hands can miss the object even when the chosen pose is appropriate. Any new version should be evaluated on another frozen, independently sampled set.

## Timing and reproducibility

The measured system was a RunPod host with an AMD EPYC 9254, a 5.1-core CPU quota and one NVIDIA L4 at $0.69 per hour. Both methods ran there using a batch size of one after loading. The heuristic used headless Chromium on CPU. SANA-Sprint used BF16 and a single inference step on the GPU. These timings include PNG encoding. The browser also transfers the bytes to Python as base64. Compression settings, architecture and visual complexity differ.

| Main study | Median | 95th percentile | Host RSS | Peak GPU allocation | Rental per 1,000 |
|---|---:|---:|---:|---:|---:|
| Sculpted | 215 ms | 267 ms | 0.79 GB | CPU only | $0.042 |
| SANA-Sprint | 687 ms | 698 ms | 6.47 GB | 10.92 GB | $0.131 |

Rental figures use mean warm time and continuous serial use of this host. They omit startup, fitting, scoring and file writes. The CPU method could run on a host without a GPU. Host memory uses a sampled process-tree RSS sum for Chromium, which may double-count shared pages, and a process high-water mark for the reference. GPU allocation is measured by PyTorch. These figures only cover the two timed renderers. The other variants and the person extension were evaluated in batch runs.

The main study reproduced all 288 PNG hashes for each timed method. Additional checks covered all five modes in both HTML builds and 24 outputs in the separate pose demo. The [reproduction guide](reproduce.md) includes commands to rerun the CPU fits, renderers, external evaluation and a blinded human ballot. The evidence does not include human votes.

The measurements use OpenCLIP ViT-B/32 with the OpenAI weights and a LAION linear aesthetic predictor. Both run after generation. The reference model's training corpus may include COCO images. This test cannot establish novelty relative to that training corpus. Restricting the prompt pool changes retrieval difficulty, so the two 32-caption studies and the 144-caption study should be read separately.

## Credits

The sketch programs adapt [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google and contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Operations include resampling, clustering, averaging, recoloring, shading and recomposition. Lexical substitutions use [WordNet](../strokes/WORDNET_LICENSE). The human figures use normalized joints and boxes derived from [COCO](https://cocodataset.org/) train2017 annotations. The independent prompts come from COCO val2017 captions. Credit the dataset contributors under CC BY 4.0 and preserve attribution with exports. Reference images were generated by [NVIDIA SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers).
