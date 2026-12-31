# 56 · Stencil

**Moving the person into contact with the object made the action easier to recognize. It also made the subjects harder to identify.** On 96 paired decisions, Stencil matched the action 69 times. Keeping the same pose and moving the object away scored 59. SANA-Sprint scored 90. On natural interaction captions, independent subjects still worked better.

[Try the pose editor](studio.zip) · [Six full-size examples and editable programs](examples.zip) · [Reproduce the experiment](reproduce.md) · [Primary results](results.json) · [Follow-up results](cross.json)

Unzip the editor and open `studio.html` offline. Pick a prompt pair, move the placement slider and toggle the joints or silhouettes. Switching to Standing beside loads a separate standing pose. Both seeds are available. The editor renders compressed layers with simplified shading. The Python command under the controls generates benchmark pixels. Keep the displayed credits with browser exports.

![The offline inspector showing a rider, mixed texture sources, training pose and joint overlay](studio.jpg)

## Try a new prompt

Use Python 3.10 and Bash in `scenes/stencil` on [experiment/stencil](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/stencil). Keep its sibling directories. The generation path uses no neural encoders, detectors, diffusion, model scores or remote requests.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
python draw.py 'A woman is riding a horse near a field.' --seed 994863036 --out rider.png
python draw.py --replay rider.json --contact 0 --out separated.png
python draw.py 'A man holding an umbrella in the rain' --engine context --out rain.png
python draw.py --set natural --case 0 --engine combined --out independent.png
bash checks.sh
```

Each PNG has a JSON program with source IDs, credits, parameters and digest. `--contact` ranges from zero to one on supported actions. `--mirror` reflects a posed scene. The default engine demonstrates the interaction model. Choose `--engine straight` for the more reliable natural-caption baseline. [checks.sh](checks.sh) passed in a clean copy without the original training photos or evaluation models.

## What changed

[Splice 55](../splice55/README.md) creates recognizable objects by registering two examples and joining parts of their appearances. The Straight control uses a straight cut and keeps subjects in independent slots. [Tandem](../tandem/README.md) learned relative positions and poses, but separately chosen outlines often missed the intended contact.

Stencil reuses Tandem's library of 13-joint poses and relative object boxes. [learn.py](learn.py) recovers 901 person and 952 object silhouettes from the COCO train2017 annotations. [stencil.py](stencil.py) ranks examples using the caption verb, distance from the expected joint group, clipping and seeded variation. The verb cues and joint groups are hand-written. For an action, the two visible silhouettes and offset come from a single training image. This preserves the contact boundary and also copies the training pose and any segmentation errors. Standing beside uses a separate standing figure.

[warp.py](warp.py) fits the appearance of a different clothed person to the target pose. Each body segment maps pixel positions to local coordinates. The renderer averages those coordinates near joints. The object surface combines two additional photographs and registers the result to the visible object mask. All three appearance sources are distinct and checked against the geometry source. The active path replaces the foreground with one person and one object. It can drop secondary subjects. The fallback is Straight.

[Context](surround.py) uses a separate background model. [context_fit.py](context_fit.py) removes annotated foreground instances, dilates the holes and fills them with classical inpainting. It excludes heavily masked pictures, leaving 1,002 training scenes at 160 × 160. A caption index ranks candidates, excludes the foreground sources and picks two with seeded noise. A minimum-cost path joins them while penalizing color jumps and visible filled areas. This arm was added after inspecting activation counts. Treat it as exploratory.

## 1. Change only the action

[Paired prompts](focus.json) · [All 960 previews](focus.zip) · [Scores](focus_scores.json) · [Geometric checks](contact.json)

This reuses Tandem's controlled test. Eight objects × six contexts × two seeds give 96 action-versus-standing decisions. The two captions in each decision share a seed. An external OpenCLIP evaluator chooses the assignment with the higher summed cosine, awarding half credit for a tie. Chance is 48. A second, stricter measure requires each image independently to prefer its own caption.

| Method | Correct assignment / 96 | Both images prefer their captions / 96 | Person and object detected / 192 |
|---|---:|---:|---:|
| Straight, independent slots | 48 | 2 | 159 |
| Apart, same action pose with gap | 59 | 14 | 73 |
| Flat, constant color per posed layer | 61 | 30 | 9 |
| Stencil, posed and textured | **69** | 18 | 81 |
| SANA-Sprint, one step | 90 | 45 | 183 |

The Stencil gain over Apart is **10.4 percentage points** (paired 95% bootstrap interval +6.3 to +14.6). Stencil trails SANA-Sprint by 21.9 points (11.5 to 31.3). The inference rests on only eight category clusters. Chairs and horses each score 12/12. Suitcases score 5/12. Straight has 70 exact ties and often produces the same image for both prompts.

[Checks](join.py) verify identical appearance sources, pose, orientation, scale and setting between Apart and Stencil. Standing images are byte-identical. All 96 action images move from separated to within 1% of person height using the renderer's own masks. All 96 standing images remain separated at the 3% threshold. This confirms layer placement. The independent detector and strict caption scores show how often meaning is still lost.

![First seed for eight actions with independent, separated, posed and reference subjects](focus.jpg)

## 2. Does it transfer to natural interactions?

[48 previously unused COCO validation captions](natural.json) · [All 672 primary previews](natural.zip) · [Follow-up comparisons](cross.jpg)

The subset requires a human term, action cue, person annotation and a named annotated object in the interaction vocabulary. The rule activates on 43 prompts. All 48 stay in the comparison, with two seeds each. The target is the correct caption among 48.

| Method | Caption hits / 96 | All named targets detected / 96 |
|---|---:|---:|
| Straight | **48** | 79 |
| Apart | 28 | 46 |
| Flat | 18 | 11 |
| Stencil | 23 | 43 |
| Context, posed with learned setting | 30 | 53 |
| Background only | 10 | 1 |
| Combined, independent with learned setting¹ | 39 | **81** |
| SANA-Sprint | 90 | 86 |

Stencil loses 26.0 caption points relative to Straight (95% interval −38.5 to −13.5). A learned setting recovers some of those misses. The extra Combined arm also falls short of Straight on these captions. Cropped heads, distorted limbs, missing prop regions and loss of extra nouns are visible failure modes.

![Independent and posed foregrounds with both backgrounds, followed by SANA-Sprint](cross.jpg)

## 3. Broad test at 1024 × 1024

[96 fresh prompts and seeds](holdout.json) · [All 960 primary previews](gallery.zip) · [Image scores](fresh_scores.json) · [Reference timings](reference.jsonl)

The broad test contains 48 PartiPrompts and 48 COCO validation captions. Only four prompts activate the interaction model. The 184 inactive Stencil outputs are byte-identical to Straight.

| Measure | Straight | Stencil | Context | Background only | SANA-Sprint |
|---|---:|---:|---:|---:|---:|
| Correct caption first of 96 | 52/192 | 50/192 | 66/192 | 32/192 | 186/192 |
| PartiPrompts / COCO hits | 23 / 29 | 23 / 27 | 28 / 38 | 10 / 22 | 92 / 94 |
| Text–image cosine | .226 | .225 | .237 | .224 | .319 |
| Aesthetic proxy | 5.19 | 5.18 | 4.74 | 3.74 | 6.65 |
| Named categories detected | 90/98 | 88/98 | 91/98 | 17/98 | 95/98 |
| All categories on multi-category cases | 17/22 | 15/22 | 17/22 | 1/22 | 22/22 |
| Mean seed distance | .155 | .155 | .210 | .175 | .087 |
| Distinct PNG digests | 192 | 192 | 192 | 192 | 192 |
| Nearest training photo cosine, median / p95 | .719 / .796 | .720 / .796 | .710 / .826 | .747 / .831 | .727 / .859 |
| Median / p95 milliseconds through PNG | 119 / 139 | 118 / 139 | 133 / 154 | 100 / 106 | 516 / 522 |
| Peak host RSS, GB | .217 | .229 | .256 | .256 | 6.790 |
| Peak CUDA allocation, GB | 0 | 0 | 0 | 0 | 10.920 |
| Rental per 1,000 at median | $0.006 | $0.006 | $0.007 | $0.005 | $0.027 |

Context gains 8.3 points in caption matching over Stencil (95% interval +2.1 to +15.1) and loses 0.44 aesthetic points (−0.60 to −0.28). It still trails SANA-Sprint by **62.5 caption points** (53.6 to 71.4). SANA-Sprint also scored 1.92 points higher on the aesthetic proxy.

¹ After seeing the natural-caption regression, we ran a fourth combination on 288 more images. Combined also gets 66/192 broad hits, up 7.3 points over Straight (+0.5 to +14.1). On natural captions its difference from Straight is −9.4 points (−21.9 to +3.1). These are post hoc estimates on the same prompts. [Fourth-cell results](cross.json) and [additional records](extra) are separate from the 2,592 primary previews.

![Broad natural-language comparisons with procedural and learned settings](gallery.jpg)

## Reuse and limits

[Audit](audit.json) · [Nearest photographs](neighbors.json) · [Sample programs](examples.zip)

- The 192 controlled Stencil images use 156 distinct person–object mask pairs and 101 distinct appearance triples. All 96 action images take both outlines from the same training picture. The texture assignments vary while training poses recur.
- In 20/192 broad Context images, the closest whole-image neighbor among 1,535 appearance photographs is one of the two selected backgrounds. A separate check at 160 px finds 20.1% of all 8 × 8 tiles match an unmasked source neighborhood. It compares the two chosen donors at corresponding positions after reflection, removes mean color, requires contrast of at least 10 and uses RMS below 7 on the 0–255 scale. Background alone scores 24.7%. The other methods score under 0.01% against those particular donors. This check misses other reuse.
- Background-only images still produce 17 category detections. Case 59 gets a person detection on a blurry filled area. Case 70 retains fragments of legs. The model can leave evidence of what it tried to remove. In case 48 a two-source elephant has an implausible body and appears in water. A high category score can coexist with poor shape and placement.
- Wall time and memory came from the same AMD Ryzen 7 7700 host with an RTX A4500 20 GB rented at $0.19/hour. The heuristic arms use CPU only. SANA-Sprint uses BF16 and one step. Costs extrapolate median time at batch size one and exclude loading, fitting, evaluation and startup. Context and Background share one process high-water RSS. Some workloads overlapped on the host.
- OpenCLIP ViT-B/32 provides retrieval, cosine, seed distance and features for a linear aesthetic head. The metrics share an encoder. Faster R-CNN at 0.5 confidence checks category presence on 38 broad COCO prompts. It cannot establish count, geometry or correct interaction. Seed distance can reflect irrelevant changes. No human ratings have been collected. The [review tool](review.py) supports a label-hidden comparison with both seeds.

The next useful test is to preserve the recognizable independent surfaces while moving a small number of contact points. Compare that with replacing the entire object outline. Keep pose-sensitive pairs and unrestricted prompts separate so a controlled gain cannot hide a loss in natural scenes.

## Attribution

[COCO](https://cocodataset.org/) annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Wardrobe credits](wardrobe.json) and [object and background credits](../motif/sources.json) record the original photographers, source URLs and individual BY or BY-SA 2.0 terms. Adapted artwork uses [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Changes include masking, inpainting, cropping, registration, color adjustment, warping and compositing. Keep credits with exports. [PartiPrompts](https://github.com/google-research/parti) · [Reference model](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers).
