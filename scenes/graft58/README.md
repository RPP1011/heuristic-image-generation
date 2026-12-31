# 58 · Graft

**More object names helped when they pointed to the right shapes.** The expanded renderer with supplied names matched 65/192 broad captions, compared with 54 for Pivot. Names learned from captions alone scored 52. SANA-Sprint scored 185. The broad comparison still shows a large quality and composition gap.

[Explore the vocabulary offline](studio.zip) · [Six full-size images and their programs](examples.zip) · [All broad comparisons](gallery.zip) · [Reproduce the run](reproduce.md) · [Results](results.json)

## Which names did it learn?

![The vocabulary browser showing an alarm clock, its two source regions and caption counts](studio.jpg)

Unzip the browser and open `vocabulary.html`. Search for a word, filter for groups with a match, a miss or no guess, and reveal the annotation. The two source crops and caption counts show why a guess may be convincing even when it describes something else. The browser displays the registered surface before layout, rotation and finishing.

The experiment added **1,947 regions in 740 groups** from 1,662 COCO training photographs. Every group has two or three source images for drawing. LVIS supplied masks and group membership. Only the naming step runs without the new labels. The group selection used the annotation vocabulary to exclude overlap with the old categories. The hidden-name test does not establish unsupervised discovery of shapes. The new groups include subtypes, components and materials, so 740 groups cannot be interpreted as 740 independent new kinds of whole objects.

The learner counts words and adjacent pairs in training captions, favors terms unusually frequent in a group and suppresses ambiguous associations. It inferred 645 phrases for 459 groups. In 343 of the 740 groups it found at least one normalized name or synonym from the annotation list. With randomly reassigned groups, the median over 2,000 runs was zero matches and the central 95% spanned zero to two. Among 370 inferred phrases with unambiguous supplied mappings, 349 pointed to the same group. That last figure excludes terms outside the supplied list.

Examples include **alligator**, **ambulance** and **alarm clock**. A group of bedspreads acquired the name “hotel”. Apron masks acquired “apron” alongside “chef” and “preparing food”. The data show frequent co-occurrence, which can describe an object, its user or its setting.

[Group-by-group audit](audit.json) · [Shortlisted terms and counts](evidence.json) · [Accepted inferred phrases](inferred.json) · [Supplied labels](names.json)

## Try it

Use Bash and Python 3.10 in `scenes/graft58` on [experiment/graft58](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/graft58). Keep the sibling directories.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
python draw.py 'A blue violin to the left of a gray chair.' --engine named --out violin.png
python draw.py --replay violin.json --layer 0 --tone red --out red.png
python draw.py 'A violin' --engine blind --out inferred.png
python draw.py --region 4 --seed 8139 --out clock.png
python draw.py --set fresh --case 3 --engine graft --out rabbit.png
bash checks.sh
```

The renderer is CPU-only. It uses symbolic phrase matching, sampled object slots, masks, optical registration of two source regions and a direct texture split. It does not call neural models. SANA-Sprint and the neural judges run separately. Each PNG has a JSON program with its seed, bindings, sources, coordinates, colors, credits and digest. Replay changes the recorded program directly. A new text prompt reruns the planner and can change additional layers.

| Method | What the renderer receives |
|---|---|
| Pivot | Previous 80-way planner, including its person–object route |
| Blind | Previous vocabulary plus phrase mappings inferred from captions for anonymous groups |
| Named | Previous vocabulary plus supplied names and synonyms |
| Shuffled | Same phrase matches as Named, with new group IDs permuted so none retain the correct assignment |
| Graft | Both sources of names, preferring longer phrases and breaking ties in favor of supplied names |
| Local | Follow-up on the controlled edits only, restricting color context during view selection |

The default CLI mode is Graft. **Use Named for the strongest broad result in this run.** Blind is the experiment to use when inspecting what the data suggested without the additional names. The old vocabulary and layouts remain available in every mode. A new phrase match uses the independent object layout and can bypass Pivot's pose selection.

## Where it fails

![Selected new nouns and two misleading caption associations](examples.jpg)

These examples were selected after inspecting changes in retrieval rank. Both seeds of “a violin” went from a miss with Pivot to a hit with Blind and Named. The violin still has broken geometry. In the rabbit example, the watch is a separate object and the gecko is missing. For the cats on sneakers, “perched” adds a parakeet in Graft. In the bus caption, “buses” and “building” trigger a blinker and a dish antenna. A term can be informative about a group without naming it. [All previews](gallery.zip) include both seeds and all methods.

The next useful test would separate **what a phrase refers to** from **what it often appears near**, then require that the proposed layer helps render that phrase without displacing explicit objects. The alarm clock preview also shows a second limitation. Combining analog and digital clocks by a spatial split gives an incoherent result even with a correct name.

## Primary comparisons at 1024 × 1024

[All scores](results.json) · [Broad gallery](gallery.zip) · [Natural gallery](natural.zip) · [Composition gallery](focus.zip)

Each arm rendered both seeds of every prompt. A hit means the image ranked its own caption first among all prompts in that set, using OpenCLIP ViT-B/32. The two halves of Broad are scored within the full 96-caption pool. The natural test has a 48-caption pool. The controlled test has 96 captions. Compare methods within each column.

| Method | Broad /192 | Parti /96 | COCO /96 | Natural /96 | Controlled /192 |
|---|---:|---:|---:|---:|---:|
| Pivot | 54 | 17 | 37 | 38 | 7 |
| Blind | 52 | 20 | 32 | 41 | 47 |
| Named | 65 | 25 | 40 | 52 | 77 |
| Shuffled | 41 | 12 | 29 | 18 | 18 |
| Graft | 62 | 26 | 36 | 45 | 77 |
| SANA-Sprint | 185 | 94 | 91 | 91 | 171 |

On the [broad draw](holdout.json), Named versus Pivot was 5.7 points (95% interval 0.5 to 11.5). Named versus Shuffled was 12.5 points (95% interval 6.8 to 18.8). Blind versus Pivot was -1.0 points (95% interval -6.8 to 4.7). Named versus SANA-Sprint was -62.5 points (95% interval -71.4 to -53.1). Graft triggered an extension on 64/96 broad prompts.

The [natural set](natural.json) requires the named object in both a COCO validation caption and LVIS validation annotations. This selection favors Named. It linked at least one target on 48/48 prompts, Blind on 34/48 and Graft on 47/48. This checks program IDs before rendering. Named versus Pivot on image retrieval was 14.6 points (95% interval 5.2 to 24.0). SANA-Sprint remains ahead in every retrieval column.

![First seed of every twelfth broad prompt](gallery.jpg)

## Did each change stay on the correct side?

[Controlled prompts](focus.json) · [Per-crop measurements](binding.json) · [Follow-up comparison](comparison.json)

Each of 24 blocks combines two new nouns and two colors with one familiar gray object. The prompt requests the new noun on the left. The selected new noun and its gray neighbor never appear together under their normalized word forms in a single COCO training caption. This does not exclude visual co-occurrence. Each crop is ranked against the same 54 names. The Both column requires the intended object to rank first on each side. The color test requires a change in mean red minus blue greater than eight on the left. Local edits require at least 3% of left pixels and less than 1% of right pixels to change by more than 12 in any channel. The noun test uses the red member of each pair. Grounded color requires correct recognition on both sides before and after recoloring, the expected color change and less than 1% right-side spill.

| Method | Left /192 | Right /192 | Both /192 | Local color /96 | Local noun /48 | Expected color /96 | Grounded color /96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pivot | 0 | 88 | 0 | 0 | 0 | 12 | 0 |
| Blind | 36 | 117 | 27 | 32 | 10 | 45 | 10 |
| Named | 63 | 150 | 49 | 82 | 48 | 93 | 15 |
| Shuffled | 2 | 150 | 2 | 84 | 48 | 95 | 0 |
| Graft | 63 | 150 | 49 | 82 | 48 | 93 | 15 |
| SANA-Sprint | 112 | 167 | 96 | 0 | 0 | 95 | 0 |

Named versus Pivot for recognition on both sides was 25.5 points (95% interval 17.7 to 33.3). The test is intentionally narrow. The old renderer can fail simply by drawing a single subject in the center. Image changes under separate text prompts measure consistency at a fixed seed. SANA-Sprint received text alone. Its zero on the strict pixel-locality test reflects full-image resampling. It scored 95/96 on the expected color direction. This protocol cannot measure its performance as an image editor.

### A failed check and a separate fix

In case 0, changing “red denim” to “blue denim” also changed the gray chair's photo sources. The earlier selector used all color words to choose the appearance of every object. The original Named results include those failures. [Local](slot.py) masks other colors for this selection step. On the same 96 swaps, changes to the neighboring program dropped from 12 to 0. At least 1% of right-hand pixels changed in 12 versus 0 cases. Correct recognition on both sides changed from 49 to 46 out of 192. This is an exploratory follow-up. It has no independent replication.

## Broad image quality, variation and cost

| Method | Aesthetic | Alignment | All target classes /86 | Seed distance | Unique PNGs | Nearest photo, median / p95 |
|---|---:|---:|---:|---:|---:|---:|
| Pivot | 5.436 | 0.226 | 78 | 0.150 | 192 | 0.725 / 0.793 |
| Blind | 5.252 | 0.229 | 74 | 0.133 | 192 | 0.709 / 0.786 |
| Named | 5.323 | 0.234 | 75 | 0.142 | 192 | 0.714 / 0.791 |
| Shuffled | 5.317 | 0.217 | 73 | 0.138 | 192 | 0.715 / 0.793 |
| Graft | 5.197 | 0.232 | 74 | 0.135 | 192 | 0.707 / 0.785 |
| SANA-Sprint | 6.569 | 0.318 | 84 | 0.090 | 192 | 0.755 / 0.855 |

The aesthetic head, alignment, crop classification, seed distance and nearest-photo comparisons share an encoder. They are correlated proxies. The separate Faster R-CNN check covers only familiar COCO categories on 43 eligible broad prompts. It cannot evaluate the new vocabulary or spatial placement. More variation can mean loss of subject identity. The nearest-photo statistic covers 3,027 deduplicated training photographs in our appearance bank. It cannot establish originality. Every new region is synthesized from two source segments and the reference training set is unknown. No human ratings have been collected.

| Method | Median / p95 ms | Peak host GB | CUDA GB | Estimated cost per 1,000 |
|---|---:|---:|---:|---:|
| Pivot | 214 / 263 | 0.212 | 0.000 | $0.014 |
| Blind | 254 / 335 | 0.218 | 0.000 | $0.017 |
| Named | 238 / 341 | 0.219 | 0.000 | $0.016 |
| Shuffled | 241 / 345 | 0.220 | 0.000 | $0.016 |
| Graft | 263 / 355 | 0.217 | 0.000 | $0.018 |
| SANA-Sprint | 934 / 947 | 6.711 | 10.920 | $0.062 |

All arms ran on one AMD EPYC 7443 host with an RTX 2000 Ada Generation 16 GB at $0.24/hour. Our methods used CPU only. The reference used one BF16 step and batch size one. Times include PNG export. Some CPU jobs ran concurrently with each other and the GPU reference. Per-thousand estimates extrapolate the median at the host rate and exclude fitting, loading, idle time and evaluation. CPU methods do not require the GPU rental.

[Reproduction, intervals and blind review](reproduce.md) · [Nearest training photos](neighbors.json) · [Detector outputs](fresh_boxes.json)

## Credits

[LVIS](https://www.lvisdataset.org/) by Gupta, Dollár and Girshick and [COCO](https://cocodataset.org/) supply annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [New sources](extra_sources.json), [earlier objects](../motif/sources.json) and [wardrobe](../stencil/wardrobe.json) record photographers, original URLs and BY or BY-SA 2.0 terms. The adaptations are shared under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Images were cropped, masked, registered, mixed, recolored and composited. Keep credits with exports. [PartiPrompts](https://github.com/google-research/parti) · [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers).
