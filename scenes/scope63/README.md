# Scope · Experiment 63

**Giving each object its own phrase made color edits much more reliable. A learned placement rule helped distinguish actions from proximity, but still produced implausible scenes.** On a second set of new object pairs, our best paired result was 23/32 against 29/32 for SANA-Sprint. The broader quality and adherence gaps remain large.

[Portable kit](kit.zip) · [Full-resolution examples with programs](examples.zip) · [Second challenge viewer](confirm.zip) · [Reproduction guide](reproduce.md)

![First seed from every fourth pair of the follow-up, both prompts in each pair](confirm.jpg)

The rows above alternate interaction and proximity. The last column is a new one-step SANA-Sprint render. The other columns use the same non-neural drawing archive and renderer. Every viewer contains both seeds and all trials in its set. Unzip it and open the HTML file offline.

## What changed

1. **Guided** runs the [previous planner](../stream62/README.md). Each object scores training captions against the entire prompt.
2. **Scoped** restricts the caption vote to a local noun phrase and a possible following verb. It keeps the original prompt-wide view prior.
3. **Bound** also restricts the view prior and keeps color out of drawing selection. Color becomes an independent paint instruction. It handles repeated colored objects and distinguishes orange as a color before a recognized head noun. The [parser](scope.py) uses supplied names and rules. It is not a general language model.
4. **Link** keeps Bound's chosen drawings. It applies a position and size operation learned from 66,466 observations in COCO training images. The operation takes two objects, a relation and a placement strength. Strength zero restores Bound. Full strength uses the learned displacement and scale. It has no joint model of hands, poses, seats or physical support.
5. **Space** adds a visibility rule after Link. It moves objects apart when too much of the rear object disappears or when a proximity phrase calls for clearance. This follow-up was designed after inspecting the first challenge. Only the second challenge tested it prospectively.

The [fitter](links.py) associates adjacent named classes with annotated boxes. It learns the median absolute horizontal displacement, signed vertical displacement and log size ratio. A class-pair estimate shrinks toward its relation family, with weight n / (n + 24). For example, the training set contributed 798 rider and motorcycle observations. The estimated offset is 0.077 horizontally and 0.187 down, relative to the larger object's extent. The motorcycle is about 1.11 times as large as the rider. This places a rider close to the motorcycle even when the selected drawing depicts only a torso.

## Local edits

On the [previous 96 color edits](focus.zip), we asked for a red object to become blue while keeping a gray object to its right fixed. Each test uses the same seed and regenerates the plan from text. The table separates choosing the same drawing pair from preserving the actual pixels.

| Method | Right drawing pair changed | Right half pixel-identical | Successful local edit | Both objects recognized /192 |
|---|---:|---:|---:|---:|
| Guided | 42 | 53 | 52 | 32 |
| Scoped | 4 | 88 | 90 | 32 |
| Bound | 0 | 92 | 94 | 32 |
| Link | 0 | 92 | 94 | 32 |

Successful edits rose by 43.8 percentage points from Guided to Bound, with a paired 95% bootstrap interval of +31.3 to +56.3. This test requires the left side to change color and tolerates a small change on the right. It does not require the objects to look correct. On the 16 new tint edits, Bound passed all 16, compared with 9 for Guided. Sprint changed the surrounding scene on all 16. Regenerating from text is a different task from editing a stored program.

## Relationships and visibility

The [first challenge](contrast.zip) contains 32 pairs of prompts and two seeds. Eight pairs each change color, direction, action or support. Link brought projected masks within four pixels in 31/32 interaction cases, but also in 31/32 proximity cases. It obscured more than half of the rear drawing in 10 interactions. [Space](space.py) kept contact in 31/32 interaction images and zero proximity images. It removed all ten severe occlusions. Those are measurements on the examples that motivated the rule.

The [second challenge](confirm.json) has 16 different prompt pairs, two seeds and no color or direction cases. For each pair, OpenCLIP compares the total similarity for the requested assignment of captions to images with the swapped assignment. A tie earns half a point. The separate retrieval metric asks which of all 32 captions best matches a single image.

| Method | Actions /16 | Support /16 | Total /32 | Ties | Retrieval /64 | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guided | 6 | 12 | 18 | 6 | 21 | 5.06 | 0.173 |
| Scoped | 7.5 | 9 | 16.5 | 11 | 22 | 5.11 | 0.168 |
| Bound | 7 | 9 | 16 | 12 | 21 | 5.09 | 0.169 |
| Link | 9 | 11 | 20 | 0 | 28 | 5.19 | 0.147 |
| Space | 12 | 11 | 23 | 0 | 27 | 5.17 | 0.158 |
| SANA-Sprint | 14 | 15 | 29 | 0 | 49 | 6.69 | 0.088 |

Space improved paired accuracy by 21.9 points over Bound, with a 95% interval of +7.8 to +34.4. The incremental gain over Link was 9.4 points with an interval of −9.4 to +25.0. The study does not isolate a reliable advantage for the spacing rule alone. The generator can turn two objects into overlapping cutouts and earn credit without actually depicting the action. Read the [per-image scores](confirm_scores.json) and [paired estimates](confirm_results.json) alongside the images.

## Broader prompts

On the [96 development prompts](fresh.zip) reused from the previous experiment, Guided retrieved 70/192 captions, Scoped 69, Bound 71 and Link 76. Link used its learned operation on only 28 images. The gain over Guided was 3.1 percentage points with a 95% interval of −1.6 to +7.8. Detection of all eligible classes fell from 42/78 to 39/78. The [previous Sprint run](../stream62/results.json) retrieved 185/192. The 384 Guided renders on the two older sets reproduced the previous hashes. We reran Sprint only on the two new challenges.

The largest limitations are the small drawing vocabulary, missing body articulation and incorrect interpretation of relations. The broad plan for a pizza cut in half on a plate matched “in” to containment. A person holding a bat can select a drawing that already includes a bat and add a second, floating one. Scope learns placement statistics from existing labels. It has no mechanism to learn a hand contact point or a grip.

All 64 Space images in the second challenge were byte-distinct. They used just 56 distinct appearance drawings across 128 layers. Distinct outputs and higher seed distance do not establish novelty. This run has no new whole-corpus similarity study or human quality ratings. The [previous study](../stream62/README.md) reports nearest-photo measurements on its own outputs.

## Run and inspect

Unzip [kit.zip](kit.zip) in an empty directory and use Python 3.10. The examples contain everything needed for replay.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay contrast-32.json --mix 0 --out separate.png
python draw.py --replay contrast-32.json --mix 0.5 --out halfway.png
python draw.py --replay contrast-32.json --mix 1 --out learned.png
python draw.py --replay contrast-00.json --layer 0 --tone blue --out blue.png
```

To plan new prompts, place [vectors.zip](../relief60/vectors.zip), [strokes.zip](../relief60/strokes.zip) and [parts.zip](../parts61/parts.zip) beside the scripts, still compressed.

```bash
python draw.py "A cat on a couch" --seed 815 --out cat.png
python draw.py --method space --group contrast --case 33 --out beside.png
python draw.py --method bound --group fresh --case 37 --out cats.png
```

The [command line](draw.py) saves the program, credits, drawing IDs, matched words and placement parameters next to the PNG. For arbitrary text the default is Space with a small post-run correction. A count inserted for repeated color phrases had accidentally voted for a person on “a red circle” and “a yellow sticky note.” The live path uses a numeric count to avoid that vote and warns on missing explicit objects. Neither object can be drawn by this correction. Explicit benchmark methods and case replay keep the measured behavior. Cases default to Link.

## Cost and provenance

The new head-to-head runs shared a host with an AMD EPYC 7502, eight allocated vCPUs, 31 GB of RAM and an RTX 2000 Ada. On the second challenge Space took 328 ms median and 365 ms p95 on CPU, with 153 MB peak RSS. Sprint took 945 and 955 ms respectively with 6.53 GB process RSS and 10.92 GB peak GPU allocation. Planning and PNG output are included. Loading and fitting are excluded. CPU variants ran concurrently with each other and part of the reference run. These are observed batch-one latencies under contention, with a large quality difference. The complete rental lasted about 20½ minutes at $0.24 per hour, roughly $0.08 before additional charges.

[Base](../motif/sources.json) and [additional](../graft58/extra_sources.json) photo manifests list authors, original URLs and CC BY or CC BY-SA 2.0 terms. The editable illustrations are traced, deformed and composited adaptations under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). COCO and LVIS annotations are CC BY 4.0. Preserve the embedded credits when sharing renders.
