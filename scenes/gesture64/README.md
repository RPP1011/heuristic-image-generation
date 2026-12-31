# Gesture · Experiment 64

**A pose chosen from the caption made interactions easier to recognize. Moving a wrist or ankle closer to a prop did not improve caption retrieval.** The difference between the pose model and a standing control was clear on the interaction set. On the broad set they tied, far behind SANA-Sprint.

[Portable renderer](kit.zip) · [Five full-resolution examples and programs](examples.zip) · [Interaction gallery](natural.zip) · [Broad gallery](fresh.zip) · [Reproduction guide](reproduce.md) · [Measurements](results.json)

![Every sixth interaction prompt at the first seed, with all seven heuristic methods and Sprint](natural.jpg)

The offline galleries cover all 2,304 measured renders at reduced resolution. Unzip a gallery and open its HTML file. Toggle **Joints** to see the actual control points and the contact target over the image. The dots are drawing instructions. A separate Keypoint R-CNN evaluation checks what a detector can recover from the finished pixels.

## New comparison

We sampled 96 previously unused broad prompts and 48 natural interaction captions, with two seeds each. The broad set is split evenly between PartiPrompts and COCO validation. The interaction subset requires a named person, an action cue and a named object present in the validation annotations. We rendered every method at 1024 × 1024. Sprint ran on the same host with the same prompts and integer seeds. The heuristic paths use no neural encoder, model selection score or generated reference.

| Method | Interaction retrieval /96 | Person /96 | Props /96 | All /96 | Broad retrieval /192 | Broad aesthetic proxy | Broad seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Space | 37 | 81 | 47 | 38 | 59 | 5.34 | 0.109 |
| Idle | 37 | 66 | 43 | 30 | 64 | 5.39 | 0.099 |
| Gesture | 47 | 61 | 44 | 29 | 64 | 5.39 | 0.101 |
| Joint | 45 | 50 | 46 | 28 | 65 | 5.40 | 0.101 |
| Reach | 44 | 52 | 47 | 30 | 65 | 5.40 | 0.101 |
| Bundle | 39 | 30 | 39 | 13 | 65 | 5.40 | 0.101 |
| Aspect | 41 | 35 | 41 | 14 | 67 | 5.40 | 0.101 |
| SANA-Sprint | 91 | 96 | 88 | 88 | 184 | 6.58 | 0.095 |

Retrieval counts images where OpenCLIP ranked the requested text first among all 48 or 96 captions within the set. Person, Props and All use Faster R-CNN at confidence 0.5. They count the person category, every eligible named prop category, or both. The detector can miss illustrated objects. It checks neither pose nor the action itself. The aesthetic and diversity measures are also proxies. There were no human preference ratings.

* **Pose selection.** Gesture versus Idle improved interaction retrieval by 10.4 percentage points. The paired 95% bootstrap interval was +4.2 to +16.7. Against the earlier Space baseline the same point estimate had a wider interval of −1.0 to +21.9. Gesture made the figure less detectable than Space, with 61 versus 81 person detections.
* **Physical contact.** Reach adjusted 41 endpoints. The median distance to the target pixel fell from 18.3 px to zero. Some targets lay outside the reachable arc. At the 95th percentile the residual was 43.7 px. The joint solver preserves the projected upper and lower segment lengths. Hitting a pixel does not establish a plausible grip.
* **Independent pose recovery.** Keypoint R-CNN found a person in 70/96 Gesture images and 96/96 Sprint images. On the 90 Gesture renders containing one articulated person, it recovered 718/1,170 projected landmarks within 0.35 torso lengths. Idle reached 829/1,170. The test allows a whole-body left/right swap and counts missing detections as misses.
* **Coverage.** Gesture changed only 30/192 broad renders. It retrieved 24/96 PartiPrompts images and 40/96 COCO images. Sprint retrieved 92/96 on each. Gesture versus Space increased broad retrieval by 2.6 points, with an interval from −0.5 to +6.3. These data do not establish a broad improvement.
* **Caption overlap.** The evaluation and pose-training image IDs are disjoint. Closely related sentences still occur. Excluding prompts with at least 0.8 Jaccard overlap in normalized words with any one pose-training caption left 80 interaction renders. Gesture retrieved 41, Idle and Space each retrieved 32, and Sprint retrieved 76. This [sensitivity analysis](overlap.json) was added after seeing a close skateboard caption.

![Every twelfth broad prompt at the first seed](fresh.jpg)

## What the renderer learns

[fit.py](fit.py) extracts 19,004 complete 13-joint skeletons from COCO training annotations, centers each at the pelvis and normalizes by torso length. It indexes caption terms, records 33,072 nearby object observations and stores each object's approximate center, size and nearest candidate body point. It never reads the training photographs. The existing prop renderer still depends on outlines, colors and strokes derived from credited photographs.

[gesture.py](gesture.py) selects two annotated poses by caption agreement, object availability, joint visibility, a seeded perturbation and geometric compatibility. It blends normalized coordinates and excludes the scene's drawing source images. [actor.py](actor.py) draws a clothed figure from tapered limbs, facial features, clothing, shoes and a seeded palette. The body construction and joint constraints are hand-written. Pose statistics, word weights and prop offsets come from data. This is exemplar-based composition with supervised annotations.

| Method | Change |
|---|---|
| Space | Keep [experiment 63](../scope63/README.md)'s planner and illustrated cutouts |
| Idle | Replace explicit people with a procedural figure selected for an upright pose |
| Gesture | Select the pose from the actual text and an eligible prop while keeping the planned slots |
| Joint | For an eligible two-layer plan, also place the prop relative to the pose |
| Reach | Bend an arm or leg toward the closest occupied prop pixel when sufficiently close |
| Bundle | Group a person and a prop in a larger scene, arrange the other objects separately and optionally rotate the prop a quarter turn |
| Aspect | Keep the group but penalize candidate drawings whose aspect ratio differs from the training box, without rotating the prop |

Bundle and Aspect are exploratory follow-ups. Bundle put a rider on the horse in interaction case 12, but rotated a motorcycle onto its end in case 41. Aspect removed that rotation. Neither rule reliably determines the right viewpoint. Gesture is the CLI default because it had the highest interaction retrieval and retains the simple scene layout. This choice was made after seeing the data.

## Novelty and limitations

All methods produced 192 distinct broad PNGs and 96 distinct interaction PNGs each. The 100 Gesture figures in the interaction set used 153 distinct pose sources. In 99 cases the nearest training skeleton was one of the two selected sources. The median normalized RMS distance to the closest skeleton was just 0.065 torso lengths. The generator can edit these poses but still closely follows examples. The [pose audit](audit.json) cannot establish visual originality or compare memorization against Sprint's unknown training corpus.

The biggest problems are still missing subjects, scene structure, and viewpoint. Only 15 broad prompts reached the pose code. A narrow solver cannot recover a subject that never gets into the plan. A useful next comparison should measure which nouns, attributes and relationships survive planning on a new broad sample before investing in a more detailed renderer.

## Try it

Unzip [kit.zip](kit.zip) and run these commands in that directory. The embedded programs do not need the large archives for replay.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-04.json --out board.png
python draw.py --replay natural-04.json --tip wrist0 370 235 --out hand.png
python draw.py --replay natural-04.json --layer 0 --tone teal --out shirt.png
```

For new prompts add [poses.zip](poses.zip), [vectors.zip](../relief60/vectors.zip), [strokes.zip](../relief60/strokes.zip) and [parts.zip](../parts61/parts.zip) to the kit, all still compressed.

```bash
python draw.py "A woman riding a horse" --method gesture --seed 37 --out rider.png
python draw.py --case 12 --method bundle --out group.png
python draw.py --group fresh --case 59 --method reach --out surf.png
```

Each PNG gets a JSON program with credits. A selected figure accepts wrist0, wrist1, ankle0 or ankle1 in image pixel coordinates. A target outside the two-segment reach is clamped. Programs with an automatic constraint also accept `--contact` from 0 to 1. A manual endpoint edit clears that constraint.

## Runtime and sources

The same RunPod host had an Intel Xeon Gold 6342, nine allocated vCPUs, 50 GB RAM and one RTX A5000. Broad Gesture took 241 ms median and 297 ms p95 on CPU with 331 MB peak process RSS. One-step BF16 Sprint took 499 ms median and 510 ms p95 with 6.56 GB peak process RSS and 10.92 GB peak GPU allocation. Timings include planning, PNG encoding and output and exclude initial loading, archive fitting and evaluation. CPU processes ran concurrently, with different host load for Sprint and the later Aspect run. This is a comparison of observed latencies with substantially different image quality. The rental ran for about 18 minutes at $0.27 per hour, roughly $0.08 before additional charges.

COCO and LVIS annotations are CC BY 4.0. The [base](../motif/sources.json) and [additional](../graft58/extra_sources.json) manifests identify original photographs, links and CC BY or CC BY-SA 2.0 licenses. The adapted illustrations are CC BY-SA 2.0. Keep the credits with shared renders.
