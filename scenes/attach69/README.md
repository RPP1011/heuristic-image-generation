# Attach · Moving a prop between the head, hand and ground

**The action became easier to distinguish, but general image generation barely changed.** A fixed placement rule assigned 44 of 48 image pairs to the correct actions. Learning the contact parameters gave 42, compared with 33 for Vista and 46 for SANA-Sprint. The same learned method matched only 69 of 192 broad images to the right caption. Sprint matched 186.

[Try it locally](#try-the-generator) · [Full-size examples](examples.zip?raw=true) · [Reproduction guide](REPRODUCE.md) · [Scores](results.json) · [Raw logs](logs.zip?raw=true)

![Two examples of wearing versus holding and two examples of holding versus standing beside, across five methods](focus.jpg)

Open the [action gallery](focus.zip?raw=true) by extracting the archive and opening `viewer.html`. Select **Swap action** to keep the seed and change the verb. **Layout** shows the head, wrist and object bounds. The [broad gallery](fresh.zip?raw=true) and [pair gallery](natural.zip?raw=true) cover all the natural-language prompts. Each gallery contains offline previews for two seeds and all five methods.

## What changed when the verb changed?

The 24 constructed contrasts use two seeds each. Neutral, Anchor and Attach share a canonical prompt within each pair. Checks verified identical actor plans, scenery decisions and pre-placement object pixels. Vista and Sprint receive both sentences independently and can vary the entire scene.

| Method | Wear vs hold /24 | Hold vs beside /24 | Total /48 | Both independently correct /48 | Correct noun /96 |
|---|---:|---:|---:|---:|---:|
| Vista | 20 | 13 | 33 | 14 | 29 |
| Neutral | 12 | 12 | 24 | 0 | 22 |
| Anchor | 22 | 22 | 44 | 16 | 25 |
| Attach | 24 | 18 | 42 | 16 | 28 |
| SANA-Sprint | 24 | 22 | 46 | 22 | 78 |

The assignment score tests whether OpenCLIP gives the correct pairing a higher total similarity than the swapped pairing. Neutral produced identical images, so every tie gets half credit. One image can carry a pair. Requiring both images to independently favor the right sentence drops Attach to 16/48. The noun test asks which of 21 object names best describes the whole image.

Compared with Vista, Attach gained 18.8 percentage points on assignment (95% paired bootstrap interval +4.2 to +33.3). Against Anchor the difference was −4.2 points (−14.6 to +6.3). The learned parameters improved physical placement in the drawing, but the fixed rule remains competitive.

- **Contact.** The nearest solid prop pixel was within two pixels of the wrist in 48/48 holding scenes for Attach, 45/48 for Anchor and 0/48 for Neutral. The median visible fraction of the held prop was 87.8% for Attach and 79.7% for Anchor. The median action swap changed 1.50% of the final pixels for Attach. The wrist test measures geometry alone. [Mask audit](contact_results.json)
- **Framing.** On the same Attach images, noun recognition rose from 28/96 at full frame to 40/96 in a tight crop. Wearables went from 7 to 18, other props from 21 to 22. Cropping recovered 21 cases and lost nine. The estimated gain of 12.5 points had a 95% interval from 0 to 25. This exploratory test uses the program's object location. No crop entered the main comparison. [Framing results](framing.json)
- **Scene recognition.** On the 48 images with COCO-labeled props, Faster R-CNN detected both person and object in 6 Attach images and 44 Sprint images. Across all 96 it detected a person in 17 Attach images and all 96 Sprint images. The drawings are highly stylized and these models can miss recognizable illustrations.

## Natural-language evaluation at 1024 × 1024

There were 144 new natural-language prompts and 48 controlled prompts, with two seeds and five methods for 1,920 images. All methods used the same prompt strings and seed integers. OpenCLIP ranked the requested caption among 96 broad captions or 48 pair captions. The two detection columns require all named evaluation targets. Close placement additionally requires the detected boxes to approximate the relative positions and size ratio in the source photograph.

| Method | Broad rank 1 /192 | Pairs rank 1 /96 | Broad detected /84 | Pairs detected /96 | Close placement /96 |
|---|---:|---:|---:|---:|---:|
| Vista | 69 | 45 | 43 | 33 | 4 |
| Neutral | 69 | 46 | 43 | 34 | 4 |
| Anchor | 69 | 45 | 43 | 33 | 5 |
| Attach | 69 | 47 | 43 | 34 | 6 |
| SANA-Sprint | 186 | 91 | 82 | 87 | 39 |

Only one broad prompt activated the new operation, a woman holding a tennis racquet. Five pair prompts activated it. The gain of two matches on pairs has a paired interval of 0 to +5.2 percentage points. In the broad sample, Attach matched 32/96 PartiPrompts images and 37/96 COCO images. It produced 32 scenes with no foreground. Sprint matched 95/96 and 91/96 respectively.

**Where the drawings fail.** On the 180 images eligible for detection across the two natural-language sets, 176 plans included every target class. In 99 of those 176 images at least one target went undetected. Among the 77 with every target detected, 38 still missed the correct caption. This suggests testing how well the renderer preserves object identity at scene scale and how clearly it expresses the rest of the caption. The sample favors explicitly named COCO objects and says little about unfamiliar vocabulary. [Per-image breakdown](diagnosis.json)

![Every twelfth broad prompt, seed A](fresh.jpg)

## Quality, diversity, novelty and cost

| Method | Broad alignment | Aesthetic proxy | Seed distance | Median / p95 ms | Host RSS | GPU allocated | USD / 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vista | 0.2370 | 5.225 | 0.1015 | 255 / 302 | 0.37 GB | 0 | 0.0168 |
| Attach | 0.2371 | 5.220 | 0.1018 | 255 / 314 | 0.37 GB | 0 | 0.0169 |
| SANA-Sprint | 0.3138 | 6.516 | 0.0907 | 939 / 963 | 6.69 GB | 10.92 GB | 0.0635 |

The timing sample covers 24 matched single-image requests on one RTX 2000 Ada and EPYC 7443P host at $0.24/hour. It includes PNG output and excludes model loading. Costs extrapolate mean wall time at that rate. The CPU run had a warmup, the Sprint sample includes its first broad request and other host work overlapped. Hardware and batching can change the outcome. [Timing and placement](compare.json)

The aesthetic score uses a LAION predictor. Seed distance is one minus image embedding cosine similarity. Higher distance can indicate inconsistency. All 384 Attach PNGs and all 384 Sprint PNGs were unique. At 32 × 32 resolution there were 50 nearby Attach pairs and zero Sprint pairs. Many differences in the controlled pairs are deliberately local. This test cannot rule out similarity to training examples. We reuse traced source material, and there is no blinded human quality assessment. **These results fall well short of Sprint parity.** [Duplicate check](repeat.json)

## Try the generator

Extract [kit.zip](kit.zip?raw=true) into an empty directory. It includes the renderer and six self-contained example programs. With Python 3.10, run these commands inside that directory.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --out worn.png
python draw.py --replay focus-00.json --relation hand --out held.png
python draw.py --replay focus-24.json --relation beside --out placed.png
```

The input to the first two examples is “A woman wearing a red hat outside.” Moving the hat to the hand reproduces the PNG generated from “A woman holding a red hat outside.” The saved program preserves the original text, requested action and current relation separately. Try editing the shirt with `--layer 0 --tone blue` or moving a joint with `--tip wrist0 440 380`. An attached prop follows edits to its chosen wrist. Compare with [the original PNGs and programs](examples.zip?raw=true).

For new prompts add the compressed [fields](../vista65/fields.zip?raw=true), [poses](../gesture64/poses.zip?raw=true), [vectors](../relief60/vectors.zip?raw=true), [strokes](../relief60/strokes.zip?raw=true) and [parts](../parts61/parts.zip?raw=true) archives beside the scripts. From the repository checkout you can instead run `source env.sh` in `scenes/attach69`.

```bash
python draw.py "A woman holding a red hat outside." --seed 27 --out scene.png
python draw.py --group focus --case 24 --method anchor --out fixed.png
python draw.py --group focus --case 24 --method attach --out learned.png
```

## How the operation works

[Vista](../vista65/README.md) supplies the original language parser, scenery, articulated people and object renderer. The new planner handles a person followed by one prop with a supported verb between them. It rewrites the verb to “with” while planning, samples an upright skeleton and extends one arm with inverse kinematics. This keeps the pose independent of which action is requested. Unsupported prompts return to Vista. That fallback also applies when “wearing” would attach an implausible category to the head.

- **Neutral** ignores the requested action after parsing and leaves the object at the same fixed point in both scenes.
- **Anchor** uses a constant size of 0.68 torso lengths. It centers the prop on the wrist, places it above the head or rests it on the ground beside the actor.
- **Attach** uses category-specific sizes and contact points. It seats headwear near the hairline or snaps the nearest solid pixel to the wrist and draws the arm in front. The model stores quartiles, sample counts and source image counts for each category and landmark combination.

The [fit](fit.py) used COCO train keypoints and COCO and LVIS train polygons. Across 39,420 eligible images it retained 106,716 proximity observations in 618 groups. A nearby landmark is weak evidence for contact. The verbs, body constraints and attachment operations are hand-written. Training estimates parameters for those operations. No neural model selects or draws the CPU images.

COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations of traced artwork retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. Keep each program with its PNG for attribution. The example programs and offline galleries include source credits. SANA-Sprint supplied the separate reference images.
