# Grip · Where should an object touch?

**Grip doubled the number of images with detectable contact, from 13 to 26 out of 96.** SANA-Sprint reached 53 on the same prompts. The improvement did little for general prompt matching. On the broad test, Grip retrieved 66 of 192 captions versus 68 for the original planner and 185 for Sprint.

The non-neural generator learns how a prop relates to a wrist, ankle or hip midpoint from COCO captions and instance annotations. This experiment uses [Alloy's photographic surfaces](../alloy71/README.md) to keep the actor, objects and background fixed while testing placement. It retains recognizable source imagery. [Tessera](../tessera72/README.md) remains the alternative that can draw without loading individual photographs.

## Try the generator

[Download the offline editor](studio.html?raw=true) and open the saved HTML in a browser. Click the joint markers to change the attachment. Six scenes include the original layout, model choice and five landmark edits. Each preview gives the command for a full-size render.

![Offline editor showing the wrist and hip markers for a boy holding a teddy bear](studio.png)

Extract [kit.zip](kit.zip?raw=true) and run the following commands inside the folder. The programs include their own sources and replay offline. [examples.zip](examples.zip?raw=true) includes the original PNGs and JSON programs.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-02.json --out bear.png
python draw.py --replay natural-02.json --attach hand --side 1 --out swap.png
python draw.py --replay natural-24.json --attach none --out original.png
python draw.py --replay natural-24.json --attach foot --reframe --out ride.png
```

To generate **new prompts**, start in `scenes/grip73` in this checkout with sibling experiments present. The scripts assemble the compressed banks locally.

```bash
source env.sh
bash archives.sh
python draw.py "A woman holding a tennis racket" --seed 27 --out racket.png
python draw.py --case 24 --method transfer --out surf.png
python draw.py --case 24 --method grip --out surf_named.png
```

Grip is the default. Use `--attach hand`, `--attach foot` or `--attach seat` to force an interaction. For scenes with multiple layers, use zero-based `--actor` and `--prop` indices. The `--offset` parameter moves the target horizontally in fractions of the prop width. The model projects it onto an occupied pixel. Moving a prop onto a wrist does not bend the fingers around it or solve its physical support.

## Contact and recognition

The primary comparison covers 144 new prompts, two seeds and seven methods at 1024 × 1024. The 48 contact prompts are natural COCO validation captions selected using the associated annotations. The reference photograph determines the expected landmark. The caption can admit other arrangements. There are 24 hand, 20 ankle and four hip cases. Sports dominate the sample, with 11 tennis-racket prompts alone.

| Method | Program touch | Both found by pose and mask models | Expected contact in pixels | Caption top 1 | Both found with matching layout |
|---|---:|---:|---:|---:|---:|
| Joint · original layout | 11 | 45 | 13 | 18 | 4 |
| Wrist · always use a hand when active | 27 | 36 | 15 | 22 | 5 |
| Opposite · swap hand and lower-body roles | 15 | 39 | 6 | 22 | 4 |
| Transfer · exclude the object category | 39 | 41 | 21 | 18 | 7 |
| Grip · include category statistics | 57 | 40 | 26 | 22 | 10 |
| Framed · Grip with size and framing changes | 55 | 39 | 22 | 15 | 7 |
| SANA-Sprint 1.6B · one step | — | 88 | 53 | 65 | 35 |

All counts are out of 96. Missing detections count as failures. Program touch requires a solid object pixel within two pixels of the correct type of joint. Only 74 cases had exactly one matching object layer and one actor. The exact name check can miss specific labels such as “soccer ball” for “sports ball.”

The independent pixel test requires a detected pose and target mask, with the correct landmark within 0.29 torso lengths of the mask. It can be run on Sprint and on our CPU images. The last column uses a separate object detector and compares relative positions and size against the annotated photograph. Models trained on photos can miss drawn subjects. All scores are automated proxies.

- **Transfer across categories.** The contact predictor excluded training images annotated with the object category under consideration. Given the named target, it predicted the reference role on 29 of 48 captions versus 33 for Grip. The earlier pose, layout and drawing libraries retained their normal category knowledge. In scenes with competing props each candidate uses its own exclusion.
- **Program versus visible result.** Of Grip's 57 exact program touches, the external models found both subjects in 27 and the expected proximity in 20. Six other images passed the external test. Grip gained 13.5 percentage points over Joint on external proximity (exploratory 95% paired interval +4.2 to +24.0). For Transfer the corresponding change was +8.3 points (−2.1 to +19.8).
- **Limits of caption retrieval.** Grip and Opposite each retrieved 22 captions although external proximity was 26 versus 6. Grip's gain over Joint in retrieval was 4.2 points (−1.0 to +9.4). A caption match alone is weak evidence of a specific interaction.
- **Visibility follow-up.** After inspecting the primary comparison, we tried alternate limbs and contact sites at fixed scale. On the 86 active contact images, the estimated fraction of the prop overlapping another layer dropped from 19.6% to 7.9%. External contact dropped from 26 to 24 and caption matches from 22 to 17, with intervals including zero. The [follow-up](trade.json) stays separate from the primary results.

Open [natural.zip](natural.zip?raw=true) or [fresh.zip](fresh.zip?raw=true) and extract `viewer.html` to compare every primary output at reduced resolution, with both seeds, layer overlays, evidence and credits. The [contact sheet](natural.jpg) and [broad sheet](fresh.jpg) show evenly spaced prompts.

## General generation and cost

The broad set combines 48 PartiPrompts with 48 further COCO validation captions. Top 1 compares each image with all 96 captions. Grip changed just 20 broad images because most prompts lacked an applicable interaction.

| Method | Broad top 1 /192 | All target categories /76 | Aesthetic proxy | Seed distance | Median / p95 ms | Estimated USD / 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 68 | 48 | 5.257 | 0.122 | 413 / 646 | 0.0304 |
| Transfer | 68 | 47 | 5.230 | 0.122 | 483 / 758 | 0.0361 |
| Grip | 66 | 47 | 5.238 | 0.123 | 419 / 648 | 0.0303 |
| SANA-Sprint | 185 | 74 | 6.446 | 0.086 | 493 / 505 | 0.0382 |

Each primary method produced 288 distinct PNG hashes. At 32-pixel resolution Grip had four near-duplicate pairs and Sprint had none. Greater seed variation can reflect drift from a prompt. On 440 prop occurrences the nearest training region was one of the two sources in 355 cases. Among the five closest regions, a source appeared in 392 cases. Novelty against Sprint's training set is unknown.

The 24 matched timing cases used one Xeon Gold 6342 host with a 7.65 CPU quota, 50 GB RAM quota and RTX A5000 24 GiB. Grip used 389 MiB peak host RSS and no GPU. Sprint reached 6.06 GiB RSS and 10.17 GiB allocated GPU memory. Estimated costs apply $0.27 per host-hour to mean elapsed time, excluding initialization, storage, idle time and evaluation. Host load and warmup differences limit precision. Neural models were used only for the reference and scoring.

See [reproduction instructions](REPRODUCE.md), [primary scores](results.json), [timing and geometry](compare.json), [program contacts](contact_summary.json), [external checks](external.json), [source audit](reuse.json), [duplicates](repeat.json), [primary logs](logs.zip?raw=true) and [follow-up logs](balanced.zip?raw=true).

Keep each image with its attribution and replay JSON. COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted artwork retains [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. Reference images come from SANA-Sprint.
