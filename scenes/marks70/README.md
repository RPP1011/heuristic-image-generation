# Marks · Does learned texture make an object recognizable?

**Fitted details helped. Sampling them did not.** With only coarse marks the generator matched 57 of 192 broad images to their captions. Sampling fine marks gave 56. Replaying the fitted fine marks gave 69, close to the earlier renderer's 67. A control with the original photo textures matched 72. SANA-Sprint matched 185.

[Offline surface editor](studio.html?raw=true) · [Python kit](kit.zip?raw=true) · [Full-size examples](examples.zip?raw=true) · [Reproduce](REPRODUCE.md) · [Main scores](results.json) · [Raw logs](logs.zip?raw=true)

[![An editable cat surface beside the 256 learned marks](studio.png)](studio.html?raw=true)

The [previous experiment](../attach69/README.md) often planned the right objects but produced drawings that detectors missed. This test holds the planner fixed. All six CPU methods use identical foreground sources, poses, masks, locations, scenery and seed integers. The renderer changes how each prop is painted inside its outline. A person drawn with the skeletal program stays unchanged. Neither training nor CPU inference uses a neural model. The reference and evaluators run separately.

## What the generator learns

The fitter finds small recurring patterns of light and dark in 124,571 tiles from 3,585 attributed regions across 820 categories. Each of the 256 marks is an 8 × 8 array of signed brightness changes. Learned marks include lines, corners, broad shading gradients and spots. Their IDs carry no semantic label.

Each region gets a 12 × 12 color grid. The fitted program puts a mark and strength at each coarse position, then describes the remaining brightness error with four finer marks. For each coarse mark the model learns four distributions of child marks and strengths, one per quadrant. Sample can replace the fitted children with new draws. The color grid, coarse structure and shapes still come from particular sources. [Fitting code](fit.py) · [Renderer](marks.py) · [Counts](fit_stats.json)

| Method | Surface inside each prop |
|---|---|
| Vista | Six tonal bands and the older fitted strokes |
| Wash | Interpolated 12 × 12 colors |
| Shuffle | Both fitted grids with mark IDs shuffled among active cells at each scale, preserving strengths |
| Sample | Fitted coarse marks and independently sampled children conditioned on parent and quadrant |
| Marks | Fitted coarse and fine marks |
| Photo | The original region texture, subjected to the same deformation, color and lighting operations |

## Held-out comparison at 1024 × 1024

We rendered two seeds per caption for 144 new prompts and seven methods. The primary comparison contains 2,016 images. [Download the broad gallery](fresh.zip?raw=true) or [the pair gallery](natural.zip?raw=true), extract it and open `viewer.html` for offline previews. OpenCLIP ranks each full-image result against the 96 original broad captions or 48 separate pair captions. The detector columns count images where Faster R-CNN recognized every evaluation target. The broad test has annotated targets for 39 COCO prompts. The final column also requires approximately correct spacing and size ratio relative to the original validation photo.

| Method | Parti /96 | COCO /96 | Broad rank 1 /192 | Pair rank 1 /96 | Broad detected /78 | Pair detected /96 | Close pairs /96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vista | 29 | 38 | 67 | 29 | 35 | 25 | 5 |
| Wash | 10 | 25 | 35 | 17 | 17 | 6 | 2 |
| Shuffle | 11 | 21 | 32 | 18 | 25 | 11 | 2 |
| Sample | 24 | 32 | 56 | 28 | 30 | 10 | 2 |
| Marks | 31 | 38 | 69 | 31 | 36 | 27 | 4 |
| Photo | 29 | 43 | 72 | 37 | 60 | 52 | 9 |
| SANA-Sprint | 92 | 93 | 185 | 90 | 77 | 82 | 39 |

![Broad cases at a fixed stride of twelve, first seed](fresh.jpg)

- **Mark placement matters.** Marks beat Shuffle by 37 broad matches. The advantage over Vista was only 1.0 percentage point, with a paired 95% interval of −3.1 to +5.2.
- **Photo textures help recognition more than caption matching.** Against Vista, Photo improved complete broad detection by 32.1 points (20.5 to 44.9), while the broad rank-one gain was 2.6 points (−1.6 to +6.8). The detector can favor natural textures. Photo is a diagnostic that reuses source material.
- **A texture change cannot affect every scene.** The 34 broad outputs with no editable prop matched only two captions for each CPU method. Sprint matched 33. On the other 158 images, Photo matched 70 and Sprint matched 152. Even a recognizable foreground can omit important relationships or scenery. [Subgroup analysis](segments.json)

![Pair cases at a fixed stride of six, first seed](natural.jpg)

## Does the learned relationship between scales help?

We ran 576 more CPU images after seeing the main results. Coarse disables the fine grid. Unbound scrambles the nonzero parent IDs used for sampling while preserving the painted coarse surface, quadrant choices and parent amplitudes. Both use exactly the original prompts, seeds and candidate captions.

| Method | Broad rank 1 /192 | Pair rank 1 /96 | Pair detected /96 |
|---|---:|---:|---:|
| Coarse | 57 | 27 | 12 |
| Unbound | 49 | 26 | 11 |
| Sample | 56 | 28 | 10 |
| Marks | 69 | 31 | 27 |

Conditioning recovered seven broad matches over Unbound, but the paired interval for the gain includes zero (−0.5 to +7.8 percentage points). Against Coarse, Sample changed broad retrieval by −0.5 points (−4.7 to +3.6). Fitted fine marks improved it by 6.3 points (2.1 to 10.9). This provides no clear case for independently sampling these small tiles. [Follow-up scores](controls_summary.json) · [Follow-up logs](controls.zip?raw=true)

## Novelty and quality

None of Sample's 484 fine grids exactly matched its fitted counterpart. Median correlation of fine luminance detail with the source fell from 0.499 for Marks to 0.109 for Sample. Yet a simple 24 × 24 grayscale lookup recovered the donor in **483 of 484 Sample surfaces** from 3,585 candidates. The 484 occurrences used 311 distinct donors. This audit sees the surface before deformation and staging and uses the known outline. It measures residual source identity under favorable alignment. It does not establish that a full scene copies a training photograph. [Source audit](reuse.json) · [Per-surface records](reuse_rows.json)

All 288 outputs per primary method had distinct PNG hashes. Each CPU method had three pairs below the 32-pixel similarity threshold. Sprint had none. A higher distance between two seeds can reflect inconsistent prompt following. [Duplicate analysis](repeat.json)

| Method | Broad alignment | Aesthetic proxy | Seed distance | Median / p95 ms | Host RSS | GPU allocated | USD / 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vista | 0.2388 | 5.378 | 0.1048 | 363 / 434 | 0.37 GB | 0 | 0.0243 |
| Sample | 0.2346 | 5.205 | 0.1125 | 356 / 394 | 0.37 GB | 0 | 0.0234 |
| Marks | 0.2428 | 5.301 | 0.1102 | 351 / 399 | 0.37 GB | 0 | 0.0234 |
| Photo | 0.2445 | 5.489 | 0.1175 | 358 / 401 | 0.37 GB | 0 | 0.0235 |
| SANA-Sprint | 0.3177 | 6.612 | 0.0925 | 990 / 1,081 | 6.51 GB | 10.92 GB | 0.0682 |

[Timing](compare.json) covers 24 matched single-image requests including PNG output on one RTX 2000 Ada and EPYC 7352 host at $0.24/hour. Costs extrapolate mean elapsed time. Model loading is excluded. CPU timing had a warmup, the Sprint sample includes the first broad request and other host work overlapped. These are hardware-specific measurements. Sprint used the pinned 1.6B model at one step. OpenCLIP and the LAION aesthetic predictor provide proxies, with no human preference study. **The CPU approach remains far from Sprint parity.**

## Try it locally

Download [studio.html](studio.html?raw=true) and open it in a browser. Select a tile on the cat, choose one of the 256 learned marks, then raise its strength. **Resample fine marks** keeps the coarse grid fixed. The viewer shows a canonical surface before lighting and deformation. It uses bilinear interpolation and its own random sequence for fresh draws. Its initial samples come directly from the Python programs.

For exact reproduction, extract [kit.zip](kit.zip?raw=true) into an empty directory. It includes six self-contained programs. With Python 3.10 run the following commands there.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-06.json --out original.png
python draw.py --replay natural-06.json --layer 0 --fine 0 --out coarse.png
python draw.py --replay natural-06.json --layer 0 --stamp 0 6 6 12 96 --out edit.png
```

The last command changes one coarse tile on the cat at grid coordinates (6, 6) to mark 12 with strength 96. The arguments to `--stamp` are scale, x, y, mark ID and amplitude. Scale 0 is the 12 × 12 grid and scale 1 is 24 × 24. Both grids use zero-based coordinates. The [example archive](examples.zip?raw=true) includes the original PNGs and programs. The first broad case asks for a fish and has no foreground, so it has no editable marks.

For new captions place the compressed [patterns](patterns.zip?raw=true), [fields](../vista65/fields.zip?raw=true), [poses](../gesture64/poses.zip?raw=true), [vectors](../relief60/vectors.zip?raw=true), [strokes](../relief60/strokes.zip?raw=true) and [parts](../parts61/parts.zip?raw=true) archives alongside the scripts. Alternatively, use `source env.sh` from `scenes/marks70` in this checkout.

```bash
python draw.py "A cat near a dog" --seed 27 --out pets.png
python draw.py --case 6 --method sample --out sampled.png
python draw.py --case 6 --method marks --out fitted.png
```

Sample is the CLI default so generated cases match the editable examples. Marks gives better object recognition in this run. Keep the JSON program with each PNG. It contains the source IDs, credits, drawing instructions and seed. COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Traced and recomposed artwork retains [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. The reference images come from SANA-Sprint.
