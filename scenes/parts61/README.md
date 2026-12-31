# Parts · Experiment 61

**The learned matcher beats scrambled placement, but splitting the drawing hurts recognition.** Replacing all four regions with matching regions from another example retrieved 34 of 192 broad captions. Scrambling the regions gave 26. Mapping the same donor in one pass gave 42. Keeping the original drawing gave 58. The earlier SANA-Sprint run gave 189.

[Open the region editor](studio.zip) · [Full-size example programs](examples.zip) · [Broad gallery](fresh.zip) · [Two-object gallery](focus.zip) · [Vocabulary gallery](natural.zip) · [Reproduction instructions](reproduce.md)

Unzip the editor and open **studio.html** offline. It includes 48 subjects at two seeds. Select a source region for each target, switch between assignments and expand the command panel to reproduce the edit in Python. The gallery pages show the original eight methods at both seeds. The later one-pass control appears in the comparison below.

![Intact drawings and four ways of transferring the second drawing, first seed](comparison.jpg)

## What the model learns

The generator starts from [Relief's vector drawings](../relief60/README.md). For each training silhouette it fits a pair of successive cuts, splitting each half again. It prefers a narrow connection with balanced area. The result is **four geometric regions** per instance. They can describe portions of an object, but the system has no concept of a wheel, leg or handle. The number of regions and the permitted cut directions are design choices.

The [matcher](fit.py) predicts the cost of placing a donor region into a target region using only relative position, size, shape, thickness and occupancy. It fits 14 coefficients using 936 directed pairs in the original 80 object categories. During fitting it can measure how well the donor's normalized brightness reconstructs the target. At inference, it chooses the lowest predicted cost among all 24 one-to-one assignments. The [renderer](parts.py) maps the donor's tonal shapes and strokes into each target region by row area and horizontal rank. It synthesizes lighting and grain, applies requested colors and places the objects.

The system uses supplied object names and existing training silhouettes. No neural network proposes, chooses or modifies its images. It still derives structure from particular training examples. A source region is drawn from another example of the same category and view.

### Does the learned rule transfer?

We tested both transfer directions for one pair in each of the 740 categories withheld from coefficient fitting. Lower mean squared error is better. The matching step cannot inspect the target's internal drawing. The evaluator can.

| Assignment | Normalized brightness error |
|---|---:|
| Mean over all 24 assignments | 1.910 |
| Hand-written geometry rule | 1.820 |
| Learned cost | 1.823 |
| Best possible assignment using the hidden target | 1.489 |

The learned rule reduced error by 4.5% relative to the assignment average. Its difference from the hand-written rule was +0.0034 with a paired 95% interval from −0.0079 to +0.0145. It changed 572 of 1,480 assignments without a clear improvement. The last row is an evaluation bound. It is unavailable to the generator. [Paired evidence](transfer.json) · [Individual matches](pairs.json) · [Weights](weights.json)

## Does transfer improve the final images?

We generated **4,320 images at 1024 × 1024** with nine CPU methods, 240 prompts and two seeds. The same prompts and 480 reference measurements appeared in [experiment 59](../contrast59/README.md). These are development comparisons. We did not run a fresh blind test or collect human preferences.

| Method | Broad retrieval /192 | Vocabulary retrieval /96 | Controlled retrieval /192 | Both sides /192 | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 58 | 38 | 69 | 16 | 5.279 | .125 |
| One region blanked | 48 | 32 | 55 | 17 | 5.229 | .126 |
| One wrong region | 51 | 29 | 53 | 18 | 5.191 | .131 |
| One geometry match | 53 | 30 | 54 | 18 | 5.194 | .128 |
| One learned match | 52 | 31 | 56 | 15 | 5.201 | .129 |
| All scrambled | 26 | 16 | 28 | 4 | 5.084 | .111 |
| All geometry matches | 33 | 21 | 33 | 11 | 5.157 | .120 |
| All learned matches | 34 | 19 | 36 | 11 | 5.141 | .119 |
| One pass, no cuts | 42 | 23 | 55 | 16 | 5.167 | .123 |
| SANA-Sprint, archived | 189 | 88 | 161 | 101 | 6.514 | .084 |

Retrieval measures how often OpenCLIP ranks the requested prompt first among that set. Both sides requires that the requested nouns rank first among 54 candidate labels in their respective crops. The aesthetic score uses a LAION predictor on the broad set. Seed distance is one minus image cosine similarity. Larger values can reflect mistakes. Automatic evaluators run separately after generation.

* **One-region transfer** changed about 25% of the target's interior. It gained 2.1 percentage points over a blank region in broad retrieval, with a paired interval of −2.6 to +6.8. The evidence does not establish a benefit.
* **Replacing every region** with learned matches beat scrambling by 4.2 points [0.5, 7.8], but lost 12.5 points against Intact [−19.3, −6.3]. On 96 controlled foreground layers the full replacement worked without the target palette, tone paths or strokes. It changed 98.6% of interior cells. It retained the silhouette and two scalar contrast statistics.
* **The one-pass follow-up** gained 4.2 points over full learned transfer on broad prompts [0.0, 8.3] and 9.9 on the controlled set [4.2, 15.6]. It detected all requested classes on 39 of 80 eligible broad outputs. Full learned transfer scored 35, Intact 45 and archived Sprint 76.

The broad retrieval intervals reflect paired sampling uncertainty. They do not correct for multiple comparisons or for picking a follow-up after reviewing failures.

[Primary results](results.json) · [One-pass follow-up](comparison.json) · [Source audit](audit.json) · [Broad sample sheet](fresh.jpg) · [Controlled sample sheet](focus.jpg)

## The failure at region boundaries

On 96 controlled foreground subjects we compared adjacent brightness across the same cut locations in every variant. Before shading and recoloring, the mean absolute jump was 4.4 levels for Intact, 35.7 for learned transfer, 45.8 for scrambled transfer and 4.7 for one pass. Away from the boundaries the averages ranged from 4.7 to 5.2. [Measurements](seams.json)

The one-pass control changes both boundary continuity and the coordinate map. These results do not isolate seams as the only cause. They do argue against making independent hard cuts the default. A better candidate for a future test is a shared deformation field whose control points are informed by regions.

## Run or edit a program

Unzip [kit.zip](kit.zip). Four programs are included and replay without the learned archives. To plan **new** prompts, put [parts.zip](parts.zip), [vectors.zip](../relief60/vectors.zip) and [strokes.zip](../relief60/strokes.zip) in the kit folder and leave them compressed.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --layer 0 --part 0 --from-part 1 --out edited.png
python draw.py "A red lifesaver to the left of a gray chair" --seed 759089071 --method learned_all --out transfer.png
python draw.py --replay transfer.json --layer 0 --part 0 --from-part keep --out restored.png
```

The JSON includes both source IDs, drawing paths, palettes, cuts, assignments, program parameters and credits. `--part` is the target index from 0 through 3. `--from-part` can be a source index, `keep` or `plain`. The default method is `learned`, which replaces one region per object. One-pass rendering is a separate experimental comparator in [whole.py](whole.py).

## Runtime and credits

Median CPU times were 139 ms for Intact, 140 ms for one learned transfer and 145 ms for all learned transfers. The [interleaved test](latency.json) covered 24 broad prompts per original method, with output digests verified. One-pass ran separately at 138 ms median. The main learned transfer process used 192 MB peak RSS. Generation used no GPU. The host was a Ryzen 7 7700 with an RTX A4500 for evaluation. Archived Sprint used the same hardware models on another rental, with 516 ms median and 10.92 GB peak GPU allocation. The runs differed in concurrent workload.

Adapted LVIS and COCO annotations CC BY 4.0. Original photos CC BY or CC BY-SA 2.0 as listed in the [base](../motif/sources.json) and [additional](../graft58/extra_sources.json) manifests. Traced and composited adaptations CC BY-SA 2.0. [Comparison image credits](credits.json). Retain credits with shared results.
