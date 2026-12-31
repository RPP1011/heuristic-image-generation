# Visual programs for photographs

**[Sixth experiment · Objects from scratch](OBJECTS.md)** bypasses the image encoder. Open `objects.html` after building to inspect the six objects, the ID-only control and the three independent camera edits.

**[Fifth experiment · Training for prediction](PREDICTION.md)** compares matched reconstruction, masked, cross-scale and joint fits. Open `prediction.html` to trace patterns and test missing pixels.

**[Fourth experiment · Revising the vocabulary](EVOLUTION.md)** shows the learned tiles at four scales and separates the contributions of allocation, hierarchy and residual correction. Open `evolution.html` after building.

Can a small vocabulary of reusable patterns explain a photo, support explicit edits and generate new images? This first experiment tests those questions separately. It learns visual patterns from RGB patches without labels. Words, pointer traces and edit instructions enter later as supervision for specific tasks.

**[Third experiment · Programs that generate rules](GENERATORS.md)** tests whether simpler rules can be combined to fill in missing entries. Run `python build.py` and open `rule_explorer.html` to change the inputs and trace every vote.

**[Second experiment · Reusable four-cell compositions](COMPOSITIONS.md)** compares hand-written rules, single-scale attention and multiscale attention. The full model reaches 10.76% hidden-ID accuracy versus 8.94% originally. It leaves the generator and decoder unchanged. The results below describe the first experiment.

**Try the inspector first.** Open a photo, click a cell and change its pattern. The 256 entries in the dictionary always have the same pre-clipping effect at a fixed strength. The attention pane shows the other cells that vote to replace the selected ID. The eight included samples illustrate the limited quality of generation from text.

![Eight consecutive seeded samples, showing coarse colors and textures](samples.png)

## First Runpod results

The strongest result is local control. The 256 learned patterns improve photo reconstruction over the hand-written set. Attention helps predict hidden IDs, although the model still misses nine out of ten. Text changes the layout distribution, but the samples above do not reliably depict the requested objects.

| Held-out test | Comparison | Fitted model |
|---|---|---|
| Reconstruction, 640 photos, higher PSNR is better | 26.20 dB with 256 hand-written patterns | **26.85 dB** |
| Hidden pattern, 11,520 trials, higher top-1 is better | 5.95% local only | **8.94%** with attention |
| Same trials, lower average negative log probability is better | 7.118 bits | **6.910 bits** |
| Narrated pointer versus a different time from the same photo, 455,845 comparisons | 50% chance, 56.25% position alone | **56.96%** with position and color |
| Mean edit displacement, 820 turns, lower per-channel MAE is better | 22.66 no change, 20.08 source color alone | **19.27** with source color and words |
| Exact layout from caption, 11,662 COCO narrative images | 0.38% most frequent layout | **1.13%** |
| Exact layout from description, 965 DOCCI images | 2.07% most frequent layout | **3.11%** |

The visual tables use 114,284 fitting images and reserve 12,629 by source ID. The dictionary used 1,292,174 sampled nonflat patch observations with replacement. Layout accuracy compares a text prediction with the nearest of 512 fitted 8 × 8 centers. This is an internal proxy, not a human assessment of generated images.

- [Codec](run/codec.json) and [intervention audit](run/audit.json) use the first 16 reserved photos from each of 40 COCO shards. PSNR uses pooled RGB mean squared error before byte rounding. The fixed dictionary uses cosine patterns, edges and ridges. A separate adaptive cosine baseline reached 25.47 dB with up to two signed coefficients in 12 detail bits. This is not a full JPEG comparison. Adding (40, −24, 8) RGB units inside a central 12 × 12 cell square changed 1,474,508 pixels and zero pixels outside it. This tests decoder locality, not object selection.
- [Attention search](run/visual.json) covers 28 combinations. The selected temperature was 0.64 and vote weight was 0.40. Twelve nonzero-gain cells per selected image are hidden individually. Trials on one image are correlated. The training partition supplies both the local table and tuning queries.
- [Pointer](run/ground.json) negatives use a nonzero cyclic shift within the narration, with half credit for ties. [Word statistics](run/language.json) use 2,571 words. Counts can differ from image totals when transcripts or known terms are unavailable.
- [Edits](run/edits.json) use 7,987 fitting turns. The edit mask is one minus the alpha channel of an RGBA cutout. Reading luminance instead was an implementation error in a discarded fit. The corrected mask yields mean absolute pixel differences of 51.36 inside versus 0.99 outside. Metrics cover displacement prediction with the supplied mask, before code quantization and clipping. They do not measure end-to-end editing or instruction compliance.

The next experiment should test whether learned compositions of neighboring cells can predict regions across different settings. The current tests establish local reuse only. The design borrows the idea of inspecting and intervening on intermediate states from [Latent Space Programming](https://latent-space-programming.github.io/) and compares explicit mechanisms and recorded failures in the spirit of [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/).

## Run offline

From this directory, with Python 3.12 and the bundled `run/` files, run the following.

```sh
python -m pip install numpy pillow
python build.py
python -m unittest -v
python demo.py --prompt "sky over water" --seed 12 --out example.png
python demo.py --program example.npy --box 10 10 22 22 --shift 40 -24 8 --out warmer.png
python demo.py --program example.npy --repair 15 16 --out predicted.png
python demo.py --program example.npy --where sky --edit "make it blue" --out edit.png
```

Open `inspector.html` in a browser. Add `--samples` to the build command to rebuild the contact sheet. Photos stay on the device. Python also accepts `--image photo.jpg`. The CLI saves an RGB preview and a reusable NumPy program beside it. Coordinates for `--box` are left, top, right, bottom on a 32 × 32 grid, with exclusive right and bottom edges. The repair command takes row then column. Without `--where` or `--box`, an edit applies to all cells. The heatmap selects the highest scoring tenth including ties and may cover a large area. Use a box for reliable spatial control.

### Program the space directly

```python
import numpy as np
from PIL import Image
from program import Model, recolor

m = Model()
a, info = m.generate("sky", seed=11)
b, _ = m.generate("grass", seed=17)
before = a.copy()
# Copy only the pattern IDs and contrast levels, leaving base colors untouched.
a[16:, :, 3:] = b[16:, :, 3:]
mask = np.zeros((32, 32), bool)
mask[8:18, 7:21] = True
a = recolor(a, mask, [40, -24, 8])
p, weights = m.attention(a, 9, 8)
print(info, int(p.argmax()), float(weights[9, 8]))  # self vote is zero
Image.fromarray(m.decode(a)).save("composed.png")
```

A program has shape `[32, 32, 5]` and dtype `uint8`. The last axis contains R, G and B levels (0–31), a pattern ID (0–255) and a gain index (0–15). The nominal payload is 27 bits per cell, or 1.6875 bits per pixel. The public NumPy format uses five bytes per cell for convenient editing. No compression claim includes the shared dictionary or file headers.

## What the model learns

1. **Patterns.** Sample nonflat 4 × 4 patches at two scales from the fitting partition of COCO. Center the channel mean, normalize its RMS and run 24 rounds of spherical k-means on an A40. Encoding selects the largest dot product and quantizes its amplitude. Decoding adds that signed luminance pattern to each color channel, then clips. There is no neural decoder or stored input-specific residual. Every cell has exactly one pattern slot and zero gain disables it.
2. **Layouts and local context.** Cluster 8 × 8 RGB averages of COCO and DOCCI images into 512 layouts. At both 8 → 32 and 32 → 128 scales, learn counts of pattern and gain conditioned on eight slope directions, four slope sizes and four curvature bins. Sample a layout, expand each cell with a pattern and repeat. Broad colors come from the layout. The expansion currently only supplies brightness variation within each coarse cell.
3. **Attention for repair.** Hide one active cell's pattern ID. Its quantized color and contrast remain visible. A single radial attention head compares RGB, horizontal and vertical slopes and local curvature. Each other active cell votes for its own pattern ID with weight proportional to exp(−squared distance / temperature). Exclude the query and mix the votes with a smoothed conditional frequency table. Select temperature and mixing weight by log loss on training queries. The head is used by repair and the inspector. It does not guide the initial sampler.
4. **Language.** Count unique lowercase English words per image against layout assignments. Add smoothed log likelihood ratios to the layout prior for known words. Order is discarded and an unknown prompt falls back to the prior. Independently, estimate per-word spatial and color log odds from narrated pointers versus randomly shifted words within each narration. This weak cue can guide a regional edit.
5. **Edits.** Fit a linear source-color map and additive word weights by ridge regression on MagicBrush instructions. The target is the masked mean RGB difference after resizing the before, after and mask images. The editor applies a predicted shift to a selected region. It cannot remove, insert or move objects. Human-provided masks define the training statistic, while the user or the pointer model chooses the region at inference.

Locality follows from the decoder. A fixed mathematical effect does not establish a single semantic meaning. This experiment does not discover variable-size objects, recursive programs or a semantic ontology. The context features, fixed grid, quantization scheme and attention keys are hand-written. The learned objects are the pattern and layout centers, conditional counts, fitted word associations and attention settings.

## Reproduce the training run

Use a fresh copy of this directory. The commands replace checkpoints in `run/`. The Runpod pilot used one NVIDIA A40, a 115 GB temporary disk and `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` with Python 3.11. Training uses PyTorch for numerical kernels. No gradients or neural network weights are involved.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python fetch.py
python prepare.py
python fit.py --pilot
python fit.py
python grammar.py
python ground.py
python audit.py
python -m unittest -v
python build.py
```

The first script downloads about 54 GiB. The cache uses another 7 GiB. Completed downloads and preprocessing shards are reusable. The pilot flag limits pattern fitting to two COCO shards. It does not limit downloads. GPU reductions can produce slight differences between runs. `run/` contains the actual fitted parameters and evaluation records. No original photos, captions or full edit pairs are distributed.

### Sources and splits

- [COCO](https://cocodataset.org/) via [detection-datasets/coco](https://huggingface.co/datasets/detection-datasets/coco), 117,266 training images. Category labels and boxes are excluded.
- [DOCCI](https://huggingface.co/datasets/google/docci) from Google, 9,647 images and human descriptions in the ordinary training split. CC BY 4.0.
- [Localized Narratives](https://google.github.io/localized-narratives/) by Pont-Tuset et al., four official COCO training annotation shards. Match to the COCO source ID, then take the nearest in-bounds pointer sample within 0.5 seconds of each utterance midpoint. No Open Images expansion.
- [MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) by Zhang et al., 8,807 training turns before mask filtering. Its card lists CC BY 4.0. Source images retain their own terms. See [COCO terms](https://cocodataset.org/#termsofuse).

`shards.txt` pins the two Hugging Face Parquet revisions. Google hosts the DOCCI and narrative files. Only training splits are downloaded. A deterministic hash of the numeric source ID reserves roughly 10% internally. COCO images, narrations and MagicBrush turns sharing that ID stay together. DOCCI uses its own numeric IDs. No perceptual near-duplicate search was performed. The reported scores use these internal holdouts, not official test sets.
