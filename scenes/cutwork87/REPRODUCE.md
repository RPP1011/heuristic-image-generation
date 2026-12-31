# Reproducing Cutwork

Use Python 3.10 on Linux. All commands assume a full branch checkout starting in `scenes/cutwork87`. The renderer uses NumPy, OpenCV and the standard library. Pillow and Playwright are for review and gallery generation. Use a disposable checkout for reruns because some scripts overwrite measurements.

## Validate the release

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
bash checks.sh
python diagnose.py
```

[Assets](assets.sh) rejoins the four parts of the masked object archive and verifies [frozen inputs](frozen.txt). [Checks](checks.sh) extract [logs](logs.zip?raw=true), regenerate the main tables and bootstrap intervals, replay every kit program, toggle a layer twice to recover a known PNG, move another layer independently and verify 144 sampled renders from text. The [diagnostic](diagnose.py) also runs on the extracted logs. PNG hashes can vary across native library builds.

The raw archive contains plans, timings, hashes, classifier outputs and detector boxes. It excludes the complete PNG collection. The supplementary scores and hashes are separate files. All galleries display reduced previews of the actual benchmark PNGs.

## Refit and regenerate

The shard assembly and all neural tools are unnecessary for refitting. The training inputs are public annotations and 2,986 previously credited photographs. [Environment setup](env.sh) extracts the two source manifests from [Vista](../vista65/kit.zip?raw=true). [Fetch](fetch.py), [panoptic](panoptic.py) and [data](data.py) verify archive hashes. [Photos](photos.py) checks each file against its SHA-256 digest and confirms its COCO train ID. A failed download can be retried by rerunning the same script. The released banks allow offline use if individual upstream photos become unavailable.

```bash
source env.sh
python fetch.py
python panoptic.py
python data.py
python photos.py
python fit.py
python space.py
python extract.py
python plates.py
python sample.py
python ../motif/targets.py
sha256sum -c frozen.txt
python smoke.py
bash benchmark.sh
python verify_all.py
for m in unfiltered separate linked placed lit cutwork
do
  python latency.py "$m"
done
```

The [benchmark](benchmark.sh) runs six CPU workers for throughput. [Verify](verify_all.py) checks every main render against the released hashes before replacing the logs. [Timing](latency.py) is separate, sequential, single-worker, with one warmup and PNG writes. It pairs every fourth broad prompt at seed A with the equivalent synchronized SANA-Sprint request. SANA's first call is included. Libraries, weight loading, scoring, storage, downloads and idle time are excluded from the price extrapolation.

## Training representation

[Caption inference](fit.py) stores word counts and visible class areas from 118,287 training images. [The parser](parse.py) has a hand-authored alias list, counts, colors, a six-layer limit and a small directional vocabulary. When no nouns resolve, [neighbor evidence](neighbors.py) may supply one object class. The parser and caption index have different stop words. The interaction ranker uses a separate [foreground caption index](extract.py) that retains posture terms.

[Space](space.py) retains up to nine non-crowd boxes per image, sorted by instance area, with each at least 0.25% of image area. Centers, widths and heights are fractions of the frame quantized to bytes. The result contains 485,015 boxes in 115,763 images. The geometry table carries no color.

[Extraction](extract.py) intersects public panoptic annotations with the credited inventory. After screening captions it keeps up to 16 regions per photograph, each at least 140 pixels, 0.15% of the frame and six pixels in each dimension. Original integer mask labels and a lossy, premultiplied-then-normalized color field with longest side at most 264 pixels are stored separately. Pixels outside retained objects are removed before compression. A mask and color field still encode specific photographic content. [Scenery](plates.py) uses 1,350 masked background examples, excluding foreground and unassigned pixels before compression.

[Donor selection](choose.py) combines caption frequency, rarity, mask area, color, fragmentation, boundary truncation and coverage of requested classes. Penalties approximate occlusion by summing bounding-box intersections with omitted masks, capped by each omitted area. A proximity term rewards connected pairs. Group selection is greedy and uses seeded Gumbel noise. A different search selects two background donors. Layout retrieval scores matching classes, scale and text support and excludes all chosen appearance sources. The [arranger](arrange.py) uses one scale and translation per connected group. It blends with the observed layout using fixed weights. The explicit front/back rule puts the nearer object lower in frame and gives it a larger extent and a later draw order. The renderer has no persistent 3D model.

[Painting](paint.py) extends interior colors to mask edges, applies requested tints, changes light according to scenery and height and adds soft shadows. Cutwork adds luminance bands, chroma changes, line emphasis, a common palette response, registration drift and grain. Some stages work below output resolution. Each PNG is 1024 × 1024.

## Sampling and held-out sets

[Sampling](sample.py) uses fixed seeds 8729477 and 8793276 for the main and confirmation sets. Both combine [Flickr8k test](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip), [complex T2I-CompBench validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/complex_val.txt) and COCO validation in proportions of 25%, 25% and 50%. It excludes registered prompt text through Relay, COCO train caption duplicates, previously registered COCO image IDs, selected Flickr image IDs, high word-set overlap and potentially sensitive terms. The text filter can skew the distribution. There is no pixel-based cross-dataset deduplication. Training exposure of the reference and external judges is unknown.

A development preview of the broad prompt list was read before finalizing the renderer. The final filter additionally excludes swimming. The generator was frozen before drawing [48 extra prompts](confirm.json), which also exclude the main tests. [The two-category diagnostic](natural.json) includes the final 16 cases from Relay followed by 16 additional unseen validation images. The sampler verifies non-crowd instances above 0.3% image area. The noun-matching shortcut can make errors, such as counting “passenger” in “passenger train” as an explicit person. Too few previously unused captions named two supported non-person classes after these exclusions, so all 16 new pairs include a person. Validation boxes are used only for evaluation.

## Reference and scoring

Use a separate GPU environment with CUDA 12.4 compatible drivers, approximately 45 GB of disk and the system packages libatomic1, fonts-dejavu-core and chromium-headless-shell. The [one-step BF16 reference](../motif/reference.py) uses the [pinned SANA-Sprint checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96). Identical integer seeds identify matched trials. The systems consume randomness differently.

```bash
source env.sh
python -m pip install pillow==12.3.0 playwright==1.66.1
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
bash ../motif/fresh.sh
bash refs.sh
bash extra.sh
bash score.sh
python pair.py
python metadata.py
python results.py
python compare.py
python position.py
python depth.py
python repeat.py
python novelty.py
python diagnose.py
bash supplement.sh
python quality.py
python quality.py --report
python pack.py
python studio.py
python view.py
```

[Manifest](manifest.py) checks seed and program invariants, source separation, image sizes and hashes. [Judge](judge.py) uses OpenAI ViT-B/32 via OpenCLIP for caption ranks, a LAION linear aesthetic proxy, and Faster R-CNN ResNet-50 FPN V2 at confidence .5 for detection. The main run verified each score input hash against its manifest. The supplementary scorer also stores the hash in its score row. A fresh rerun now includes that additional field in the main score rows. This does not change the scoring computations.

[Results](results.py) use 10,000 percentile bootstrap replicates with matched prompt IDs and both seeds together. Broad and confirmation retrieval stratify by the two equal halves. Two-category results stratify by previous versus new. Broad detection resamples eligible prompts. Confidence intervals are descriptive and unadjusted for multiple comparisons. [Geometry](pair.py) compares absolute horizontal and signed vertical center displacement in units of the larger object's longest side. Tolerances are .35 for either displacement and a factor of two for size ratio. [Absolute box IoU](position.py) uses the largest non-crowd validation box and scores misses as zero. Alternative valid layouts may score poorly.

[Depth](depth.py) tests two phrases in both directions with fixed nouns, setting and seed. It assigns both images jointly by the sum of the two own-caption cosine margins. A tie within .000001 gets half credit. A reversal requires the first object's box to be larger and its bottom lower for “in front of”, then both signs reversed for “behind”. Both subjects must be detected in both outputs. This proxy favors the explicit rule and can reject valid scenes. [Human-readable panels](quality.zip?raw=true) use a fixed random shuffle of 24 seed B examples. [Grades](grades.txt) are assistant judgments of coherent main subjects (C), recognizable but fragmented or disconnected subjects (F), or missing or unrecognizable subjects (M). Style can reveal the method.

[Novelty](novelty.py) uses 32 × 32 RGB RMSE on [0,1] against all 2,986 registered photos and their flips. [Repeat](repeat.py) checks output pairs. A separate local check maps original photo pixels back to the exact rendered rectangle. It counts 16 × 16 patches inside one visible mask with luminance standard deviation at least five in both images. It ignores background and is sensitive to resampling or distortion. A low patch score alone does not establish originality. SANA's training set was unavailable for this comparison.
