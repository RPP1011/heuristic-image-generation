# Reproduce Scope

Use Bash and Python 3.10 on Linux, starting in `scenes/scope63` on [experiment/scope63](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/scope63). Keep the sibling directories. Use a disposable checkout for the full run. It replaces the generated records and archives.

## Offline

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash checks.sh
python draw.py --method space --group contrast --case 32 --out example.png
python draw.py --replay example.json --mix 0.5 --out halfway.png
```

[env.sh](env.sh) extracts the previous experiment's runtime and links the source manifests, data and drawing archives. It needs no training photos. The [offline checks](checks.sh) verify the frozen inputs, ZIP archives and output tables, regenerate 33 sample images with embedded programs and check the endpoints of the new placement control. They also test a portable edit in an isolated directory without access to the training data or the checkout on its import path. The recorded run passed, with 33 exact PNG matches. OpenCV and CPU differences can affect cross-host digests. The tests require local replay to be exact.

The kit alone supports the commands in the [overview](README.md). The kit contains the initial challenge and previous development prompts. For the second challenge use the full checkout and the recorded seeds in [confirm.json](confirm.json) with the free-text interface and an explicit method. All five CPU methods use the same underlying renderer.

## Data and fitting

The [frozen model](geometry.json) is sufficient for generation. For an optional refit, download COCO's original 2017 annotation archive. We used the public COCO bucket with SHA-256 `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268`.

```bash
source env.sh
curl -fL https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip' | sha256sum -c -
python contrast.py
python links.py
sha256sum -c frozen.txt
```

[links.py](links.py) uses COCO training captions and noncrowd annotations. It ignores small boxes, keeps the largest annotated instance of each class per image by mask area and matches adjacent named classes with a short intervening phrase. It accepts at most one observation per image, family and ordered pair of classes. The fixed lexicon defines 11 relation families. The estimates use medians, with at least six observations per table entry. A missing pair uses its family prior. The [program](scope.py) only applies the operation to two aligned layers. Positive vertical offset points down, and horizontal displacement is unsigned. The default layout puts the first object on the left. Explicit left and right phrases bypass the learned rule.

The first challenge and the previous development prompts were excluded by normalized full caption during geometry fitting. This did not exclude individual subjects, verbs or combinations of classes. The [second challenge](confirm.py) was written after fitting. Its prompts were withheld from model development, but its classes and most class relations have direct training observations. Training overlaps with the reference model are unknown. The tests are manually assembled and small.

## Full experiment

Install DejaVu Sans, Chromium's `chromium-headless-shell` and its runtime dependencies for the gallery checks. Use a CUDA 12.4 compatible GPU for Sprint and the external evaluators. The generator itself uses NumPy and OpenCV. Network access is needed for public models. Start from the environment above.

```bash
source env.sh
python -m pip install pillow==12.3.0 playwright==1.66.1
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
bash ../motif/fresh.sh
bash refs.sh
bash benchmark.sh
bash score.sh
python contact.py
python edit.py
bash spacing.sh
python results.py
bash confirm.sh
python confirm_results.py
python pack.py
python view.py
bash checks.sh
```

The first reference and CPU runs can overlap. The second launcher overlaps five CPU variants with the reference and then scores completed files. The [reference script](../motif/reference.py) uses [SANA-Sprint 1.6B](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96), Diffusers 0.35.2, BF16, one step, no intermediate timesteps, batch one and the same two integer seeds for each prompt and its counterfactual. A common seed does not imply identical noise across generators. [Initial](contrast.jsonl) and [follow-up](confirm.jsonl) logs record timing, memory and hashes. This comparison is against that configuration only.

The archive contains 2,688 benchmark renders represented by their logs, hashes and previews. The two new sets have 768 and 384 renders respectively. The previous broad and controlled sets have 768 each. Only the [example archive](examples.zip) contains full PNGs with programs. The viewers use 208 px previews validated against the original PNG digests before resizing. The contact sheets show the first seed at regular intervals. Browser checks cover navigation, seed switching and image decoding at a 390 px viewport.

## Measurements

* [Program checks](manifest.py) require equal donor choices for Bound and Link. The follow-up [launcher](more.py) also checks Space. The first spacing run reused Link's unchanged tint results only after exact digest equality. The first four methods generated all four groups. Space and current Sprint are measured only on the two new challenges.
* [Pixel locality](edit.py) requires a left-half mean shift in red minus blue above eight and fewer than 1% of right-half pixels changing by over 12 in any channel. Exact right-side equality is reported separately. [Binding](../contrast59/binding.py) checks whether the expected objects rank first in opposite 512 px crops among 54 labels.
* [Contact](contact.py) uses projected, thresholded 1024 px masks. The minimum distance must be at most four pixels. Severe occlusion means over half of the rear mask is covered. [Space](space.py) estimates coverage on a smaller grid. It increases horizontal distance in 2.5% increments with a fixed search limit, keeping at least a small gap for proximity or aiming for at most 25% hidden area otherwise. It rescales both drawings together to fit. Depth ordering is a discrete choice. The editable mix interpolates the centers and extents, using learned order above zero.
* [OpenCLIP and aesthetic scoring](../motif/judge.py) run only after generation. The encoder is ViT-B/32 with OpenAI weights and the aesthetic head is the frozen LAION linear model. Distance is one minus cosine between seeds. The [original scorer](../motif/judge.py) exposes the consecutive prompt margin under its focus mode. The launchers map the new sets to that interface in separate directories. The paired decision uses the mean of both correct-minus-swapped similarities. Equal PNGs or margins within 0.000001 of zero count as ties. The ordinary retrieval metric uses the entire set as candidates. Faster R-CNN checks the previous broad targets at confidence 0.5.
* [Main results](results.py) and [follow-up results](confirm_results.py) use 10,000 paired bootstrap draws with seed 202651. Resampling preserves both seeds and uses the full intervention pair, four-prompt controlled block or broad prompt as the cluster. The second challenge stratifies by action and support. The broad set stratifies by caption source. Confidence intervals are descriptive and unadjusted for multiple comparisons. No images were selected by a neural evaluator.
