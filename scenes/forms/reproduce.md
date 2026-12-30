# Reproducing the object study

Use a fresh checkout of this branch, working in this directory. Building the offline studio requires Python 3.10 or newer and the standard library. Source crops and learned coefficients are stored in the checkpoint chunks. Browser previews are separate WebP strips.

```sh
python build.py
```

Open `form_studio.html`. Select **Learned form**, change the source view or one of the five local shape controls. Compare with **Source cutout** at the same seed. Controls affect the first non-person object. The comparison tab contains every benchmark draw at 256 px. Program JSON includes source metadata for image attribution.

## Analyze or rerender from the included model

```sh
python -m pip install numpy==2.2.6
python analyze.py
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0
python -m playwright install chromium
python smoke.py
python ../relations/unpack.py
python build.py --unpack
python batch.py
```

The analysis reads the measurement archive and frozen prompts. The UI test needs the HTML from the first command. The render scripts use the installed chromium-headless-shell executable if available, falling back to Playwright. The test compares 35 PNG hashes and can fail on different rasterizers. The recorded environment used Linux, Python 3.10.22, Chromium 156.0.8078.159 and DejaVu Sans. The final command produces five sets of 128 full-size PNGs and program traces. No neural model is needed for these steps.

## Train and test the shape model

These steps overwrite working data. They require network access to [COCO](https://cocodataset.org/#download), the selected image sources and Flickr. The learned checkpoint is bundled so changed or unavailable web data need not block inference. The frozen earlier models are described in [settings](../settings), [articulation](../articulation) and [surface parts](../surface_parts).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install requests opencv-python-headless==5.1.0.95
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
echo "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip" | sha256sum -c -
python prompts.py
echo "062922927a86f4b9d989701cad9a6014fdb0df4d918d3a105b008be97f9e6660  prompts.json" | sha256sum -c -
PYTHONPATH=.. python fit.py
PYTHONPATH=.. python oracle.py
mv checkpoint checkpoint.previous
mkdir checkpoint
tar czf - shapes.json sources.json | split -b 478000 -d --additional-suffix=.chunk - checkpoint/c
```

The oracle uses validation silhouettes as targets only to measure representational capacity. Its outputs never enter text-conditioned generation. Nearby mask IDs are saved for every view. Training and compression results can vary with OpenCV or NumPy versions and data availability.

## Run the reference and external scorers

Use the same hardware for all methods. The pinned [reference script](../reference.sh) requires a CUDA GPU, network access and storage for model weights. The checkpoint uses one step and bfloat16. For the measured comparison the first reference and renderer runs partially overlapped. Only the later sequential timing replay is used for reported latency. The reproducible sequence below can run entirely sequentially.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
python ../relations/unpack.py
python build.py --unpack
sprint/bin/python -u ../context/reference_run.py > ref.log 2>&1
python batch.py > batch.log
(cd out && sha256sum */*.png) > hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python detect.py
python timings.py
python sheets.py
```

The external detector is TorchVision Faster R-CNN ResNet-50 FPN v2 with the default COCO weights, SHA-256 `dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf`. The two independent scoring scripts never modify any images. The timing script uses symlinks on Linux. To rebuild the archive, first produce the mask diagnostic above or recover its per-instance records from the shipped archive with `tar xOf study.tgz oracle.json > oracle.json`.

```sh
mv previews previews.previous
mkdir previews
gzip -n -c strips.tar | split -b 486000 -d --additional-suffix=.chunk - previews/p
tar czf study.tgz traces.jsonl scores.json reference_run.jsonl hashes.txt ref.log batch.log detections.json timing.json oracle.json
python analyze.py
python build.py
python smoke.py
```

The benchmark distributes thumbnail strips, hashes, measurements, attribution and programs. It does not ship the full-size benchmark PNGs or external model weights.
