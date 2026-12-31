# Reproduce Stream

Use Linux, Bash and Python 3.10 on the [experiment branch](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/stream62). Keep sibling directories in place. Start in `scenes/stream62`. Use a disposable checkout for a full rerun, which overwrites outputs. The archive supports offline inference and recalculation of the summary statistics.

## Offline

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash checks.sh
python probe.py
python choices.py
python draw.py --method guided --case 0 --out first.png
python draw.py --replay first.json --strength 0 --layer 0 --out second.png
```

The [checks](checks.sh) verify the frozen inputs, recalculate the comparison and deformation audit, test each archive, and rerender four cases per CPU variant. They require each embedded program to reproduce its direct render. Setting every strength to zero must reproduce Donor for Stream and Selected for Guided. They also test the runtime without the checkout on its module path. Results can vary across CPUs and package versions, especially PNG hashes and floating point statistics. The kit and checks need no photos, network or GPU.

## Prompt and source preparation

The checked-in [broad](holdout.json) and [controlled](focus.json) prompts, [targets](fresh_targets.json) and [catalog](catalog.json) are sufficient for rendering. To rebuild the catalog, place the original [COCO 2017 annotations](https://images.cocodataset.org/annotations/annotations_trainval2017.zip) at `../motif/anno.zip`. The optional preparation also downloads a hash-checked copy of PartiPrompts. For a refit of the drawing archives follow [Relief](../relief60/reproduce.md) and [Parts](../parts61/reproduce.md). The run rebuilt all three archives and verified the hashes.

```bash
source env.sh
(cd ../motif && python -c 'from plan import train,save;save("bank",train())')
bash prepare.sh
python evidence.py
sha256sum -c frozen.txt
```

[Sampling](sample.py) uses seed 3872105. It excludes prior rows, image IDs, exact training captions and high token overlap with earlier prompts or another selected prompt. The overlap filter does not cover the entire training corpus. It samples up to four examples per Parti category and backfills from unused rows. It takes one caption per sampled COCO validation image. A vocabulary match is never required. Content filtering and a 350-character limit restrict the sample. The prompts were visible during development. No knowledge of SANA-Sprint training overlap is assumed.

[Controlled sampling](prompts.py) uses seed 8073839, avoiding the two previous lists of tested classes. A block has two different named subjects from the same frequency half, one of six gray anchors and two colors. It excludes direct subject and anchor word co-occurrences in the COCO training captions. This is a lexical exclusion. Both objects already have drawings and labels in the bank. The two seeds are common to all four prompts per block.

## Render and score

Install DejaVu Sans and `chromium-headless-shell` for the viewer tests. Allow room for the weights, caches and 3,840 full-resolution PNGs. The novelty check uses the attributed photo files in `cache/`. The first command below restores them with digest checks. Source availability may change. A missing file prevents that check. Archived scores remain usable.

```bash
source env.sh
python -m pip install pillow==12.3.0 playwright==1.66.1 requests
python -c 'from acquire import fetch,read; fetch(read("sources")+read("extra_sources"),True)'
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 pillow==12.3.0 numpy==2.2.6
bash ../motif/fresh.sh
bash refs.sh
bash benchmark.sh
bash score.sh
python results.py
python latency.py
python audit.py
python probe.py
python choices.py
python pack.py
python kit.py
python studio.py
python view.py
bash checks.sh
```

The [reference](../motif/reference.py) uses [SANA-Sprint 1.6B](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96), Diffusers 0.35.2, BF16, batch one, one step, no intermediate timesteps, 1024 × 1024, and the same text and integer seeds. The samplers use different randomness. The scripts separate neural reference and scoring processes from CPU generation. The [manifest](manifest.py) checks dimensions, all seeds, byte hashes, paired scene choices, and distinct training images within each selected pair. The second field of each hash entry is an unused compatibility placeholder.

## Reading the measurements

- [OpenCLIP](../motif/judge.py) ranks the supplied caption among all 96 in its own set using ViT-B/32 OpenAI weights. Alignment is cosine similarity. A frozen LAION linear predictor estimates aesthetics from the same features. Diversity is one minus cosine between seeds. A method can score highly on diversity by varying the wrong details.
- [COCO targets](../motif/targets.py) require both a caption mention or alias and a validation annotation. Faster R-CNN ResNet-50 FPN v2 must score every eligible class at least 0.5. It does not check object counts or relations. The detector and embedding models may favor photographs.
- [Binding](../contrast59/binding.py) ranks 54 label prompts against two 512 px square crops centered on the left and right. A local edit needs a left-side mean change in red minus blue greater than eight, with under 1% of right-side pixels changing by more than 12 in any channel. It can succeed on unrecognizable shapes.
- [Reuse](reuse.py) measures the largest cosine similarity to any of the credited training photos per broad output. This detects some whole-image resemblance. It cannot rule out object reuse, memorization by the reference or near copies outside this collection. [Audit](audit.py) checks silhouette overlap, zero strength and finite differences at full strength on 96 object pairs. It reports the minimum, 5th, median, 95th and maximum per statistic.
- [Paired intervals](../motif/report.py) use 10,000 draws with seed 202651. Resampling retains both seeds, stratifies the broad set by source, clusters detection by eligible prompt and keeps all eight observations per controlled block together. Results store the mean difference and 2.5th and 97.5th percentiles. Multiple comparisons are exploratory.
- [Probe](probe.py) compares exact bytes for 32 hand-written minimal pairs at two fixed seeds after the benchmark. Layout here includes setting, relation, kinds, coordinates, size and tone. A change can be unrelated to the edit. This diagnostic only tests Guided.
