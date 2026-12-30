# Image representations and generation

[Research handoff](RESEARCH_HANDOFF.md) · [Whole-image study](round8/README.md) · [Part controls](round7/README.md) · [Paired features](round6/REPORT.md) · [Part discovery](ROUND5.md)

Start with experiment 08. One non-neural transform can preserve many different scenes when given their encoded values. Sampling those values without an image still yields texture. The last row below shows unconditional samples.

![Unselected whole-image reconstructions above six unconditional draws](latent_capacity.png)

## Quick start

Run from the repository root with Python 3.12. The saved weights work offline after installing dependencies. Run the following to generate a sample grid and build the capacity viewer.

```sh
cd part_discovery
python -m pip install -r requirements.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round8/run.py draw --seed 2027 --output samples.png
python prepare.py 8
python round8/verify.py
python round8/exhibit.py
```

Open `latent_capacity.html` in a browser. To try your own photo, use the encode and decode commands in [round8/README.md](round8/README.md).

## Replay all four studies

Continue in the same directory. The preparation script uses the frozen weights and small reference arrays to rebuild missing sample banks. It needs no photos, network access or GPU. Run it before following the per-round offline instructions. The reference figures ship alongside this README.

```sh
python prepare.py
python round5/verify.py
python round6/verify.py
python round7/verify.py
python round8/verify.py
python round5/report.py
python round6/display.py
python round7/exhibit.py
python round8/exhibit.py
```

The resulting viewers are `round5/wheel_lab.html`, `vehicle_lab.html`, `part_controls.html` and `latent_capacity.html`. Optional Node.js chart and viewer checks use @napi-rs/canvas. The per-window bicycle overlap cache is omitted. The round 5 verifier checks the bicycle proposal ordering and explicitly skips recounting its mask hits when the file is absent. The archived aggregate scores remain in [scores.json](round5/scores.json). Full refitting and annotation audits have separate data requirements. The round 5 refit instructions for cached overlaps require the original complete local cache.

## Earlier experiments

The history directory contains source snapshots, protocols and selected score tables. The older scripts reference additional models and data in the original experiment packages. These historical snapshots are for inspection, with no claim of standalone replay.

- [Linear attention](history/linear_attention_experiment/README.md)
- [Spatial relationships](history/feature_experiments/README.md) and [feature reconstruction](history/feature_experiments/ROUND2.md)
- [Decoder comparisons](history/decoder_experiments/README.md)
- [Generative priors](history/generative_priors/README.md)

The studies use separate splits, resolutions and measures. Compare scores within a study. The COCO manifest and license metadata are in [collection.json](round8/collection.json) and [licenses.json](round8/licenses.json).
