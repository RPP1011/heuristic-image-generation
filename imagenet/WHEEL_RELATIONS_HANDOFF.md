# Heuristic Learning handoff

**30 December 2026 · ImageNet feature discovery and uncropped wheel localization**

## Start here

**Keep the directional feature model as the research baseline.** On two car sets, preserving direction helped a linear model locate wheel pixels compared with pooling the same neighbors by distance. A single learned prototype failed to show that advantage. Bicycle results give little evidence of a transferable wheel concept.

**Next experiment.** Isolate the benefit of learning scale from the benefit of simply testing more locations. Keep the four-view run frozen for replay. Use the five-view run as the coverage control. Both are already fitted.

The longer-term goal is to discover reusable parts for direct image generation without neural networks, manually specifying parts or stitching source scenes together. Every proposed part should expose its children, relative positions, scale and signed evidence. No generation improvement has been demonstrated from this work.

## First 10 minutes

Start with `wheel_relations.zip` in the project’s saved files. It contains the CPU model, code, results and offline viewer. Keep the extracted reference intact and use a second copy for experiments. No GPU or dataset download is needed for the initial checks.

```bash
unzip wheel_relations.zip
cd wheel_relations
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test.py
```

The expected output is `All split, score, lookup and contribution checks passed.` For your own uncropped photo, run `python locate.py /absolute/path/to/photo.jpg`. The four-view CLI returns normalized x and y, view width in pixels and an uncalibrated score. It also returns the individual votes behind the directional linear peak.

Open `wheel_relations.html` locally. Choose **Linear → Four views → Directed**, then enable **Neighbor votes**. Two verified regression cases illustrate what to preserve.

| Case | Viewer selection | What to check |
|---|---|---|
| COCO 7713 | Test cars → Gains over pooled | Direction moves the peak from (0.357, 0.321) to (0.375, 0.725), onto a wheel. |
| COCO 144497 | Fresh car scenes → Losses vs pooled | Pooling hits at (0.929, 0.839). The directional model misses at (0.357, 0.839). The target contains 43 candidate sites, so coverage alone cannot explain this miss. |

Both original JPEGs replayed successfully with `python test.py 7713` and `python test.py 144497`. These optional commands require the corresponding `photos/<id>.jpg` files. The archive omits source photos and training caches. Its README contains the full PACO-LVIS download, verification and rebuild commands.

## What is actually learned

1. **Frozen visual vocabulary.** The ImageNet encoder assigns each patch to one of 992 Gaussian words. The earlier discovery run learned 2,000 L1 arrangements and 512 L2 arrangements from 80,000 images. Seven wheel and cycle classes were excluded from that fit. The older patch encoder predates the exclusion. The current relationship model uses L0 and L1 only.
2. **Spatial predictions.** At each site, the model asks what central feature usually occurs when a particular word is nearby. It learns separate tables at both levels, for eight directions at offsets of 2, 4 and 8 lattice steps. Each table entry is the sum of observed, mean-centered target embeddings divided by its count plus 32. The pooled control ties directions within a ring and uses 256 pseudocounts.
3. **Candidate score.** Each site has 56 local coordinates. The three rings add 56 predicted coordinates each. Pooled and directed versions both have 224 inputs. Votes from outside the frame are omitted. Each model reports its single strongest site across the full frame and all views.
4. **Supervision boundary.** The tables use 320 separate photos without labels in the estimator. Sampling excluded photos with annotated car wheels. A further 80 images test missing-feature prediction. The linear readout uses 58 validation car masks. The single-pattern alternative uses those masks only to select one of 512 prototypes per representation. The separate Hough-style model uses 900 annotated cars to learn direct wheel-location votes. Its higher scores depend on a different supervision budget.

## Baselines to reproduce

**One hit means the peak lands on an annotated wheel pixel.** Some PACO rectangles cover two wheels and the gap between them. Use source-resolution masks for scoring. All evaluation frames contain wheels and every method emits a point. These numbers measure localization. False alarms and presence detection remain untested.

| Method | Test cars / 186 | Additional cars / 300 | Bicycles / 257 |
|---|---:|---:|---:|
| Fixed coordinate | 5 | 0 | 22 |
| Earlier L1 feature 1593 | 3 | 7 | 17 |
| Single prototype, directed | 2 | 5 | 12 |
| Linear, center alone | 7 | 5 | 8 |
| Linear, pooled | 3 | 6 | 12 |
| **Linear, directed** | **10** | **13** | **15** |
| Linear, directed with fifth view | 16 | 18 | 12 |
| Supervised votes, directed | 22 | 22 | 16 |
| Supervised votes, directed with fifth view | 28 | 31 | 21 |

Unless marked, rows use four views. The original car and bicycle tests score the previously selected vehicle. The 300 additional frames accept any annotated car wheel. Compare methods within each column. All three sets have now been examined. Treat them as regression sets for future iterations.

- **Directional evidence.** Against pooling, the four-view linear model gained 7 cases and lost 0 on test cars, then gained 8 and lost 1 on the additional cars. Exact paired p-values were 0.0156 and 0.0391, unadjusted for multiple comparisons. Evidence against center alone was weaker. Bicycle accuracy was 5.84%, below the 6.14% expected after reassigning predicted points across images.
- **Coverage.** Four views provide 4,100 sites. No site touched a wheel mask on 25 test cars, 57 additional cars and 4 bicycles. An exploratory 288 px view added 7,921 sites and reduced those counts to 8, 23 and 0. It also sampled the original photo directly while the other views passed through a 192 px square. More candidates, finer detail and a different resampling path changed together.
- **Orientation check.** Reversing every offset without retraining reduced supervised hits from 22 to 5 and 22 to 9 on the car sets. Bicycle hits rose from 16 to 19. The car model uses orientation, but the result does not establish a category-independent part.

## Implementation map

All paths below are relative to the extracted `wheel_relations/` directory.

| Work area | Files and constraints |
|---|---|
| Inputs and splits | `groups.json`, `split.py`, `dataset.py`, `source_sha256.json`. The 2,101 source IDs and exact image hashes were distinct. Near-duplicates remain possible. |
| Frozen features | `encode_cpu.py`, `encoder.npz`, `vocabulary.npz`. CPU replay matched all 501 earlier L1 peak coordinates. |
| Spatial tables | `relations.py` contains `learn()`, `links()` and the NumPy reference `blocks()`. Fitted tables, normalizers and prototypes live in `learned.npz`. Offsets use (dy, dx). Predictions use (x, y). |
| Readouts | `model.py` and `readout.npz` hold the primary experiment. `hough.py` and `hough.npz` implement the separately supervised comparison. |
| Controls | `consensus.py` aligns scale maps. `reverse.py` flips directions. `fine.py` adds the fifth view in a separate process. It sets the view configuration before imports. |
| Evaluation | `metrics.json`, `verdict.json`, `coverage.json`, `fine_results.json` and `reversed.json`. `audit_peaks.py` records the terms and centering bias in `details.json` for score reconstruction. Maximum observed error was 4.22 × 10⁻⁹. |

**Implementation trap.** If `votes_native.so` exists, `fast.py` uses the C++ implementation. Its ring sizes and dimensions are hard-coded. Start a new geometry experiment in the NumPy path. Update `fast.cpp` and rerun parity tests before enabling the accelerator. Version caches when changing input geometry. Several scripts reuse existing files or overwrite results.

## Next experiment to run

**Question.** Can neighbors predict a common parent position and scale better than fixed offsets at the same candidate budget?

1. Freeze source splits, the L0/L1 vocabulary and the 58-mask readout budget. Choose a new held-out set before tuning. Add verified wheel-free frames if evaluating detection or abstention.
2. Give every arm identical full-frame views, resampling, center positions and candidate counts. Include center-only, direction-pooled and fixed-direction controls. First separate the effect of bypassing the 192 px resize from the effect of extra sites.
3. Learn a distribution over relative scale and displacement for recurring feature pairs on the discovery images. Accumulate votes for a shared parent position and scale. Keep the source IDs, transforms, support counts and signed contributions for every winning hypothesis. Defer orientation fitting until the scale comparison is interpretable.
4. Measure paired mask hits, unreachable masks, hits conditional on reachability, transfer to bicycles, runtime and model size. Break down results by target area. Compare against shuffled scale assignments and the strongest matched fixed-scale control.
5. Advance the representation if the improvement repeats on untouched scenes at matched coverage and survives the controls. Require a separate generation test before integrating with the renderer. If gains come only from denser sampling, retain the simpler grid change.

## Earlier work worth keeping

- `part_discovery.zip` and `part_atlas.html` trace the hierarchy to its child IDs. The small ImageNet probe rose from 9.254% to 10.994% top-1. Using it to break ties in the archived ensemble moved 66.404% to 66.394%. The stronger classifier remains unchanged.
- `heuristic_pipeline.md` and `linear_attention_experiment.zip` cover the direct-generation design and COCO comparison. Linear attention did not improve the earlier generation proxy. Preserve direct synthesis and inspectable contributions as design goals.

The relationship experiment ran locally on CPU. The earlier temporary RunPod worker was deleted. No paid compute is needed to inspect or replay the supplied model.

**Reference archive SHA-256**  
`13f39a0d14edb09c36de5914163c8ab40528d2ea97e97afec1cdd620763fd985`
