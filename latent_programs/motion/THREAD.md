# One click across eight observations

A 16-byte trajectory kept **31.79% of the tint change** near the same visible surface on 16 new MOVi-E scenes. Direct flow kept 30.22% and chaining adjacent observations kept 31.03%. The [route consensus](thread.py) improvement over chaining was uncertain. **Use chaining as the simpler baseline.** Moving surfaces remain difficult, and the color gate failed to hide and restore an edit in any of six new opportunities.

## What the decoder reads

The [previous experiment](CROSSING.md) selected a new group for each query. Here, a click at frame 3 binds **64 fixed point IDs** for the entire clip. The encoder sees only that click and 128 × 128 RGB at frames 0, 3, 7, 9, 13, 15, 19 and 21. It writes eight half-pixel xy pairs, each encoded in two bytes. Each pair selects the eight closest points in its observation from the [packed 16,384-point scene](strip.py). The shared renderer moves the points and weights them by time. The same signed tint applies at frames 5, 11, 17 and 23. Only the last query extrapolates beyond the observations.

The fixed-screen control repeats the click coordinates. Direct DIS optical flow links frame 3 independently to each observation. Chaining composes neighboring flows. Consensus considers every chronological path to each later observation and penalizes round-trip errors, boundary clipping, long jumps and color disagreement. It selects an actual path whose endpoint is close to the other likely endpoints. Each [evaluation record](thread_eval.py) stores the chosen routes, weights, spread and addresses. A separate [patch tracker](thread_patch.py) searches paths with flow, velocity and global template proposals.

## Where the tint lands

[Protocol](THREAD_PROTOCOL.md) · [Pilot](../run/motion_thread_pilot.json) · [Pooled study](../run/motion_thread_study.json) · [New scenes](../run/motion_thread_fresh.json)

The [evaluation harness](thread_truth.py) simulates 12 interior foreground clicks per scene, spreading them across instances and reserving half for dynamic instances when available. Simulator poses and depth project each original surface point into every view. Visibility requires the same instance and radial depth within 2% at the nearest pixel. A definite blocker requires a different foreground instance more than 2% closer. These annotations stay on the scoring side.

The primary measure is the fraction of absolute RGB change within six pixels of the projected point **and** on its original instance, averaged over visible queries at 11, 17 and 23. Frame 5 still heavily weights the click observation. A peak change below 8 summed RGB levels scores zero. A local hit requires at least 8 inside the target region. Each eligible scene has equal weight. Intervals use 10,000 paired whole-scene bootstrap samples with seed 412 and no multiplicity adjustment.

| Test shards | Scenes | Later visible queries | Screen | Direct | Chain | Consensus | Patch |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6, pilot | 15 | 311 | 18.23% | 32.17% | 33.81% | 35.45% | 34.57% |
| 7 and 9, study | 32 | 749 | 18.09% | 28.05% | 33.62% | 33.91% | 28.61% |
| 10, new | 16 | 389 | 19.72% | 30.22% | 31.03% | 31.79% | 30.93% |

The pilot selected consensus. Its 17.22 percentage point gain over screen cleared the two-point threshold. The pooled study cleared both required lower bounds against screen and direct, with no mean loss against chaining. That allowed one new shard with scene IDs disjoint from shards 0–9. The new gains in percentage points were **12.07 [8.41, 15.83]** over screen, **1.57 [0.28, 2.90]** over direct and **0.75 [−0.70, 2.46]** over chaining. The last comparison failed the criterion for added complexity.

On the new scenes, consensus localized 53.59% of change on nominally static surfaces and just 4.16% on dynamic ones. Chaining reached 51.43% and 5.19% respectively. Among 96 clicks visible in all four queries, the scene-averaged rate of hitting all four was 72.57% for consensus and 72.16% for chaining. A hit can coexist with substantial spill.

## Does an edit disappear and return?

Two tests distinguish reacquisition from suppression. The first measures the first visible query after a definite blocker **at an intervening source observation**. Consensus local share reached 17.68% on 13 pilot returns, 19.96% on 32 study returns and 28.99% on eight new returns. The new sample covered only eight scenes, below the required ten, and the gain over direct was uncertain at 0.88 points [−11.03, 11.46].

The second test requires a quiet **held-out blocked query** followed by a local hit at the first visible query. Only the latest blocked query before that return counts, once per click. Ungated consensus leaked on every blocked query. The [follow-up gate](THREAD_GATE_PROTOCOL.md) matches the eight RGB5 samples per observation one-to-one against the click observation, minimizing absolute RGB distance. It interpolates the mean mismatch, holds the last value for extrapolation and hides the edit above 35 levels. [Code](thread_gate.py) · [Scoring](thread_gate_eval.py) · [All cues and outcomes](../run/motion_thread_gate.json)

| Stage | Blocked queries | Visible hits, always → gated | Rejected at 93% visible recall | Clean returns | Perfect suppression ceiling |
|---|---:|---:|---:|---:|---:|
| Pilot | 100 | 72.38% → 69.88% | 37.87% | 0/8 | 6/8 |
| Study | 109 | 72.44% → 65.52% | 18.21% | 1/23 | 13/23 |
| New | 13 | 62.37% → 60.01% | 14.29% | 0/6 | 4/6 |

The gate evaluates all four queries. On new scenes its rejection matched both mean color and distance-ordered comparison, with an uncertain advantage over random rejection of 7.29 points [−7.00, 35.86]. Visible hits fell by 2.36 points, exceeding the allowed two. Even perfect suppression leaves two missed returns because the underlying edit misses the visible target. Keep the gate experimental. The addresses track sampled appearances, with no evidence here for learned part boundaries, persistent identity across clips or reusable 3D motion.

## Reproduce and inspect

Run from `latent_programs`. Evaluation uses the checked-in reports for prior IDs and digests. A clean cache also needs earlier shards for the disjointness checks. This round downloaded only shard 10, **136,594,088 bytes**. Parallel CPU evaluation added **$0 in Runpod charges**. No training, new weights or benchmark runs were required.

```bash
python -m pip install -r joints/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
grep -h '^    ' motion/THREAD_PROTOCOL.md motion/THREAD_GATE_PROTOCOL.md | sha256sum -c -
python -m motion.thread_eval pilot
python -m motion.thread_eval study
python -m motion.thread_eval fresh
python -m motion.thread_gate_eval
python -m unittest discover -s motion -t .
python -m motion.thread_replay cache/motion/thread/10_15.hlm 5e155e325e705c8056935599489b4c9d --matched
python -m motion.thread_replay --gallery
```

[Replay](thread_replay.py) requires only the packed scene and trajectory. Omit `--matched` for the primary ungated rule. Open `cache/motion/thread/replay/frames.png` and `trace.json` for the four renders, point IDs and gate decisions. The separate `gallery.png` uses cached references for four examples selected after scoring. In scene `10_15` at frame 11 the local share rose from 0.1% with direct flow to 72.2% with consensus. In `10_08` at frame 17 it fell from 18.1% to zero. The same address in `10_10` leaked through a blocker at frame 11 and reached 56.5% local share when visible again at frame 17.
