# Learning which joint carries the other

A parent movement carries every part below it. A child movement leaves its ancestors alone. To discover that relation, observe one movement at a time and compare which surface samples moved. The nested sets give a proposed order for applying the movements together. The order matters because rotations about different axes generally do not commute.

**On six held-out robot models, the inferred order cut moving-point error from 46.9 to 22.7 mm versus adding the same movements.** Four trees were entirely correct. Two had the first two joints reversed. Asking for one more depth image per robot resolved both errors in a follow-up on these same examples.

[Original protocol](PROTOCOL.md) · [Fitted commands and measurements](../run/tree_results.json) · [Extra observation decisions](../run/tree_probes.json) · [Follow-up results](../run/tree_recheck.json) · [RGB-only comparison](../run/tree_rgb.json)

![Per-robot errors in millimeters](errors.png)

A [follow-up on passive motion](../passive/README.md) removes isolated controls. The [revised renderer](../motion/FRONT.md) is available with `python -m tree.replay` by adding `--renderer front`. The original renderer remains the default for reproducing the results below.

The [transfer study](../transfer_pose/README.md) reuses the earlier calibration to read simultaneous motion and test physical edits on new trajectories.

## What went in

The two-position [ArtGS study](../joints/README.md) could only test a single moving group. Here [capture.py](capture.py) uses the existing URDF assets packaged with [PyBullet 3.2.7](https://pypi.org/project/pybullet/3.2.7/) to vary several joints independently. The simulator provides observations and evaluation targets. The learned generator receives no URDFs, link dimensions, action angles, joint types, semantic labels or meshes.

- Each arm has three anonymous controls. Each quadruped has a chain of three and a separate movement of another leg. Control order is shuffled. Only the selected controls can be discovered. The simulator sets kinematic poses without testing dynamic stability or self-collision.
- Give the fitter one rest position and one isolated change per control, each seen by the same eight calibrated depth cameras. That is 32 depth maps for an arm and 40 for a quadruped. Rest RGB provides appearance after fitting. These are sufficient examples in this setup. No lower bound was tested.
- Develop on KUKA and A1. Apply the same procedure to six new assets. Each gets its own calibration. Withhold three simultaneous control vectors, including fractional settings, and three different cameras for every test robot. Score 54 generated images. The independent unit for uncertainty is the robot. Several share similar designs.
- Ground-truth link ownership, rigid transforms and target images enter scoring only. For each original point on an affected simulator link, measure the Euclidean distance to its true new position. Compute per-robot means and weight robots equally. Images are 128 × 128. Foreground error averages absolute RGB differences on the reference object. Repaint each group pink and measure overlap of visibly changed pixels with its target links. A change needs a difference of 32 or more in any channel. Exclude empty unions.

## What gets written into the latent space

[Fit](fit.py) unprojects depth, samples a 6.25 mm grid and rounds retained coordinates to millimeters. For each independent movement, find evidence of vacated space in both directions, compare up to nine rigid registrations using [the two-state solver](../joints/infer.py), and vote within 12 neighboring samples. Attach a control to the smallest larger group covering at least 60% of its moving points. Equal-sized groups never determine ancestry. Propagate missing child samples up the selected chain.

The saved files in `run/tree_*_fit.npz` contain six signed 16-bit integers per control, raw and repaired memberships, parent pointers, overlap fractions, registration costs, candidate choices and the hash of the original points. A command costs 12 bytes **in addition to** the masks, structure and appearance. The [program](program.py) applies fractional screw motions deepest first. Its [shared decoder](../motion/resolve.py) uses the same six-byte point representation as the object and uCO3D experiments. It projects quantized samples into the requested camera. There are no pasted image layers.

For example, on xArm the first two groups covered roughly 90% of each other. Ranking by group size produced A → C → B from the base out. The additional observation favored C → A → B. Play B first, then A, then C. The learned command for B is `[-7,455,1,-414,-7,101]`. The first three entries describe an axis-angle vector in tenths of a degree. The last three give translation in millimeters. The three sliders specify fractions of each measured movement.

## Results and failures

| Application rule | Moving point error, mm ↓ | Foreground RGB error ↓ | Silhouette IoU ↑ | Edit IoU ↑ |
|---|---:|---:|---:|---:|
| No motion | 124.9 | 28.04 | .503 | .125 |
| Each point belongs to just its deepest control | 80.5 | 22.97 | .550 | .198 |
| Add displacements on the repaired masks | 46.9 | 18.48 | .576 | .293 |
| Apply controls in reverse order | 38.5 | 18.88 | .594 | .295 |
| Smaller raw groups first | 24.0 | 14.93 | .627 | .394 |
| Inferred parents and repaired masks | **22.7** | **14.93** | **.631** | **.401** |
| Follow-up with one additional depth map | 10.9 | 14.18 | .645 | .423 |

**The primary structural gate failed.** All six robots improved over addition and the average reduction was 51.6%, but only 16 of 22 parent assignments including roots were correct (72.7%, below 75%). Average 3D group IoU was .796. Only .064% of stationary samples were activated. The paired 95% bootstrap interval for the error reduction over addition was 6.4–48.9 mm.

The image gate passed against addition on all six. The simpler size rule was competitive. Ancestor repair reduced point error by 5.3% against that rule, just clearing the 5% threshold, with a paired interval of −0.2 to +3.6 mm. RGB error was 0.008 worse on average. The evidence for a benefit specific to explicit repair is weak. Thin limbs look too thick, fine detail blurs and edits spill beyond the intended surfaces. Vision 60 appears upside down in its native frame. This is synthesis of new poses of observed subjects. It does not generate previously unseen robot designs.

### One more observation

After inspecting the failures, [propose](probe.py) a swap of the parent and child with the highest mutual overlap. Activate those two controls together. Choose the existing camera with the largest average predicted separation transverse to the viewing axis. Ask for **one depth map** of that new pose. For each candidate order compute the mean distance from observed points to predicted surfaces, clipping at 60 mm. Keep the lower score. All test cameras and all three scored pose combinations stay out of this decision.

Only xArm and Vision 60 changed. Their errors dropped from 70.4 to 8.2 mm and 16.8 to 8.2 mm. The other four stayed unchanged. All six trees matched after the extra observation, but this was a diagnostic on reused robots. The interval for mean improvement over the original includes zero. Vision 60 silhouette IoU slightly worsened. A fresh confirmation should include branched mechanisms, unrelated object families and a fixed-camera control for that single additional image.

### What RGB alone could do

A [separate screen](rgb.py) uses only fixed-camera RGB frames with constant backgrounds and isolated controls. Mark rest foreground pixels changing by more than 16 in any channel and apply the identical nesting rule on concatenated 2D masks. One camera recovered 15/22 parents and three exact trees. Two, four and eight cameras produced the same aggregate counts. Marking only pixels that became background reached 13/22 with one camera and 15/22 with eight. These controls predict ancestry alone. They do not recover metric transforms. A [parallel study on the original household objects](../joints/PHOTO.md) tests calibrated RGB moving-region transfer to new cameras.

## Reproduce

From `latent_programs` on Linux x86-64, use Python 3.12 for inference and scoring. The simulator uses a separate Python 3.11 environment for the available PyBullet wheel. Use DejaVu Sans for the chart.

```bash
python -m pip install -r joints/requirements.txt
uv venv --python 3.11 cache/rigvenv
uv pip install --python cache/rigvenv/bin/python pybullet==3.2.7 numpy==1.26.4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
robots="kuka a1 panda xarm aliengo laikago cheetah vision"
cache/rigvenv/bin/python -m tree.capture $robots
python -m unittest tree.test_tree
# Optional refit, replacing the saved parameters
# python -m tree.fit $robots
python -m tree.evaluate
python -m tree.probe request
cache/rigvenv/bin/python -m tree.capture --probe $robots
python -m tree.probe
python -m tree.recheck
cache/rigvenv/bin/python -m tree.capture --rgb $robots
python -m tree.rgb
python -m tree.plot
python -m tree.viewer --probe
python -m tree.replay '{"model":"xarm_probe","action":[0.45,0.9,0.7]}' --highlight B --yaw 125
```

Open `cache/tree/viewer.html` offline. Compare xArm with xArm · extra view. Select a control letter to show the points it carries. Use **Copy JSON** to supply the command to [replay.py](replay.py), which writes `cache/tree/replay.png` and `cache/tree/replay.json`. The viewer draws points directly for responsiveness. The comparison sheet in `cache/tree/examples.png` and the replay use the scored decoder. Source assets, captured frames and compiled colored clouds remain local.

One eight-vCPU Runpod job fit all eight parameter sets. Only the sensor archives and fitting code went to the worker. The upload and retrieved archive passed SHA-256 verification. At $0.28/hour, creation to confirmed stop took under 136 seconds, about **$0.011** at list price. This is an estimate. The worker had a nine-minute automatic deadline and stopped early. Data generation, development checks, scoring, the RGB screen and the follow-up used local CPU. No GPU was needed.
