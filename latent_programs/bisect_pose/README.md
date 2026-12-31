# Find the missing level

[Open the offline inspector](../run/bisect_pose/inspect.html) · [See the four zebra programs](../run/bisect_pose/zebras.png) · [Compare the swaps](../run/bisect_pose/comparison.png) · [Protocol](PROTOCOL.md) · [Run log](../run/bisect_pose/ledger.json)

**The decoder can show a grazing zebra. The ordinary program sometimes
gives it a striped fragment.** In this case the failure is already
visible in the support and material inferred for a selected pose.
A separate problem concerns edit behavior. Even perfect recovery of
the pixels leaves the grouping of cells ambiguous.

## Reproduce the counterexample

Run the commands below from latent_programs, or create the independent
bundle with `python3 -m bisect_pose.bundle diagnostic.zip`. The package
contains Python inference code, weights, a browser editor, examples
and results. Open inspect.html locally in a current browser. Choose
**Set all**, then turn switches off individually. For manual edits
choose group 3 for the lower subject. Select **Parent group** or
**Move region**, adjust X and Y and save JSON. The page decodes each
program locally. Editing requires no source images or scoring code.

```bash
python3 -m bisect_pose.write zebra --out ordinary
python3 -m bisect_pose.write zebra --swap 11 --role lower --out lower
python3 -m bisect_pose.write zebra --swap 11 --out both
python3 -m bisect_pose.write zebra --direct --out written
python3 -m discovery.editor --state written/state.json --png replay.png
```

All four run the same 256 pixel decoder. The default prompt is
“a red zebra above a blue zebra” at seed 1049. The directly written
program uses existing learned cells and links. It sets the two parent
centers to (128,69) and (128,187), scales to fit, assigns red and blue
pigments with local shading, and writes a pale gradient. It bypasses
the text planner. No zebra geometry is drawn by hand. The pose
library and motif and codec weights are part of the model.

| Program | What changes |
|---|---|
| [Ordinary](../run/bisect_pose/states/zebra-00.json) | The text planner draws zero-based pose indices 1 and 3. |
| [Lower only](../run/bisect_pose/states/zebra-lower.json) | Replace the lower pose with index 0. The upper subject, scene, transforms and paint algorithm are identical. |
| [Both](../run/bisect_pose/states/zebra-11.json) | Both subjects receive pose 0 with ordinary seeded variation. |
| [Written](../run/bisect_pose/states/zebra-written.json) | Use the [direct writer](scene.py) on the first learned pose, with explicit placement and material. |

### Inside the pose

We selected the zebra and the **negative bird example** visually
after the full 80-word sweep. Swapping in pose 0 makes the bird
worse. A fixed preference for pose 0 would fail. In 46 of the 160
subject slots it was already the ordinary choice. See the [protocol](SUPPORT.md),
[indices and support overlap](../run/bisect_pose/support.json) and
[all crossed renders](../run/bisect_pose/support.zip). The first digit
replaces opacity and region IDs. The second replaces RGB, motif, gain
and uncertainty. Positions are recentered on the selected outline.
Off-support appearance can be unrelated to the object.

For the lower zebra, [replaying registration](trace.py) recovered every
stored opacity. The ordinary outline already lacks leg separation.
Changing only the shape weights to equal thirds leaves 95.5% overlap
with that outline. We then kept the **same three inputs**, including
reflections, and [crossed the registration leader and the weighting
order](ANCHOR.md). See [all nine outcomes](../run/bisect_pose/registration.png).
Giving C priority in the blend recovers much more recognizable legs
across all three registrations. With A still leading registration,
the [alternative latent](../run/bisect_pose/states/zebra-order-02.json)
changes only the lower program. This rotates all three priorities
together. It does not isolate one scalar coefficient.

| Contribution of C, observation 75778 | Ordinary | Alternative |
|---|---:|---:|
| Signed shape evidence | 16% | 62% |
| Broad color | 19% | 54% |
| Middle band | 15.3% | 62.1% |
| Fine band | 15.2% | 62.2% |

The [32 combinations per word](BANDS.md) keep the three registered
observations fixed. Each switch changes the source order at the given
step, then recomputes dependent fields. Mean absolute channel error
is measured on the union of the two lower silhouettes **against the
selected alternative**. It measures how the output changes, not
whether a picture is correct.

| Enabled changes | Error out of 255 |
|---|---:|
| None | 35.9 |
| All except shape | 33.5 |
| Shape alone | 25.2 |
| Shape, middle and fine | 8.0 |
| All except grouping and variation | 5.0 |
| All | 0.0 |

Both endpoints matched the independent replay exactly. See the
[weights and measurements](../run/bisect_pose/bands.json), [zebra
states](../run/bisect_pose/zebra-bands.zip) and [bird states](../run/bisect_pose/bird-bands.zip).
An improvement here does not tell the encoder which source to trust
on a new scene. A useful next test is whether a new view predicts
the missing contour before allowing a source to dominate either
geometry or detail.

## Prespecified prompt and controls

The first word alphabetically was [airplane](../run/bisect_pose/airplanes.png).
It already passes the color and ordering test at all four seeds.
Differences in exact positions and pose are not prompt violations.
At seed 1049 we crossed setting, placement, local template and color
assignment in all 16 combinations. Error on the written reference's
fixed subject area fell from 67.6 to 37.5 with placement, to 21.7
with the template as well, then to 6.2 with direct color. The final
setting change brought it to zero. The other orders are in the
[full scores](../run/bisect_pose/scores.json).

All 80 words at seed 1049 are shown in panels
[1](../run/bisect_pose/words-0.png), [2](../run/bisect_pose/words-1.png),
[3](../run/bisect_pose/words-2.png) and [4](../run/bisect_pose/words-3.png).
The [original renders](../run/bisect_pose/renders.zip) include both
directions of the color swap. The written programs pass 80/80
color and ordering checks despite many incoherent subjects. Ordinary
programs passed 78/80. The lower frisbee and upper laptop missed.
The [color follow-up](COLOR.md) tested 240 additional draws. Ordinary
assignment passed 236, stronger swatches 239, full coverage 240, and
the limited blend change 239. The last missed bus at seed 5821.
The limited change altered 5,331 cells on 15 of 640 subjects, including
2,434 cells previously left alone. Covering markings can artificially
raise this score. Neither change is enabled by default.
[Scores](../run/bisect_pose/color.json) · [Changed renders and baselines](../run/bisect_pose/colors.zip)

## RGB back to editable cells

There is no full single-photo inverse here. The [pose probe](inverse.py)
supplies the original opacity, support and parent transforms, and
duplicates the same RGB sample for all three view slots. Of 836
airplane cells, 710 changed color, 441 changed motif and 755
changed gain. Of those motif changes 114 started at zero gain.
Some code changes have no visible effect.

| Input to real pose quantizer | Still error | After the same local edit |
|---|---:|---:|
| Native uncomposited material | 1.74 | 44.95 |
| Composited before final codec | 7.32 | 40.92 |
| Decoded RGB | 9.33 | 16.13 |
| Decoded RGB with original region links | 9.33 | 9.71 |

The [measurements](../run/bisect_pose/inverse.json) use fixed subject
areas for stills and their union before and after for edits. Native
material is clipped with transparent sites zeroed. Better RGB recovery
can coincide with much poorer link recovery. Splitting only the first
region selected at cell 144 gives [the same pixels](../run/bisect_pose/twin.png).
Moving it by (+12, −8) moves 196 rather than 385 cells and changes
6,938 output pixels relative to the other edit. A single frame
cannot determine which of these two edit behaviors was intended.

### One extra observation

We [froze predictions](../run/bisect_pose/predictions.json) from the
first move before scoring a distinct (−8, +12) edit. The click, true
parent transforms, opacity grid and observed displacement are given.
Patch differences vote on membership. The grouping itself is hidden.
Scores use the upper subject's before/after core union. Subtracting
the original frame separately for each program isolates the effect
of the edit. [Protocol](MOTION.md) · [Images](../run/bisect_pose/motion.png)
· [Intervals and per-word rows](../run/bisect_pose/motion.json) · [Every trial](../run/bisect_pose/motion.zip)

| Method | Selection IoU | Mean edit effect error |
|---|---:|---:|
| Single frame | 49.8% | 39.56 |
| Move every cell | 72.2% | 26.39 |
| Reversed motion cue | 27.2% | 48.23 |
| Observed movement | 91.4% | 17.39 |
| True binding with re-encoded appearance | 100% | 9.03 |

Error decreased against the still frame in 78/80 cases. Banana and
snowboard regressed. Relative to moving everything, mean improvement
was 8.99 byte units (paired 95% interval 6.73 to 11.41).
IoU was 91.2% on the original 64 and 92.5% on the other 16.
These are simulated selections of a large region. Physical part
identity, natural motion inference, general scene coherence and
the [visual minimum](../quality/PROTOCOL.md) remain open.

## Reproduction

Run from latent_programs. The [claims fit](../claims/README.md) provides
the learned poses. Only trace, anchor and bands require the original
observation caches. Precomputed layer states are included for editing.
[Checksums](../run/bisect_pose/hashes.json) cover the run directory.

```bash
python3 -m bisect_pose.probe
python3 -m bisect_pose.inverse
python3 -m bisect_pose.color
python3 -m bisect_pose.motion
python3 -m bisect_pose.motion --score
python3 -m bisect_pose.support
python3 -m bisect_pose.trace
python3 -m bisect_pose.anchor
python3 -m bisect_pose.bands
python3 -m bisect_pose.report
python3 -m bisect_pose.explore
python3 -m bisect_pose.check_browser
python3 -m unittest bisect_pose.test_bisect
```
