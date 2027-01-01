# Small figures, analog clocks, laptops and bottles

[The eighth inventory audit](../run/shared_vocab/upright.json) starts with three operations. Move a clock while leaving the next dial alone. Move a rider with their head and legs. Lift one bottle from a row. Each object and part must have its own measured location in the same editable scene.

## Results

| Local inventory | [Previous](STANCE.md) | Updated at 160 pixels | With the extra 320 pixel search |
| --- | ---: | ---: | ---: |
| Photos without any visible name among 4,932 | 3,038 | 3,016 | 2,995 |
| COCO proposals | 1,313 | 1,352 | 1,400 |
| One-to-one box matches among 33,078 | 748 | 787 | 815 |
| Visible mask matches among 33,078 | 651 | 689 | 713 |
| Photos with at least one box match | 586 | 616 | 636 |
| Photos with all non-crowd boxes matched | 51 | 57 | 57 |
| Box matches among 240 objects in the original 35 | 32 | 33 | 33 |
| Mask matches among those 240 | 28 | 29 | 29 |
| Strict supplemental matches among 441 | 25 | 26 | 26 |

The [same-class matching protocol](COVERAGE.md) requires at least 0.5 overlap by intersection over union. Final box recall is 2.46% and precision is 58.2%. Visible mask recall is 2.16% and precision is 50.9%. The integer latent replay scores 816 and 710 respectively. The corrected replay has no detection credit. These measurements come from repeated development on this inventory. They do not estimate performance on an independent collection.

Forty-three previously blank photos gained a name. Of those, 32 have a box match and 33 have a mask match. Every previously matched instance retains its match in the final pass. There are still 585 proposals without a box match. The 24 busy scenes in the [omissions review](OUTLINES.md) still have only 4 of 239 regions matched. All 36 supplemental group regions remain pending. Thirty of the 331 COCO crowds have some same-class overlap and one has at least half its mask covered. No crowd is certified complete.

## Where the encoder lost people

* The silhouette search could emit two overlapping bodies for the same skier. A later head proposal was suppressed because a body already occupied the space. [Contour reconciliation](contour_heads.py) now checks an independently measured crown against the upper contour, alignment at three scales, orientation and fit. It cuts the narrow tip at the neck when possible. A single measured head can support only one outline. In 93120 an initial version attached the center child's head twice and lost a mask. The shared claim now preserves all three children.
* The standard 160 pixel working image loses small heads. For the 2,932 local originals, [the additional pass](distant_shape.py) uses six small head diameters on a 320 pixel grayscale image. It requires shoulders, both flanks, a stance, a consistent vertical direction and an open chin. The remaining 2,000 photos have only the smaller input. No extra evidence is inferred from enlarging it. There are 48 extra figures in 42 photos, adding 28 box and 24 mask matches. Riders in 92363 both pass. Their horses are missing.
* The first joint run gained 66 box matches and lost four previous masks. Three masks were lost when smaller proposals obscured larger people. Small figures now go behind earlier people. The small head and leg centers of a figure confined to an existing torso indicate a possible clothing detail. This check removes the extra figure on the tie in 99410. The tie remains unidentified. Lettering in 87958 still passes as a person.

Two reviewers marked 317 head centers on 90 shuffled full frames, including 66 likely changes, 10 competing proposals and 14 controls. Centers must fall within 35% of estimated head width and the widths must agree within a factor of 0.60 to 1.50. Of 119 predicted heads, 86 match, up from 39. The new connected silhouettes match 18 of 23 and small figures match 29 of 48. Small spectators, repeated exposures and partially obscured heads are uncertain. We still miss 231 of the marked heads.

On the 79 surveyed frames with original pixels, the small-figure search alone matched 49 of 71 proposals before integrating other rules. Downsampling to 160 and enlarging again gave 28 of 38. A horizontal reflection gave 37 of 58, blur 45 of 62 and turning the image upside down gave zero proposals. An earlier attempt at learning an upright score compared 6,330 upright candidates with 5,801 candidates on reversed frames using the first two inventory splits excluding the original 35. It had no access to COCO labels during fitting. On the next splits a weighted combination of body features and the existing shape score matched 38 masks among the first 150 remaining candidates. The shape score alone matched 49. The learned score stays out of inference.

## Objects and their parts

* [Clocks](timepiece_shape.py) use an elliptical rim, radial marks and a central pivot. In 99443 two oblique faces account for the apparent shoulders and veto a false person. The 24 proposed clocks match 21 boxes and 20 masks among 247 targets. A reviewer marked 28 centers and 45 visible hand tips across 22 detection photos and five controls. All 24 pivots passed within two pixels or 15% of the major diameter, whichever is greater. One-to-one matching within 15 degrees gives 36 of 43 hands, 35 after rounding and four after a 90 degree control rotation. These measurements do not establish the hour or minute. Some outer cases, including 13473, extend beyond the identified dials.
* [Laptops](notebook_shape.py) require a projecting deck below a display. Five of ten also have evidence of a keyboard. All ten match both a box and a mask among 263 targets. This includes 44138 and 3823. The display in 3823 passes the supplemental check at 0.516 overlap. Its other display is missing. Blur admits a folding phone, and increased brightness admits a bus and a window.
* [Repeated bottles](bottle_row_shape.py) use narrow necks, shoulder changes and aligned bodies. Eight of ten new proposals match both measures in two kitchens. Some bottles in 25907 extend beyond their intended boundaries. All ten survive reflection and a 10% brightness increase. Blur removes all ten. Six false positives on blurred images suggested testing the center through the shoulder when the flank is obscured. This veto was developed on the controls. The two examples offer limited evidence of transfer.

## One manual control

The upper face and its hand should move together. Removing the parent from the hand should leave it fixed. The second clock acts as an independent control. Coordinates use the common 256 unit scene.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "clock", "form": "frame", "outline": [30,38,98,38,98,106,30,106]},
    {"role": "clock_face", "form": "paper", "parent": 0,
     "outline": [34,42,94,42,94,102,34,102]},
    {"role": "clock_hand", "form": "detail", "parent": 1,
     "outline": [62,72,62,48,66,48,66,72]},
    {"role": "clock", "form": "frame", "outline": [154,140,222,140,222,208,154,208]},
]}}
moved = lib.edit(z, "clock face", move=[16,8])
before, after = lib.expand(z), lib.expand(moved)
```

The automatic checks displace the left clock of 99443, the laptop of 48475, the center bottle of 88192, the head alone in 43071 and the left rider of 92363. Each move checks all affected and unaffected transforms. The decoded shapes remain schematic.

## Reproduction and limits

Follow the [inventory protocol](COVERAGE.md#reproduce-the-audit) with the same caches, then run the checks below. The audit retains the fixed working frame for matching and uses the original only for the second search. The ordinary observer can process the full original for other measurements too. In a separate check on 55 photos the observer at 160 pixels agreed exactly with 53 standard latents and all named role sets. Using the largest available input gave 44 identical latents. Four gained extra background or plant roles, including a spurious canopy in 99410. The inventory figures describe the structural audit path.

Long runs reused unchanged measurements. A fresh integrated three-mode check covered 247 photos. A second check after adjusting the clothing test covered all 120 frames with a fine-scale candidate and a proposed person. The JavaScript compiler checked 5,604 automatic bindings and 33,850 corrected bindings in separate archives.

```sh
python3 -B -m shared_vocab.audit_profiles "$out" --upright
python3 -B -m shared_vocab.audit_hands "$out"
python3 -B -m shared_vocab.review_parts "$out/automatic.zip" "$out/additional.json" --sample omissions24
python3 -B -m shared_vocab.review_parts "$out/automatic.zip" "$out/aircraft.json" --sample wing_review
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```
