# Which labels come from which visual rules?

[Full measurements](../run/shared_vocab/harbor.json) · [Previous audit](ORCHARD.md) · [Independent label experiments](LABEL_RULES.md) · [Protocol](COVERAGE.md)

## Move an appliance with its window

From `latent_programs`, run this small hand-written scene to bypass recognition. Moving the microwave should also move its window and leave the book alone. Remove the window's parent index and repeat. Only the microwave should move.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "microwave", "form": "metal",
         "outline": [32,44,164,44,164,124,32,124]},
        {"role": "microwave_window", "form": "navy", "parent": 0,
         "outline": [40,52,124,52,124,116,40,116]},
        {"role": "book", "form": "paper",
         "outline": [12,168,92,168,92,196,12,196]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "microwave", move=[24, 8]))
```

Six edits to actual detected scenes check that every linked part moves by the specified amount and all unrelated transforms are unchanged. These include a microwave, a laptop, a whole toilet, a single footrest, one person and a sky patch. The decoded geometry remains approximate.

## How many labels?

Run `python3 -B -m shared_vocab.audit_roles /path/to/audit` with the automatic archive and errors.jsonl in the same directory. The two CSVs list the observed roles and the rule descriptions that generated them. The name inventory includes 34 COCO classes with zero proposals so omissions remain visible.

| Automatic RGB output across 4,932 photos | Count |
|---|---:|
| Named pieces, including repeated instances | 11,759 |
| Pieces attached to a parent | 5,005 |
| Distinct roles | 178 |
| Only roots / only children / both | 86 / 90 / 2 |
| Photos with any visible name / blank | 3,313 / 1,619 |
| COCO categories with any prediction and any joint hit | 46 of 80 |
| Rule descriptions / descriptions emitting several roles | 192 / 98 |
| Roles emitted under multiple descriptions | 60 |

The two mixed roles were cat_head and control_panel. A label can come from more than one measurement path. For example, the microwave rule tests two side-by-side regions with different internal variation, then checks for transitions delimiting the glass. It emitted nine microwaves, nine control panels and eight windows. The same control_panel label also came from other rules. Parent links describe motion and ownership. They cannot establish whether a role has its own visual detector. A description can be shared by several routines.

## Automatic localization

One prediction must match the same individual at box and visible mask IoU of at least 0.50 under separate one-to-one assignments. The unrounded default improved from 1,910 to 1,936 matches for 33,078 objects, with 3,386 predictions. Recall was 5.85% and precision 57.18%. Saved integer latents improved from 1,896 to 1,921. The new person in 99135 lost the box after rounding. Overall 6,760 misses come from absent classes, 19,379 from no proposal of the right class in that photo, 3,933 from too few proposals and 1,070 from localization or assignment. These counts classify errors under the current proposal counts.

| Default change tested separately | Photos changed | Added object predictions | New joint hits | Lost hits |
|---|---:|---:|---:|---:|
| Revisit upright groups | 24 | 25 | 14 | 0 |
| Slanted laptops and horizontal appliance panels | 14 | 14 | 12 | 0 |
| Recess and paired ledges near a drain | 3 | 0 | 0 | 0 |
| Background skyline | 60 | 0 | 0 | 0 |
| Together | 99 | 39 | 26 | 0 |

The original 35 had 46 of 240 joint matches, 45 after rounding. The next 35 previously blank photos had 2 of 732. Seven gained a name. The other 3,200 development photos and 1,662 reserved photos retain their earlier membership. The reserved photos gained five matches from eleven new guesses. Earlier development has seen these photos. None of the results here is a blind estimate of generalization.

Of 441 supplemental review regions, 92 matched an outline with the correct role and parent, 86 passed with visibility, and 85 passed with visibility after integer replay. The seven gains are four toilet parts in 49183, the microwave window in 57673 and skies in 57138 and 67178. The role mismatch between drain and toilet_drain remains. Of 331 crowds, 98 have any overlapping same-class predicted area and five reach half. The review has 209 clear, 108 uncertain and 14 mismatched groups. All remain outside the individual score.

## Why these rules changed

- **People.** In an earlier manual review of upright windows, 1,444 received a definite judgment. In five folds grouped by photo, adding nearby head and foot alignment to a local score raised average precision from 0.287 to 0.414. Including repeated measurements gave 0.423. This was a ranking diagnosis only. Among 60 unclaimed candidates the joint ranking gained 17 matches versus 12 for the original score. In photos without a prior COCO prediction it gained 10 versus 11. The deployed rule checks distinct horizontal sites and compatible heights. Without a previously identified person it also remeasures local head and body support. Earlier trials gave 9 gains in 15 guesses versus 9 in 33 when the extra check was disabled. Allowing these new figures in front of anonymous panels and field surfaces recovered three more matches in development. Two are in 99081. The rule still mistakes part of an elephant and roadside vegetation for people.
- **Appliances.** Requiring control-strip or hinge support removes many false boxes. A fixed laptop deck depth also worked in four development photos. Fitting depth improved 29161 but hurt 94846. A monitor stand in 80566 and a shelf in 101127 remain false microwave labels. Reflection, exposure and blur reduce transfer.
- **Parts.** An early base rule grew a toilet onto adjacent floor in 79080. Requiring a drain with paired ledges fixed that error. None of 9,807 mismatched parent and image combinations passed in development. The new geometry also appeared on 97569, outside development.
- **Sky.** The rule tests broken skylines, changes in haze and openings in foliage. Of 40 development additions, 39 survived horizontal reflection, 30 survived 95% brightness and one survived inversion. Row shuffling yielded none. Visual review of the other 20 found incomplete contours and an apparent wall or facade in 14244. Only two additions had corresponding supplemental references.

## Verification and scope

Every incremental scene was rescored. A fresh RGB run checked all 99 changes plus both sets of 35 and 44138, 159 unique photos in three modes. All agreed with the saved structural paths. The separate live Observer matched seven of twelve example latents exactly, eight in named geometry and eleven in joint target identities. The different target assignment in 100311 matters despite equal counts. Both automatic and reference archives compiled in the JavaScript runtime. Reference and review data enter scoring only. No experiments in LABEL_RULES.md contribute to these counts.
