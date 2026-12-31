# Action annotations and image provenance

Use only the **training** release of [V-COCO](https://github.com/s-gupta/v-coco/tree/489cc4db74f2f10ab4b134f67da3874afbf245ab), pinned to commit `489cc4db74f2f10ab4b134f67da3874afbf245ab`. Both files below were fetched and checked independently. No V-COCO validation or test files were used in this audit.

| Source | Bytes | SHA-256 |
|---|---:|---|
| [vcoco_train.json](https://raw.githubusercontent.com/s-gupta/v-coco/489cc4db74f2f10ab4b134f67da3874afbf245ab/data/vcoco/vcoco_train.json) | 3,135,892 | `2267afe7adc0a6c3e8ac90fb35f6d3a5bd5cd3c7edebf0622d0cbb7a67fddf19` |
| [vcoco_train.ids](https://raw.githubusercontent.com/s-gupta/v-coco/489cc4db74f2f10ab4b134f67da3874afbf245ab/data/splits/vcoco_train.ids) | 17,251 | `9dfbf2164ad2ca6fe0d6efaf48b9cb7e2a95ecc76730d956b8cef22619cb800d` |

## Mapping actions to masks

The [original extraction code](https://github.com/s-gupta/v-coco/blob/489cc4db74f2f10ab4b134f67da3874afbf245ab/script_pick_annotations.py) used COCO 2014. For this training split, all 2,533 image IDs and all 7,387 distinct nonzero annotation IDs matched the existing [COCO 2017 training metadata](../regions/DATA.md), using only `annotations/instances_train2017.json`. Every agent was a person (category 1), every linked instance belonged to the expected image and the set of image IDs in each action matched the train ID file. This is a metadata check. Validate dimensions again when retrieving photo bytes.

- The JSON contains 26 action records, each with 3,932 agent rows. Join `ann_id` to the COCO instance ID and `image_id` to the photo ID. An agent can perform multiple actions. Keep `label == 1` for positive examples.
- The [official reader](https://github.com/s-gupta/v-coco/blob/489cc4db74f2f10ab4b134f67da3874afbf245ab/vsrl_utils.py#L40-L49) uses role-major order. For row `i`, role index `j`, and `n = len(ann_id)`, read `role_object_id[j*n + i]`. Column zero equals the agent ID. Index remaining columns by `role_name`. For example, hit lists instrument before object and eat reverses that order. Zero indicates a missing role. Four actions have only an agent.
- Group by source photograph before any split. Intersect with the [region selection rule](../regions/fit.py) for image-level eligibility, keeping only non-held-out photos with COCO license IDs 4, 7, 9 or 10. Only IDs 4 (368 photos) and 7 (six photos) occur after filtering. This leaves one positive point-action link, so support is uneven.

| Measure | Train release | After photo eligibility |
|---|---:|---:|
| Photos | 2,533 | 374 |
| Agents | 3,932 | 615 |
| Positive agent–action rows | 11,325 | 1,726 |
| Positive rows with at least one nonzero additional role | 6,192 | 909 |
| Positive rows with all additional roles filled, excluding agent-only actions | 5,918 | 867 |
| Nonzero additional role links, counting roles separately | 6,408 | 940 |

The full training split has 3,616 distinct linked target IDs. A target may also occur as an agent. Counts precede any polygon, quality, category or size restrictions. These are human-supervised links and do not measure the ability to infer an action from unseen images.

## Credit and redistribution

Credit [Gupta and Malik, Visual Semantic Role Labeling (2015)](https://arxiv.org/abs/1505.04474) and [Lin et al., Microsoft COCO (2014)](https://arxiv.org/abs/1405.0312). The [V-COCO repository license](https://github.com/s-gupta/v-coco/blob/489cc4db74f2f10ab4b134f67da3874afbf245ab/LICENSE) is MIT for software and documentation, © 2016 The Regents of the University of California. The reader has a separate BSD notice. No separate V-COCO annotation redistribution grant was verified. Keep source files in the private cache and preserve applicable notices. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) cover COCO annotations under CC BY 4.0. Photographs and crops retain their individual Flickr terms. Keep provenance and verify rights and creator credit before sharing identifiable examples.
