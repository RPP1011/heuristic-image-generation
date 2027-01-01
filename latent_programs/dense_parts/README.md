# Direct supervision from scene and part polygons

[Design for learning boundaries and recovering editable objects](DESIGN.md) includes a reproducible proposal coverage check.

This is a CPU development experiment. The released trees are separate from the scene planner and decoder. No pretrained features or earlier encoder predictions enter fitting.

From `latent_programs` with Python, requests, OpenCV, NumPy and scikit-learn (tested with 1.8.0), run

```sh
python3 -B -m dense_parts.fetch
python3 -B -m dense_parts.pilot
python3 -B -m dense_parts.alignment
python3 -B -m unittest dense_parts.test_pilot
```

[fetch.py](fetch.py) records the revisions and sample selection. Keep the private cache local. See each source for image terms.

* [ADE20K](https://huggingface.co/datasets/1aurent/ADE20K) supplies 33 groups of three consecutive training rows. Every fifth group goes to development evaluation, leaving 81 fit and 18 evaluation scenes. The official validation split stays unused. The sample includes the inspected dining room at offset 3800 in fitting.
* [PartImageNet++](https://huggingface.co/datasets/lixiao20/PartImageNetPP) supplies polygons from 18 deliberately varied categories. Within each category every fifth filename in SHA-256 order goes to evaluation. All annotations from one image stay together. There are 1,440 fit and 360 evaluation images. No ImageNet photos were needed. These are seen categories.

## What the rules can do

[Results](results.json) include counts. The development sets informed subsequent experiments. Treat all scores as exploratory.

**Name a supplied region.** The five inputs are relative width, relative height, fraction of the box filled, and center coordinates in the parent box. ADE supplies an explicit immediate parent, including nested parts. PIN++ uses the enclosing box of the annotated parts as the object reference. Its parent category comes from the annotation file. Different definitions of extent and part vocabulary can affect transfer.

On 2,029 PIN++ parts, size and fill got 602 correct. Adding placement got 758. Given the parent category, a majority lookup got 776 and trees specific to the parent got 1,501. This task supplies the part outline and cannot measure detection.

On 120 ADE parts, parent-specific ADE trees got 56 correct, compared with 57 using the parent's most frequent part. Adding PIN++ training examples dropped this to 47. Unseen parent categories count as misses (27 parts). The first pooled test aligns selected parent names only. The [follow-up](alignment.py) tries six explicit translations of part names, selected after seeing development errors. The [aligned trees](aligned.json) recovered 55 correct, still below the 56 from ADE alone.

**Locate named regions from pixels.** Each label seen in at least six training photos gets a binary depth-six decision tree. Training targets come from the original root polygons rasterized independently. Overlaps are allowed. Inputs use 192-pixel longest-side gray images, sampled every fifth pixel starting at offset two. Scores use the same grid. Each result pair is [intersection, union] over all development scenes. Macro IoU averages the 29 of 36 labels with positive evaluation samples. Positive class balancing raised mean IoU from 2.23% to 6.10% with edges and local variation. Balanced coordinates alone got 4.97%. Rare object masks have many false positives. The person mask had one matching point in a union of 6,307.

[Rules](rules.json) store each split as [feature, threshold, left, right]. Values at or below the threshold go left. Leaves are label strings or booleans. The saved masks use balanced training and the full feature set. The children table uses pooled data. To manually change only placement while holding geometry fixed, run

```python
import json
from pathlib import Path
from dense_parts.pilot import apply, GEOM

rules = json.loads(Path("dense_parts/rules.json").read_bytes())
parts = [[0.1, 0.45, 1, 0.5, y] for y in (0.25, 0.75)]
print(apply(rules["children"]["chair"], GEOM, parts))
```

Both positions predict a leg. This is a failure to distinguish height for this particular narrow part. The mask and naming probes remain separate. No automatic hierarchy or editable scene is inferred end to end.
