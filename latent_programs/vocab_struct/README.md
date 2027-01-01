# Shared structural subjects

[All 26 renders](../run/vocab_struct/subjects.png) · [Source records and sizes](../run/vocab_struct/subjects.json) · [Extraction code](build.py)

The planner and image encoder can use the same editable subtrees through the shared vocabulary. Each entry keeps one subject's coordinate system, parent links, depth order, material terms, and any referenced pattern. The carrier scene provides placement and background. The zebra has a single stripe pattern linked from multiple body surfaces. The dinghy leaves its gulls and buoy behind. The buoy is available independently.

![One render of each subject against a plain ground](../run/vocab_struct/subjects.png)

## Provenance and limits

* Twelve entries use manual guides and fitted appearance from eleven COCO train2017 photos. See the [photo supervision](../semantic_fit/README.md), [shorebird](../inverse_probe/README.md), [folio](../folio/README.md) and [zebra](../stripes/README.md) studies. The manifest gives the source image ID for each entry. The bus and dinghy are partial views and the giraffe is a head and neck.
* The [sleeping cat](../tabby/README.md) and [red panda](../teal_study/README.md) are guided reconstructions of generated DreamLite2 examples. The panda is the right animal from the two-instance fit. Its isolated subtree is stored in [red_panda.json](../run/vocab_struct/red_panda.json). The nose and eyes retain the fitted positions. Neither the forest nor the second animal's surfaces are needed at generation time. The teal portrait comes from the manually constructed scene in [portrait.py](../teal_study/portrait.py).
* Eleven entries come from existing [manual](../dream_manual/README.md) and [earlier](../dream_sample/README.md) illustration programs. The lamp, glasses and teacup use their fixed drawing parameters directly. The jacket retains the ribbed-glass effects in the original geometry.

The selections, attachment points and aliases are supplied. These examples test whether an existing subject can be detached, edited and reused. They cannot establish automatic learning, recovery of unseen anatomy or recognition on other photos. The gallery shows direct scene renders with one neutral background at a common scale. The spelling and words below each example do not enter the rendering pass.

## Reproduction

Run these commands from `latent_programs/` with the normal NumPy, SciPy, OpenCV and Pillow environment.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m vocab_struct.inspect
OPENBLAS_NUM_THREADS=1 python3 -B -m unittest -v vocab_struct.test_build
```

`vocab_struct.build.entries()` returns fresh records keyed by concept ID. The review sheet and manifest are outputs only. The extracted records have 148 groups excluding their identity roots and 1,672 surfaces. Compact serialization of the individual records including aliases and provenance takes 705,501 bytes before common outline factoring and dictionary keys. That count includes the stored panda geometry. It excludes the renderer, codebook and authoring tools.

To verify the standalone panda against a fresh [guided reconstruction](../teal_study/README.md), point the following snippet at its fitted JSON.

```python
from pathlib import Path
import json
from vocab_struct.build import PANDA, from_file

rebuilt = from_file(Path("/tmp/panda-repro/guided/scene.json"), "right")
assert rebuilt == json.loads(PANDA.read_bytes())
```

During review I inspected the initial subject sheet, 34 additional candidate renders and all 24 photo teachers, then rendered the final selection. I changed the airplane, clock, pizza, laptop and giraffe views for clarity and omitted the near chair, table, isolated board and bench because the source geometry depended too heavily on the rest of the scene. Tests additionally check silhouette bounds, visible local head edits, remaining dependencies and shared pattern isolation. No benchmark split or training record was changed.
