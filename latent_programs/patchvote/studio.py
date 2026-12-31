"""Compare prior claims, contour evidence and nearest observations offline."""

from functools import partial

from contrastive.studio import main
from integrity import studio as editor
from recurrence import studio

from .data import CACHE
from .shape import MODELS, controls

TITLES = ("Previous", "Contour", "Memory")
HEADERS = ("Photo", "Base", "Shape", "Cue", "Total")
NOTE = """<strong>What changed the source ordering?</strong>
<small>Each silhouette shows the selected pose before manual edits. All three generators have the same vocabulary and decoder.</small>
<div id="why"></div>
<small>A provides 62% of shape evidence, B 22% and C 16%. The contour rule adds a shape adjustment and eight times the measured edge response. Memory adds 1.6 times the word’s advantage over other words in independent photos. Similarity also affects grouping. Numbers are rounded.</small>
</div>"""


def evidence(record, i):
    if i == 0:
        return editor.evidence(record, 0)
    if i == 1:
        return editor.evidence(record, 2)
    return [
        [k, d["previous"], None, d["margin"], s]
        for k, d, s in zip(
            record["sources"], record["evidence"], record["scores"], strict=True
        )
    ]


def programs(prompt, seed):
    return studio.programs(prompt, seed, MODELS)


write = partial(
    editor.write,
    models=MODELS,
    ctrl=controls,
    titles=TITLES,
    describe=evidence,
    custom_note=NOTE,
    headers=HEADERS,
)


def build(prompts, seed=23, folder=CACHE):
    return studio.build(prompts, seed, folder, planner=programs, writer=write)


if __name__ == "__main__":
    main(build)
