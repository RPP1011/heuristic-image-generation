"""Examples outside the benchmark."""
from generate import Generator, cv, np
import json
from pathlib import Path

from examples import PROMPTS


def main():
    model = Generator()
    traces, pics = [], []
    for i, prompt in enumerate(PROMPTS):
        seed = 331+i
        pic, trace = model.render(prompt, seed)
        pics.append(cv.resize(pic, (352, 352), interpolation=cv.INTER_AREA))
        traces.append(dict(prompt=prompt, seed=seed, objects=trace))
    cv.imwrite('preview.jpg', np.vstack([np.hstack(pics[i:i+3]) for i in range(0, 9, 3)]),
               [cv.IMWRITE_JPEG_QUALITY, 94])
    ids = sorted(set(i for row in traces for ob in row['objects'] for i in ob['sources']))
    sources = {i:{k:model.records[i][k] for k in ('source', 'image', 'license', 'annotation')} for i in ids}
    Path('preview.json').write_text(json.dumps(dict(scenes=traces, sources=sources), indent=2))


if __name__ == '__main__':
    main()
