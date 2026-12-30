"""Render partial caption interpretations. Missing cells stay explicitly labeled in the viewer."""
from pathlib import Path
import json
import numpy as np
import cv2 as cv
from examples import PROMPTS, CHALLENGES
from generate import Generator
from distilled import Distilled
from captions import Grounder


def main():
    g = Grounder()
    rendered = {}
    for name, model in [('fused', Distilled('fused.npz')), ('aggregate', Distilled()), ('primary', Generator())]:
        row = []
        for i, caption in enumerate(CHALLENGES, len(PROMPTS)):
            try:
                scene, terms = g.compile(caption)
            except ValueError:
                rendered[caption] = None
                row.append(np.full((352, 352, 3), 255, np.uint8))
                continue
            pic, trace = model.compose(scene, 331+i)
            if name == 'primary':
                rendered[caption] = dict(scene=scene, evidence=terms, trace=trace)
            row.append(cv.resize(pic, (352,352), interpolation=cv.INTER_AREA))
        assert cv.imwrite('extra_'+name+'.jpg', np.hstack(row), [cv.IMWRITE_JPEG_QUALITY,94])
    Path('challenges.json').write_text(json.dumps(rendered, indent=2)+'\n')
    info = json.loads(Path('preview.json').read_text())
    for result in rendered.values():
        if result:
            for obj in result['trace']:
                for k in obj['sources']:
                    info['sources'][str(k)] = {field:model.records[k][field] for field in ('source','image','license','annotation')}
    Path('preview.json').write_text(json.dumps(info))


if __name__ == '__main__':
    main()
