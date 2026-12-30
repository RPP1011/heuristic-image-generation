"""Scale generated outputs to 240 px and tile six prompts per sheet."""
from pathlib import Path
import json
import numpy as np
from common import cv

def main():
    plans = json.loads(Path('plans.json').read_text())
    root = Path('sheets')
    root.mkdir(exist_ok=True)
    for group in range(8):
        parts=[]
        for i in range(group*6,group*6+6):
            for j in (0,1):
                key = f'{i:02d}-{j}'
                row = []
                for m in ('studio','matched','context','reference','sketch','texture'):
                    if 'error' in plans[key] and m != 'reference':
                        row.append(np.full((240,240,3),238,'uint8'))
                        continue
                    pic = cv.imread(f'out/{m}/{key}.png')
                    assert pic.shape == (1024,1024,3)
                    row.append(cv.resize(pic,(240,240),interpolation=cv.INTER_AREA))
                parts.append(row)
        cv.imwrite(str(root/f'{group}.webp'), np.vstack([np.hstack(row[:4]) for row in parts]),[cv.IMWRITE_WEBP_QUALITY,80])
        cv.imwrite(str(root/f'tex{group}.webp'), np.vstack([np.hstack(row[4:]) for row in parts]),
                   [cv.IMWRITE_WEBP_QUALITY,80])


if __name__ == '__main__':
    main()
