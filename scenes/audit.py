"""Check caption coverage, variety across seeds, and visible reliance on a photo donor."""
from pathlib import Path
import json
import zipfile

from generate import Generator, cv, np
from language import parse


def normalize(x):
    return (x-x.mean()) / max(1e-6, float(x.std()))


def main():
    gen = Generator()
    with zipfile.ZipFile('anno.zip') as f:
        annotations = json.load(f.open('annotations/captions_val2017.json'))['annotations']
    accepted = []
    for row in annotations:
        try:
            parse(row['caption'], gen.groups)
            accepted.append(row['caption'])
        except ValueError:
            pass
    print('accepted captions', len(accepted), len(annotations), flush=True)
    diff, rgb, correlations, across = [], [], [], []
    for folder in sorted(Path('runs/primary').glob('[0-9]*')):
        prompt = json.loads((folder/'metadata.jsonl').read_text())['prompt']
        plan = parse(prompt, gen.groups)
        row = json.loads((folder/'trace.json').read_text())[0]
        assert [c['name'] for c in row['trace']] == [c['name'] for c in plan['objects']]
        a = cv.imread(str(folder/'samples/00000.png'))
        b = cv.imread(str(Path('runs/control')/folder.name/'samples/00000.png'))
        c = cv.imread(str(folder/'samples/00001.png'))
        assert a.shape == b.shape == c.shape == (1024, 1024, 3)
        # Compare corresponding object boxes after normalizing the aspect ratio.
        other = json.loads((Path('runs/control')/folder.name/'trace.json').read_text())[0]
        for u, v in zip(row['trace'], other['trace']):
            assert u['sources'][0] == v['sources'][0]
            def crop(image, rec):
                x, y, w, h = rec['box']
                return cv.resize(image[y:y+h,x:x+w], (128,128), interpolation=cv.INTER_AREA).astype('f')
            v1, v2 = crop(a, u), crop(b, v)
            # Exclude the background and high-contrast edges of the cutout.
            _, _, base, _ = gen.layer(v['sources'][0])
            # Infer which reflection the renderer used by matching the control.
            raw = cv.resize(gen.layer(v['sources'][0])[0], (128,128))
            def compare(flip):
                orig = raw[:, ::flip].mean(2)
                m = cv.erode((base[:, ::flip]>.8).astype('uint8'), np.ones((7,7),np.uint8)) > 0
                if m.sum() < 80:
                    return (-2., m)
                return (float((normalize(v2.mean(2)[m])*normalize(orig[m])).mean()), m)
            q, m = max([compare(1), compare(-1)], key=lambda p:p[0])
            if q == -2.:
                continue
            correlations.append(float((normalize(v1.mean(2)[m])*normalize(v2.mean(2)[m])).mean()))
            rgb.append(float(np.abs(v1[m]-v2[m]).mean()/255.))
        def mad(x, y):
            return float(cv.absdiff(x,y).mean()/255.)
        diff.append(mad(a,b))
        across.append(mad(a,c))

    def summary(values):
        return dict(n=len(values), p05_p50_p95=np.percentile(values,[5,50,95]).tolist())
    output = dict(caption_count=len(annotations), accepted=len(accepted), prompts=len(diff),
                  interior_correlation=summary(correlations), interior_rgb_mae=summary(rgb),
                  full_image_mae=summary(diff), second_seed_mae=summary(across))
    Path('audit.json').write_text(json.dumps(output, indent=2)+'\n')
    print(output)


if __name__ == '__main__':
    main()
