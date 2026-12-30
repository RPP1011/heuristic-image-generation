"""Render from prompt text only. Benchmark annotations go to a separate file."""
import argparse
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from generate import Generator, cv


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['primary', 'aggregate', 'fused'], default='primary')
    p.add_argument('--single', action='store_true')
    p.add_argument('--control', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--draws', type=int, default=4)
    p.add_argument('--out', type=Path, default=Path('runs/primary'))
    args = p.parse_args()
    if args.mode == 'primary':
        gen = Generator()
    else:
        from distilled import Distilled
        gen = Distilled('modes.npz' if args.mode == 'aggregate' else 'fused.npz')
    lines = Path('ge.jsonl').read_text().splitlines()
    assert len(lines) == 553
    jobs = [(i, line) for i, line in enumerate(lines)
            if not args.single or json.loads(line)['tag'] == 'single_object']

    def one(pair):
        i, line = pair
        folder = args.out / f'{i:05d}'
        (folder / 'samples').mkdir(parents=True, exist_ok=True)
        (folder / 'metadata.jsonl').write_text(line+'\n')
        prompt = json.loads(line)['prompt']
        rows = []
        for j in range(args.draws):
            seed = 40931 + 4*i+j
            start = time.perf_counter()
            im, trace = gen.render(prompt, seed, control=args.control)
            ms = 1000*(time.perf_counter()-start)
            assert im.shape == (1024, 1024, 3)
            filename = folder / 'samples' / f'{j:05d}.png'
            if not cv.imwrite(str(filename), im, [cv.IMWRITE_PNG_COMPRESSION, 1]):
                raise IOError(filename)
            rows.append(dict(i=i, seed=seed, ms=ms, trace=trace))
        (folder / 'trace.json').write_text(json.dumps(rows))
        return rows

    if args.out.exists():
        raise FileExistsError(args.out)
    start = time.perf_counter()
    records = []
    with ThreadPoolExecutor(args.workers) as pool:
        for k, group in enumerate(pool.map(one, jobs)):
            records.extend(group)
            if k % 50 == 0:
                print(k, round(time.perf_counter()-start, 1), flush=True)
    total = time.perf_counter()-start
    print('images', len(records), 'wall time', total, 'render ms', np.percentile([r['ms'] for r in records], [50,95]))


if __name__ == '__main__':
    main()
