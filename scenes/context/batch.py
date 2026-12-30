"""Prepare an offline cache and report unsupported prompts explicitly."""
from concurrent.futures import ThreadPoolExecutor
import sys
from common import prompts, write
from plan import Planner
from bank import BANK, download
from prompts import DEV


def prepare(model, cases, file):
    plans, used = {}, set()
    for ident, text, seed in cases:
        try:
            p = model.plan(text, seed)
            used.update(p['backgrounds'])
            used.update(layer['source'] for layer in p['foreground'])
        except ValueError as exc:
            p = dict(prompt=text, seed=seed, error=str(exc))
        plans[ident] = p
    write(file,plans)
    print(file,len(plans),len(used),'images',flush=True)
    BANK.mkdir(exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(download,[model.records[i] for i in sorted(used)]))
    print('ready',flush=True)


if __name__ == '__main__':
    model = Planner()
    prepare(model, [(str(i), text, 251+i) for i,text in enumerate(DEV)], 'dev.json')
    if '--test' in sys.argv:
        prepare(model, [(f"{p['index']:02d}-{j}",p['text'],seed) for p in prompts()
                        for j,seed in enumerate(p['seeds'])], 'plans.json')
