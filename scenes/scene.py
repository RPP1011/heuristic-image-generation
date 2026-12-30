"""Generate an image and save the interpreted objects beside it."""
import argparse
from pathlib import Path
import json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from captions import Grounder
from generate import Generator, cv
from distilled import Distilled


def main():
    p = argparse.ArgumentParser()
    p.add_argument('prompt')
    p.add_argument('--seed', type=int, default=49)
    p.add_argument('--out', type=Path, default=Path('result.png'))
    p.add_argument('--model', choices=('fused', 'aggregate', 'primary', 'control'), default='fused')
    p.add_argument('--strict', action='store_true', help='Reject captions outside the controlled grammar')
    args = p.parse_args()
    if args.model in ('primary', 'control'):
        model = Generator()
    else:
        model = Distilled('fused.npz' if args.model == 'fused' else 'modes.npz')
    if args.strict:
        from language import parse
        plan, evidence = parse(args.prompt, model.groups), []
    else:
        plan, evidence = Grounder().compile(args.prompt)
    if evidence:
        print('Partial interpretation. Only the following objects, colors and layout will be rendered.')
    print(plan)
    image, trace = model.compose(plan, args.seed, control=args.model=='control')
    record = dict(prompt=args.prompt, seed=args.seed, model=args.model,
                  program=plan, evidence=evidence, components=trace)
    if not cv.imwrite(str(args.out), image):
        raise IOError(str(args.out))
    Path(str(args.out)+'.json').write_text(json.dumps(record, indent=2)+'\n')


if __name__ == '__main__':
    main()
