"""Render a prompt locally with the same frozen appearance and planner as the benchmark."""
from pathlib import Path
from batch import setup, sample, MODES, sync_playwright, shutil, json
import argparse


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('--seed',type=int,default=134)
    parser.add_argument('--mode',default='contact',choices=MODES)
    parser.add_argument('--out',type=Path,default=Path('scene.png'))
    args=parser.parse_args()
    if args.out.suffix.lower()!='.png' or not 0<=args.seed<2**32:
        parser.error('Use .png output and an unsigned 32-bit seed')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        result=sample(setup(browser),args.text,args.seed,args.mode,args.out)
        browser.close()
    if 'error' in result:parser.error(result['error'])
    credits=json.loads(Path('credits.json').read_text())
    refs={k:credits[str(k)] for o in result['program']['objects'] for k in o['ids']}
    result.update(text=args.text,mode=args.mode,seed=args.seed,sources=refs,
      adaptation='Recomposed COCO fragments under CC BY-SA 4.0',originals='4 = CC BY 2.0, 5 = CC BY-SA 2.0')
    args.out.with_suffix('.json').write_text(json.dumps(result,indent=1)+'\n')
    print(args.out,result['program'].get('links',result['program'].get('input')))


if __name__=='__main__':
    main()
