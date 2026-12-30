"""Render one prompt through the offline studio or replay its 192 full-model images."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from time import perf_counter
from playwright.sync_api import sync_playwright

RENDER = """async ([prompt, seed, mode, spec]) => {
    document.getElementById('text').value = prompt;
    document.getElementById('seed').value = seed;
    document.getElementById('mode').value = String(mode);
    if(spec!==null)document.getElementById('spec').value=spec;
    await paint();
    const error = document.getElementById('error').textContent;
    if (error || document.getElementById('png').disabled) throw Error(error || 'No image');
    return [image.toDataURL('image/png').split(',')[1], record];
}"""


def generate(page, prompt, seed, mode, spec=None):
    start = perf_counter()
    data, program = page.evaluate(RENDER, [prompt, seed, mode, spec])
    png = base64.b64decode(data, validate=True)
    return png, program, (perf_counter() - start) * 1000


def replay(page):
    from build import packed
    with packed('archive') as archive:
        hashes = {k: h for h, k in (line.decode().split() for line in archive.extractfile('hashes.txt'))}
    timings = {}
    for p in json.loads(Path('prompts.json').read_text()):
        for j, seed in enumerate(p['seeds']):
            key = f"frames/{p['index']:02d}-{j}.png"
            img, _, ms = generate(page, p['text'], seed, 'frames')
            if hashlib.sha256(img).hexdigest() != hashes[key]:
                raise ValueError('PNG mismatch for ' + key)
            timings[key] = ms
    if len(timings) != 192:
        raise ValueError('Incomplete replay')
    Path('export_ms.json').write_text(json.dumps(timings, indent=2) + '\n')
    print(len(timings), 'matching hashes. Timings saved to export_ms.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prompt', nargs='?')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--mode', choices=('joint','roles','layout','frames','supplied','guided'), default='frames')
    parser.add_argument('--out', type=Path, default=Path('sample.png'))
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--spec',help='Explicit plan for supplied or guided mode')
    args = parser.parse_args()
    if args.mode in ('supplied','guided') and not args.spec:parser.error('Supply --spec')
    if not args.replay and not args.prompt:
        parser.error('Supply a prompt or --replay')
    if not 0 <= args.seed < 2**32 or args.out.suffix.lower() != '.png':
        parser.error('Expected a uint32 seed and a .png path')
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page = browser.new_page(offline=True)
        page.goto(Path('frame_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        if args.replay:
            replay(page)
        else:
            png, program, ms = generate(page, args.prompt, args.seed, args.mode, args.spec)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_bytes(png)
            args.out.with_suffix('.json').write_text(json.dumps(program, indent=2) + '\n')
            print(args.out, round(ms, 1), 'ms including PNG transfer after loading')
            if not program['plan']['objects']:
                print('No subject recognized. Only the background was generated.')
        browser.close()


if __name__ == '__main__':
    main()
