"""Sum resident memory across the CPU driver and Chromium tree at sample points."""
import json
from pathlib import Path
import psutil
from batch import sync_playwright,shutil,setup,draw

def rss():
    root=psutil.Process()
    total=0
    for p in [root]+root.children(recursive=True):
        try:
            total+=p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    page=setup(b)
    readings=[rss()]
    for row in json.loads(Path('caption_draws.json').read_text()):
        if 'error' not in row:
            draw(page,row['prompt'],row['seed'],'predict')
            readings.append(rss())
    b.close()
    Path('memory.json').write_text(json.dumps(dict(rss_samples=readings,peak=max(readings)))+'\n')
