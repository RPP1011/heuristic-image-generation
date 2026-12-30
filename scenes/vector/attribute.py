"""Add Flickr links and author names to the retained fragment catalogue."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
if not Path(__file__).with_name('credits.py').exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from credits import credit

if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        sources = dict(pool.map(credit,json.loads(Path('origins.json').read_text()).items()))
    Path('credits.json').write_text(json.dumps(sources)+'\n')
