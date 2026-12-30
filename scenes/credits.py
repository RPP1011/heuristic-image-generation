"""Look up source attribution for the displayed examples."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import requests


def credit(item):
    idx, r = item
    code = r['source'].rsplit('/', 1)[-1].split('_')[0]
    url = 'https://www.flickr.com/photos/anyone/' + code + '/'
    r['url'] = url
    try:
        res = requests.get('https://www.flickr.com/services/oembed/',
                           params=dict(url=url, format='json'), timeout=12)
        res.raise_for_status()
        obj = res.json()
        r.update(title=obj['title'], author=obj['author_name'],
                 url=obj['author_url'].rstrip('/') + '/' + code + '/')
    except (requests.RequestException, ValueError, KeyError):
        print('No attribution returned', idx)
    return idx, r


if __name__ == '__main__':
    out = json.loads(Path('preview.json').read_text())
    with ThreadPoolExecutor(4) as ex:
        out['sources'] = dict(ex.map(credit, out['sources'].items()))
    Path('sources.json').write_text(json.dumps(out, indent=2) + '\n')
