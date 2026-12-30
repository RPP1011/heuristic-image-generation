"""Make a standalone release. Run from the training folder."""
import json
from pathlib import Path
import zipfile

FILES = 'QUICKSTART.md requirements.txt scene.py generate.py bank.py fit.py examples.py language.py captions.py distilled.py test_scenes.py phrases.json fused.npz'.split()


def main():
    credits = Path('credits.json')
    if not credits.exists():
        records = json.loads(Path('bank/model.json').read_text())
        items = [{k:r[k] for k in ('annotation', 'source', 'license', 'image')} for r in records]
        credits.write_text(json.dumps(dict(licenses={'4':'CC BY 2.0', '5':'CC BY-SA 2.0'}, photos=items)))
    with zipfile.ZipFile('heuristic_scenes.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in FILES+['credits.json']:
            z.write(f, 'heuristic_scenes/'+f)


if __name__ == '__main__':
    main()
