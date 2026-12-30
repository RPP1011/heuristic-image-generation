"""Keep the evaluation targets separate from the pose learner and the generator."""
import json,zipfile
from pathlib import Path
with zipfile.ZipFile('anno.zip') as z:
    people=json.loads(z.read('annotations/person_keypoints_val2017.json'))['annotations']
pids={p['pid'] for p in json.loads(Path('validation.json').read_text())}
points={r['id']:r['keypoints'] for r in people if r['id'] in pids}
assert len(points)==len(pids)
Path('keypoints.json').write_text(json.dumps(points,sort_keys=True,separators=(',',':'))+'\n')
