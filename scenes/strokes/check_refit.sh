set -e;root=$PWD;p=$(mktemp -d);echo "$p";cp fit.py lexicon.py prompts.py data_hashes.json "$p";cd "$p";export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1;mkdir drawings;ln -s "$root/drawings/wordnet.zip" drawings;python - "$root" <<'PY'
import pathlib,sys,json
from prompts import HELD
for n in json.load(open('data_hashes.json'))['vectors']:
    if n not in HELD:
        d=pathlib.Path('drawings',n+'.json')
        d.symlink_to(pathlib.Path(sys.argv[1],d))
print('held-out files present',sum(pathlib.Path('drawings',n+'.json').exists() for n in HELD))
PY
python lexicon.py;python -u fit.py;for f in checkpoint/*.chunk;do cmp "$f" "$root/$f";done;echo REFIT_OK
