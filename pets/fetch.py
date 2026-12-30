from pathlib import Path
import urllib.request, shutil
from concurrent.futures import ThreadPoolExecutor
def get(name):
    dest=Path(name+'.tar.gz')
    if dest.exists():return
    temp=dest.with_suffix('.part')
    url='https://thor.robots.ox.ac.uk/~vgg/data/pets/'+dest.name
    with urllib.request.urlopen(url,timeout=180) as r,temp.open('wb') as f:
        shutil.copyfileobj(r,f)
    temp.replace(dest)
    print(name,dest.stat().st_size,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(get,['annotations','images']))
