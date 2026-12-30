import urllib.request, shutil, zipfile, pathlib, collections
path = pathlib.Path("ut-zap50k-images.zip")
if not path.exists():
    with urllib.request.urlopen("https://vision.cs.utexas.edu/projects/finegrained/utzap50k/"+path.name,timeout=90) as source, open("temp.zip","wb") as f:
        shutil.copyfileobj(source,f)
    with zipfile.ZipFile("temp.zip") as z:
        assert len(z.namelist()) >= 50025
    pathlib.Path("temp.zip").rename(path)
with zipfile.ZipFile(path) as z:
    names=[n for n in z.namelist() if n.endswith('.jpg') and not n.startswith('__')]
    print(names[:4],len(names))
    print(collections.Counter('/'.join(n.split('/')[1:3]) for n in names).most_common(32))
