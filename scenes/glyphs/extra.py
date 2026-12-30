"""Pack first-source direction previews and per-draw evidence alongside the main study."""
import json,tarfile,io
from pathlib import Path
from PIL import Image
def main():
    with tarfile.open('extension.tar','w') as arc:
        for k in ['scores.json','detections.json','traces.jsonl','isolated_scores.json.gz']:
            arc.add('primary/'+k,arcname=k)
        for p in sorted(Path('primary/out/primary').glob('*.png')):
            with Image.open(p) as image:
                assert image.size==(1024,1024)
                small=image.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
            data=io.BytesIO()
            small.save(data,format='WEBP',quality=81)
            entry=tarfile.TarInfo(p.stem+'.webp')
            entry.size=data.tell()
            data.seek(0)
            arc.addfile(entry,data)
if __name__=='__main__':main()
