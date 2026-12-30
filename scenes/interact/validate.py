"""Export layouts from the unmodified browser planner. Validation annotations stay in Python."""
import json,gzip
from pathlib import Path
from playwright.sync_api import sync_playwright
from batch import setup,MODES
import shutil

def main():
    records=json.loads(Path('validation.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        rows=[]
        for i in range(0,len(records),50):
            batch=[[p['text'],p['seeds']] for p in records[i:i+50]]
            result=page.evaluate("""batch=>batch.map(([text,seeds])=>seeds.map(seed=>{
              const entry={};
              for(const mode of ['rules','blind','joint']){
                const p=runner.run(text,seed,mode),op=p.interaction;
                entry[mode]={active:op.active,id:op.id,reason:op.reason,person:op.person,target:op.target,
                  objects:p.objects.map(o=>({name:o.name,box:o.box,joints:o.pose?.joints}))};
              }
              return entry;
            }))""",batch)
            rows.extend(result)
        b.close()
    assert len(rows)==len(records)
    Path('layouts.json.gz').write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    print(len(rows),'layouts')
if __name__=='__main__':main()
