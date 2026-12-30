"""Run the frozen programs sequentially on every fourth prompt, first seed."""
from pathlib import Path
import subprocess,json,os,sys,time,hashlib

def main():
    root=Path.cwd()
    rows=json.loads(Path('prompts.json').read_text())[::4]
    work=Path('timing')
    work.mkdir(exist_ok=True)
    for r in rows:r['seeds']=r['seeds'][:1]
    (work/'prompts.json').write_text(json.dumps(rows))
    for name in ['sprint-weight','parts.json','textures.json','shapes.json','world.json','forms.js']:
        if not (work/name).exists():(work/name).symlink_to(root/name)
    # Run each unchanged script with the abbreviated manifest. Renderer sources are resolved relative to its cwd.
    for name in ['vector','relations','articulation','settings','surface_parts']:
        for f in (root/'..'/name).iterdir():
            if f.name in ['engine.js','compose.js','planner.js','model.json','control.js','figure.js','atlas.json','environment.js','surface.js']:
                if not (work/f.name).exists():(work/f.name).symlink_to(f.resolve())
    for command in [[root/'sprint/bin/python','-u',root/'../context/reference_run.py'],[sys.executable,root/'batch.py']]:
        subprocess.run(command,cwd=work,check=True)
    equal={}
    for path in (work/'out').glob('*/*.png'):
        key=str(path.relative_to(work))
        equal[key]=path.read_bytes()==Path(key).read_bytes()
    print('exact replays',sum(equal.values()),len(equal))
    report={'identical':equal}
    for method,file in [('reference','reference_run.jsonl'),('ours','traces.jsonl')]:
        for line in (work/file).read_text().splitlines():
            row=json.loads(line)
            name=row.get('method','reference')
            report.setdefault(name,[]).append([row.get('ms',row.get('seconds',0)*1000),
                                               row.get('rss',row.get('rss_kb',0)*1024),row.get('peak_gpu',0)])
    Path('timing.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':main()
