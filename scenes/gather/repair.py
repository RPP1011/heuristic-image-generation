"""Choose a program before scoring. Check the choice against already scored pixels."""
from pathlib import Path
import json,sys
from build import packed

def decide():
    import shutil
    from playwright.sync_api import sync_playwright
    decisions={}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True)
        page.goto(Path('gather_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.add_script_tag(content=Path('repair.js').read_text()+'\nconst autoModel=repairEngine(bank);')
        for folder in ['.','broad','gate']:
            rows=json.loads((Path(folder)/'prompts.json').read_text())
            decisions[folder]=page.evaluate("""rows=>{
              const out={};
              for(const p of rows)for(const [j,seed] of p.seeds.entries()){
                const plan=autoModel.run(p.text,seed,'repair');
                if(JSON.stringify(plan)!==JSON.stringify(engine.run(p.text,seed,plan.mode)))throw Error('Plan mismatch');
                out[String(p.index).padStart(2,'0')+'-'+j]=plan.mode;
              }
              return out;
            }""",rows)
        browser.close()
    Path('decisions.json').write_text(json.dumps(decisions,indent=1)+'\n')

def report():
    import numpy as np
    from analyze import summary
    choices=json.loads(Path('decisions.json').read_text())
    with packed('archive') as a:rows=json.load(a.extractfile('scores.json'))
    for group,folder,data in [('swap','.',rows),('collective','.',rows),('random','.',rows),
                               ('parti','broad',json.loads(Path('broad.json').read_text())),
                               ('unfiltered','gate',json.loads(Path('unseen.json').read_text()))]:
        v={(r['method'],r['key']):r for r in data}
        keys=sorted(choices[folder])
        if folder=='.':keys={'swap':keys[:96],'collective':keys[96:144],'random':keys[144:]}[group]
        assert len(keys)=={'swap':96,'collective':48,'random':48,'parti':96,'unfiltered':192}[group]
        modes=[choices[folder][k] for k in keys]
        rows_by_mode={}
        for m in ('habitat','gather','repair','reference'):
            tests=[v[m if m!='repair' else chosen,k] for chosen,k in zip(modes,keys)]
            rows_by_mode[m]=np.array([[r['rank']==1,r['align'],r['aesthetic']] for r in tests])
        d=rows_by_mode['repair']-rows_by_mode['habitat']
        print(group,'active',modes.count('gather'),'correct',*[int(x[:,0].sum()) for x in rows_by_mode.values()],
              'repair minus habitat',np.round(summary(d[:,0].reshape(-1,2).mean(1),group),4))
if __name__=='__main__':{'decide':decide,'report':report}[sys.argv[1]]()
