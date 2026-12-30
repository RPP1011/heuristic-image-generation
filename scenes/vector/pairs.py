"""Diagnostic only. Rebuild missing halves from training photographs."""
import json
from pathlib import Path
import shutil
from learn import Generator, prepare, families, fragment
from render import sync_playwright, draw, setup


def main():
    bank=Generator()
    records=json.loads(Path('parts.json').read_text())
    requests=[r for r in json.loads(Path('single_draws.json').read_text()) if r['seed']==40931+4*r['i']]
    lines=Path('ge.jsonl').read_text().splitlines()
    log=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        for r in requests:
            i=r['i']
            p,=r['program']
            name=p['name']
            aux=[]
            groups=families([prepare(bank,k) for k in bank.groups[name]],controls=aux)
            assert groups==records[name]
            group,flips,axis,split,boundary=aux[p['family']]
            fam=groups[p['family']]
            a,bpart=[next(j for j,v in enumerate(group) if v['id']==k) for k in p['ids']]
            first,second=fam['parts'][p['a']],fam['parts'][2+p['b']]
            first_r=fragment(group[a],flips[a],axis,split,True,boundary)
            second_l=fragment(group[bpart],flips[bpart],axis,split,False,boundary)
            for label,pair in [('intact',[first,first_r]),('intact',[second_l,second]),
                               ('swapped',[first,second]),('swapped',[second_l,first_r])]:
                fam['parts'][p['a']],fam['parts'][2+p['b']]=pair
                page.evaluate('bank=>window.engine=createEngine(bank)',{name:groups})
                data,program,_=draw(page,json.loads(lines[i])['prompt'],r['seed'])
                dest=Path('runs')/label/f'{i:05d}'
                (dest/'samples').mkdir(exist_ok=True,parents=True)
                (dest/'metadata.jsonl').write_text(lines[i]+'\n')
                idx=int(pair[0]['id']==p['ids'][1])
                if idx==0 and label=='swapped':
                    assert data==(Path('runs/single')/f'{i:05d}/samples/00000.png').read_bytes()
                (dest/'samples'/f'{idx:05d}.png').write_bytes(data)
                log.append(dict(label=label,i=i,idx=idx,seed=r['seed'],program=program))
            if i%10==0:
                print(i,flush=True)
        b.close()
    assert len(log)==320
    Path('pairs_draws.json').write_text(json.dumps(log)+'\n')


if __name__=='__main__':
    main()
