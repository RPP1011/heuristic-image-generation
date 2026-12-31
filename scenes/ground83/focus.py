"""Matched count and occupancy probes with shared seeds. Outside the broad samples."""
import random,json
from pathlib import Path
def generate():
    rng=random.Random(83127005)
    rows=[]
    def pair(task,kinds,phrases):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for j,t in enumerate(phrases):
            rows.append(dict(index=len(rows),group=len(rows)//2,text=t,pair=kinds,seeds=seeds,task=task,variant=j))
    for name,target in [('laptop computer','laptop'),('birthday cake','cake'),('mug','cup'),('loveseat','couch'),
        ('water bottle','bottle'),('armchair','chair'),('school bus','bus'),('rocking chair','chair'),
        ('cat','cat'),('bicycle','bicycle'),('suitcase','suitcase'),('umbrella','umbrella'),
        ('banana','banana'),('elephant','elephant'),('clock','clock'),('backpack','backpack')]:
        plural=name+('es' if name.endswith('s') else 's')
        pair('count',[target],[f'One {name} in the center of the picture.',f'Two {plural} side by side.'])
    for i,(host,guests) in enumerate([('dining table',['pizza','cake','wine glass','bottle','laptop','vase']),
        ('bowl',['orange','apple','banana','donut']),('bed',['cat','dog','teddy bear']),
        ('couch',['dog','backpack','cat'])]):
        for item in guests:
            prep='in' if host=='bowl' else 'on'
            article='An' if item[0] in 'aeiou' else 'A'
            pair('support',[host,item],[f'An empty {host}.',f'{article} {item} {prep} a {host}.'])
    assert len(rows)==64
    return rows
if __name__=='__main__':Path('focus.json').write_text(json.dumps(generate(),indent=1)+'\n')
