"""Check planned contacts and same-photo reuse independently of image scoring."""
import json,math,statistics
from pathlib import Path
from build import packed

def point(o,i):
    pts=o['pose']['joints']
    if i in (7,8):
        return [(a+b)/2 for a,b in zip(pts[7],pts[8])]
    return pts[i]

def main():
    credits=json.loads(Path('actor_credits.json').read_text())
    with packed('archive') as data:
        rows={(p['method'],p['key']):p['program']['objects']
              for p in map(json.loads,data.extractfile('traces.jsonl'))}
    report={}
    for mode in ['pose','scale','coupled','material','actors','context']:
        changes=[]
        drift=[]
        outside=[]
        multi=duplicate=0
        for (m,k),scene in rows.items():
            if m!=mode:continue
            photos=[credits[o['actor']['shape']]['image_id'] for o in scene if 'actor' in o]
            multi+=len(photos)>1
            duplicate+=len(set(photos))<len(photos)
            for obj,old in zip(scene,rows['joint',k],strict=True):
                a=obj.get('adjustment')
                if not a:continue
                pos=point(obj,a['anchor'])
                start=point(old,a['anchor'])
                drift.append(max(math.dist(start,pos),math.dist(start,a['fixed'])))
                changes.append(max(math.dist(x,y) for x,y in zip(old['pose']['joints'],obj['pose']['joints'],strict=True)))
                x,y,w,h=scene[a['j']]['box']
                outside.append(math.hypot(max(x-pos[0],pos[0]-x-w,0),max(y-pos[1],pos[1]-y-h,0)))
        assert max(drift)<1e-6
        report[mode]=dict(people_with_target=len(drift),max_anchor_error_px=max(drift),
            median_largest_joint_move_px=statistics.median(changes),
            anchor_over_10px_outside_prop_box=sum(d>10 for d in outside),
            multi_photo_figures_scenes=multi,duplicate_source_scenes=duplicate)
    Path('audit.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
