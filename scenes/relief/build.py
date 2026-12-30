"""Standalone generator and a separate edition with study thumbnails."""
import base64,gzip,io,json,tarfile,sys
from pathlib import Path

def packed(folder):
    chunks=sorted(Path(folder).glob('*.chunk'))
    return tarfile.open(fileobj=io.BytesIO(b''.join(p.read_bytes() for p in chunks)))

def parts():
    data=b''.join(p.read_bytes() for p in sorted(Path('../vector/model').glob('*.chunk')))
    return json.loads(gzip.decompress(data))[0]

def unpack():
    with packed('../structure/checkpoint') as f:
        for k in ('atlas_parts','source_info'):
            Path(k+'.json').write_bytes(f.extractfile(k+'.json').read())
    Path('glyphs.json').write_bytes(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('../glyphs/checkpoint').glob('*.chunk')))))
    Path('parts.json').write_text(json.dumps(parts()))
    with tarfile.open('../settings/model.tgz') as f:
        Path('world.json').write_bytes(f.extractfile('world.json').read())
    with packed('../views/checkpoint') as f:
        for name in ('views','credits'):
            Path(name+'.json').write_bytes(f.extractfile(name+'.json').read())

def main():
    payload=dict(motions=json.loads(Path("../interact/motions.json").read_text()),evidence=json.loads(Path('../grounding/evidence.json').read_text()),parts=parts(),prompts=json.loads(Path('prompts.json').read_text()))
    with tarfile.open('../settings/model.tgz') as f:
        payload['world']=json.load(f.extractfile('world.json'))
    with packed('../views/checkpoint') as f:
        payload['views']=json.load(f.extractfile('views.json'))
        payload['credits']=json.load(f.extractfile('credits.json'))
    payload['glyphs']=json.loads(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('../glyphs/checkpoint').glob('*.chunk')))))
    payload['regions']=json.loads(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('../regions/checkpoint').glob('*.chunk')))))
    payload['framing']=json.loads(Path('../camera/framing.json').read_text())
    source=payload['views']
    keys=set(payload['glyphs']['programs'])
    assert len(keys)==237
    catalog={k:{'contrast':v['contrast'],'typical':v['contrast']} for k,v in source['catalog'].items()}
    thin={k:{'matches':source['materials'][k]['matches']} for k in sorted(keys)}
    bank={k:source['bank'][k] for k in sorted(keys)}
    assert all('texture' not in s for s in bank.values())
    original=dict(catalog=catalog,materials=thin,bank=bank)
    payload['views']=original
    payload['supports']=json.loads(Path('../support/supports.json').read_text())
    payload['credits'].update(payload['supports']['credits'])
    with packed('../structure/checkpoint') as f:
        payload['structures']=json.load(f.extractfile('atlas_parts.json'))
        payload['credits'].update(json.load(f.extractfile('source_info.json')))
    anchors={k:source['materials'][k]['strip'] for k in sorted(keys) if payload['regions']['items'].get(k)}
    for group in payload['structures'].values():
        for s in group:anchors[s['id']]=s['whole']
    assert set(anchors)==set(payload['regions']['items']) and len(anchors)==237
    payload['anchors']=anchors
    for name in ('../relations/model','../articulation/atlas'):
        p=Path(name+'.json')
        payload[p.stem]=json.loads(p.read_text())
    code='\n'.join(Path(k+'.js').read_text() for k in (
        '../vector/engine','../relations/planner','../relations/compose','../articulation/control',
        '../articulation/figure','../settings/environment','../forms/forms','../quilt/quilt','../grounding/ground','../views/views','../interact/interact','../glyphs/glyphs','../structure/structure','../camera/camera','../support/support','../binding/binding','../frames/frames','../world/world','../surroundings/estimate','../surroundings/surfaces','relief'))
    hook="const g=parse(text,['combined','words','selective'].includes(mode),mode==='selective');"
    assert code.count(hook)==1
    code=code.replace(hook,hook.replace("const g=","let g=")+"if(edits.graphTransform)g=edits.graphTransform(g);")
    payload['scenes']=json.loads(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('../frames/checkpoint').glob('f*.chunk')))))
    payload['worldFit']=json.loads(Path('../world/world_model.json').read_text())
    payload['surfaces']=json.loads(Path('../surroundings/surface.json').read_text())
    # Retain the previous renderer byte for byte for the control, but expose
    # its transparent RGBA layer before painting the new world underneath.
    def patch(a,b):
        nonlocal code
        assert code.count(a)==1,a
        code=code.replace(a,b)
    patch("ctx.fillStyle=gradient;ctx.fillRect(0,0,1024,1024);",
          "if(!program.world){ctx.fillStyle=gradient;ctx.fillRect(0,0,1024,1024);}")
    patch("if(scenery&&program.setting)","if(!program.world&&scenery&&program.setting)")
    patch("land.paint(g,p.setting);","if(!p.world)land.paint(g,p.setting);")
    patch("sun=rand()<.5?185:839;","fallback=rand()<.5?185:839,sun=plan.sunX??fallback;")
    patch("ellipse(sun,135,63,63,'#fff1c7');",
          "if(plan.clock!=='cloud')ellipse(sun,plan.sunY??135,plan.clock==='night'?38:63,plan.clock==='night'?38:63,plan.clock==='night'?'#e5f6ff':'#fff1c7');")
    patch('const w=p.world,s=p.setting,small=', 'const w=p.world,s=p.surfaces?.setting||p.setting,small=')
    patch('light(g,s,w,false);terrain(g,s,w);','paintSurfaces(g,s,p,layer);light(g,s,w,false);terrain(g,s,w);')
    # Pass the decorated formModel to the region renderer in a lexical scope.
    code+='\nfunction withRaster(formModel){\n'+Path('../regions/regions.js').read_text()+'\nreturn regionModel;\n}'
    patch("    g.putImageData(rgb,0,0);", """    if(p.finish?.grain){
      const strip=await decode(db.anchors[src.id],'webp');
      const ref=canvas(256).getContext('2d');
      ref.drawImage(strip,0,0,strip.height,strip.height,0,0,256,256);
      const band=recoverBand(rgb,ref.getImageData(0,0,256,256),p.finish.grain*op.strength);
      p.finish.layers[i]={band};
    }
    g.putImageData(rgb,0,0);""")
    patch("const color=colors[o.color],ink=", "const luma=plan.finish?new Float32Array(65536):null;const color=colors[o.color],ink=")
    patch("const rgb=[r,g,blue];", "if(luma)luma[k>>2]=L;const rgb=[r,g,blue];")
    patch("ctx.putImageData(out,0,0);", "if(plan.finish)finishLayer(plan,index,flip,pixels,luma,color,ctx);ctx.putImageData(out,0,0);")
    template=Path('viewer.html.in').read_text().replace('/*LIB*/',code)
    def save(f):
        data=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
        Path(f+'.html').write_text(template.replace('/*DATA*/',data))
    save('relief_studio')
    if '--studio-only' in sys.argv:return
    payload['views']=original
    with packed('archive') as f:
        payload['detections']=json.load(f.extractfile('detections.json'))
        payload['scores']=json.load(f.extractfile('scores.json'))
        payload['records']=[json.loads(row) for row in f.extractfile('traces.jsonl')]
    with packed('previews') as f:
        payload['strips']={Path(m.name).stem:base64.b64encode(f.extractfile(m).read()).decode() for m in f}
    assert len(payload['strips'])==192 and len(payload['scores'])==1152
    save('relief_study')

if __name__=='__main__':
    if '--unpack' in sys.argv:unpack()
    else:main()
