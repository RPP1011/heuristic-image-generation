"""Canonical objects without scene cues, at 256 px. No neural processing in this script."""
from pathlib import Path
import base64,hashlib,json,shutil
from playwright.sync_api import sync_playwright
from batch import setup,MODES

JS="""async ([name,view])=>{
  const output={};
  for(const mode of ['legacy','typical','contrast','transfer','single']){
    const source=['single','transfer'].includes(mode)?'contrast':mode;
    const {forms,shapes}=runner.models[source];
    const src=shapes[name][view];
    const rule=mode==='transfer'?'transfer':mode==='single'?'nearest':'scale';
    const {alpha,tiles}=await forms.inputs(src,name,view,[1,2,3]);
    const {data}=forms.mix(alpha,rule==='nearest'?[tiles[1]]:tiles.slice(1),rule,'x');
    const layer=document.createElement('canvas'),pic=document.createElement('canvas');
    layer.width=layer.height=pic.width=pic.height=256;
    layer.getContext('2d').putImageData(new ImageData(data,256,256),0,0);
    const c=pic.getContext('2d');c.fillStyle='#d8d8d8';c.fillRect(0,0,256,256);
    const w=Math.min(256,256*src.ratio),h=w/src.ratio;
    c.drawImage(layer,(256-w)/2,(256-h)/2,w,h);
    output[mode]=pic.toDataURL().split(',')[1];
  }
  return output
}"""

def main():
    folder=Path('isolated')
    folder.mkdir(exist_ok=True)
    names=sorted(json.loads(Path('outlines.json').read_text()))
    files=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        for j,name in enumerate(names):
            for view in range(3):
                data=page.evaluate(JS,[name,view])
                for m in MODES:
                    png=base64.b64decode(data[m])
                    filename=f'{j:02d}-{view}-{m}.png'
                    (folder/filename).write_bytes(png)
                    files.append(dict(file=filename,method=m,view=view,name=name,sha256=hashlib.sha256(png).hexdigest()))
            if j%10==0:print(j,name,flush=True)
        b.close()
    Path('isolated.json').write_text(json.dumps(files,separators=(',',':'))+'\n')
if __name__=='__main__':main()
