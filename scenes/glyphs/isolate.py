"""Canonical objects without scene cues, at 256 px. No neural processing in this script."""
from pathlib import Path
import base64,hashlib,json,shutil
from playwright.sync_api import sync_playwright
from batch import setup,MODES

JS="""async ([name,view])=>{
  const output={};
  const {forms,shapes}=runner.models.contrast;
  const src=shapes[name][view];
  const key=Math.imul(Number(src.id.slice(3)),2654435761)>>>0;
  const {alpha,tiles}=await forms.inputs(src,name,view,[1,2,3]);
  const pack=document.createElement('canvas');pack.width=9*256;pack.height=256;
  const put=(bytes,j)=>pack.getContext('2d').putImageData(new ImageData(bytes,256,256),256*j,0);
  put(alpha,0);for(let j=1;j<=3;j++)put(tiles[j],j);
  let index=4;
  for(const mode of ['photo','tone','shuffle','vote','sample']){
    const {data}=mode==='photo'?forms.mix(alpha,tiles.slice(1),'transfer','x'):await runner.synth(src,name,view,key,mode);
    put(data,index++);
    const layer=document.createElement('canvas'),pic=document.createElement('canvas');
    layer.width=layer.height=pic.width=pic.height=256;
    layer.getContext('2d').putImageData(new ImageData(data,256,256),0,0);
    const c=pic.getContext('2d');c.fillStyle='#d8d8d8';c.fillRect(0,0,256,256);
    const w=Math.min(256,256*src.ratio),h=w/src.ratio;
    c.drawImage(layer,(256-w)/2,(256-h)/2,w,h);
    output[mode]=pic.toDataURL().split(',')[1];
  }
  output.strip=pack.toDataURL().split(',')[1];return output
}"""

def main():
    folder=Path('isolated')
    folder.mkdir(exist_ok=True)
    names=sorted(json.loads(Path('views.json').read_text())['catalog'])
    files=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        for j,name in enumerate(names):
            for view in range(3):
                data=page.evaluate(JS,[name,view])
                (folder/f'{j:02d}-{view}-strip.png').write_bytes(base64.b64decode(data.pop('strip')))
                for m in MODES:
                    png=base64.b64decode(data[m])
                    filename=f'{j:02d}-{view}-{m}.png'
                    (folder/filename).write_bytes(png)
                    files.append(dict(file=filename,method=m,view=view,name=name,sha256=hashlib.sha256(png).hexdigest()))
            if j%10==0:print(j,name,flush=True)
        b.close()
    Path('isolated.json').write_text(json.dumps(files,separators=(',',':'))+'\n')
if __name__=='__main__':main()
