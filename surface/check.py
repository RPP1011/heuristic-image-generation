"""Exercise the bundled JS renderer and compare with independent Python results."""
from pathlib import Path
import subprocess,json,numpy as np
from PIL import Image
from recolor import transform

prefix="""
const assert=require('node:assert/strict');
const elements={};
function node(){
 const e={value:'',style:{},children:[],append(v){this.children.push(v)},setAttribute(k,v){this[k]=v},
     getContext(){return {createImageData:()=>({data:new Uint8ClampedArray(64*64*4)}),putImageData:v=>this.data=v.data}},
     toDataURL(){return Buffer.from(this.data).toString('base64')}};
 return e
}
const document={getElementById:k=>elements[k]??=node(),createElement:node};
"""
checks="""
assert.equal($('tiles').children.length,48);
const tests=[];
for(let i=0;i<48;i++){
  $('tiles').children[i].onclick();
  for(let k=0;k<3;k++){
    $('variants').children[k].onclick();
    let orig=$('save').href;
    if(i<32&&k===0)process.stdout.write(Buffer.from(render(current)));
    $('mask').onclick();assert.notEqual(orig,$('save').href);
    $('photo').onclick();assert.equal(orig,$('save').href);
  }
  $('swatches').children[2].onclick();
  const a=getTexture(i,2),goal=[.6,.2,.4],result=recolor(a,goal,1);
  assert(result.every(Number.isFinite));
  tests.push(Array.from(result.slice(0,18)));
  for(const slider of ['axisA','axisB']){
     $(slider).value=1.3;$(slider).oninput()
  }
  assert(render(current).some(x=>x<150));
  $('reset').onclick();
}
$('next').onclick();assert.equal(current.i,0);$('prev').onclick();assert.equal(current.i,47);
$('shuffle').onclick();$('method').value='1';$('method').onchange();assert.equal(current.weight,1);
process.stdout.write(JSON.stringify(tests));
"""
def test():
    code=Path('shoe_studio.html').read_text().split('<script>')[1].split('</script>')[0]
    data=json.loads(code.split('const db=')[1].split(';\n',1)[0])
    out=subprocess.check_output(['node'],input=(prefix+code+checks).encode())
    n=32*64*64*3
    grid=np.frombuffer(out[:n],dtype='uint8').reshape(4,8,64,64,3).transpose(0,2,1,3,4).reshape(256,512,3)
    error=abs(grid.astype(int)-np.asarray(Image.open('generated.png'))[::2,::2]).max()
    import base64
    diff=[]
    for item,ref in zip(data['examples'],json.loads(out[n:])):
        t=np.frombuffer(base64.b64decode(item['paint']),'uint8').reshape(3,-1,3)[2]/255.
        diff.append(np.max(np.abs(transform(t,np.array([.6,.2,.4]),np.array(data['color'])).ravel()[:18]-ref)))
    print('Max sheet pixel error',error,'max recolor probe difference',max(diff),'palettes',len(diff))
    assert error<=1 and len(diff)==48 and max(diff)<1e-8
if __name__=='__main__':test()
