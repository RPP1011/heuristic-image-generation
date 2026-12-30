"""Numerical parity and UI handler checks. Node.js uses a simulated DOM."""
from pathlib import Path
import json
import subprocess
import numpy as np
from program import Pen
from build import build

def test():
    build()
    pen=Pen()
    src=Path('shape_programs.html').read_text().split('<script>')[1].split('</script>')[0]
    stub="""
const nodes={},assert=require('node:assert/strict');
function Option(label,value){return {label,value}}
function element(){return {value:'0',children:[],setAttribute(){},add(o){this.children.push(o)},append(o){this.children.push(o)}}}
const document={getElementById:k=>nodes[k]??=element(),createElement:element};
"""
    checks="""
const tests=[];
function check(){
 const o=JSON.parse(decodeURIComponent($('save').href.split(',')[1]));
 const disks=run(o.program,...o.anchor).map(x=>x.slice(0,3));
 tests.push([o,disks]);
 assert(!$('after').innerHTML.includes('NaN'));
 assert($('svg').href.startsWith('data:image/svg+xml'));
}
for(let i=0;i<data.examples.length;i++){
 $('scene').value=i;$('scene').onchange();
 check();
 $('motion').onclick();check();
 $('straight').onclick();check();
 $('tip').value=loops[i%loops.length];$('tip').onchange();
 $('next').value=3;$('turn').value=12;$('taper').value=.88;
 $('count').value=i%8;$('count').oninput();$('lines').onclick();check()
}
for(let id=8;id<256;id++)tests.push([{program:id,anchor:[1,2]},run(id,1,2).map(v=>v.slice(0,3))]);
console.log(JSON.stringify(tests))
"""
    entries=json.loads(subprocess.check_output(['node'],input=(stub+src+checks).encode()))
    maximum=0
    for obj,js in entries:
        py=list(pen.run(obj['program'],complex(*obj['anchor'])))
        assert len(py)==len(js)
        maximum=max(maximum,float(np.abs(np.subtract(py,js)).max()))
    print(len(entries),'cases, max coordinate error',maximum)
    assert maximum<1e-8
if __name__=='__main__':test()
