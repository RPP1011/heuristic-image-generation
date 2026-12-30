// Verify edit locality on the actual 128 px tile before filtering, lighting and shadows.
// Run after build.py. Execute only the generated engine and embedded model.
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const page=fs.readFileSync('inlay_studio.html','utf8');
const code=page.slice(page.indexOf('const bank='),page.indexOf('const engine=inlayEngine(bank)'));
const context={atob:s=>Buffer.from(s,'base64').toString('latin1')};
vm.runInNewContext(code+'\nthis.model=inlayEngine(bank);this.data=bank;',context);
const {data,model,regionLayer}=context;
function tile(o){
  const g={save(){},restore(){},scale(){},translate(){},rotate(){},drawImage(){}};
  let result;
  const raw={createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}},putImageData(im){result=im.data}};
  regionLayer({getContext:()=>g},{getContext:()=>raw},o,{shade:false},data);
  return result;
}
let records=[];
for(const [name,views] of Object.entries(data.regions)){
  for(let view=0;view<views.length;view++){
    const get=overrides=>model.run('A red '+name+' above a blue chair',311,'inlay',{view,...overrides}).objects[0];
    const obj=get({});
    assert.equal(obj.category,name);
    assert.equal(obj.photo.view,view);
    const base=tile(obj),idx=Buffer.from(data.fields[name][view].index,'base64');
    const regions=Buffer.from(views[view].data,'base64');
    for(let id=0;id<16;id++){
      const r=obj.regions.ops[id];
      const alt=get({region:id,alternate:true}),paint=get({region:id,invert:true});
      const other=tile(alt),repaint=tile(paint);
      assert.notEqual(alt.regions.ops[id].source,r.source);
      assert.notEqual(paint.regions.ops[id].tint,r.tint);
      let n=0,j=0,detail=0,pigment=0;
      for(let i=0;i<idx.length;i++){
        const region=idx[i]?regions[2*j++]:-1;
        const delta=(arr)=>arr[4*i]!==base[4*i]||arr[4*i+1]!==base[4*i+1]||arr[4*i+2]!==base[4*i+2];
        assert.equal(other[4*i+3],base[4*i+3]);
        assert.equal(repaint[4*i+3],base[4*i+3]);
        if(region===id){n++;detail+=Number(delta(other));pigment+=Number(delta(repaint))}
        else {assert.ok(!delta(other));assert.ok(!delta(repaint))}
      }
      assert.equal(n,r.pixels);
      records.push({name,view,id,n,detail,pigment});
    }
  }
}
assert.equal(records.length,1792);
fs.writeFileSync('edits.json',JSON.stringify(records)+'\n');
for(const key of ['detail','pigment']){
  const count=records.filter(r=>r[key]>0).length;
  console.log(key,count,'nonzero interventions of',records.length);
}
