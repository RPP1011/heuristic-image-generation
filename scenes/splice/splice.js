// A cut runs along rows (axis 0) or columns (axis 1) of the 128 x 128 field.
// Donor indices are local to the three photo records in this view.
function mapCuts(plan,bank,mode,show){
  plan.assembly={mode,show};
  const notes=[];
  for(const o of plan.objects){
    const q=o.ordinal;
    if(!q||mode==='chroma')continue;
    const spec=bank.cuts[o.category][o.photo.view][q.index][mode];
    q.join={...spec,show,images:spec.order.map(j=>o.photo.sources[j].image)};
    const summary=spec.order.map(j=>
      (100*spec.share[j]).toFixed(1)+'% '+o.photo.sources[j].author).join(' · ');
    notes.push(o.name+' · '+(spec.axis?'top to bottom':'left to right')+' before pose · '+summary);
  }
  $('ownership').textContent=notes.join(' / ')||(mode==='chroma'?'Single structure source.':'No fitted joins in this scene.');
  $('donorMap').disabled=!notes.length;
}
function assemble(fields,spec){
  const ranks=fields.map(x=>atob(x.field)),cuts=spec.paths.map(s=>atob(s));
  const result=new Uint8Array(16384),labels=new Uint8Array(16384);
  for(let y=0;y<128;y++){
    const a=cuts[0].charCodeAt(y),b=cuts.length>1?cuts[1].charCodeAt(y):128;
    for(let x=0;x<128;x++){
      const idx=spec.axis?x*128+y:y*128+x;
      const donor=spec.order[x<a?0:x<b?1:2];
      labels[idx]=donor;
      result[idx]=ranks[donor].charCodeAt(idx);
    }
  }
  return [String.fromCharCode(...result),labels];
}
const swatches=[[239,95,52],[9,187,181],[155,103,246]];
