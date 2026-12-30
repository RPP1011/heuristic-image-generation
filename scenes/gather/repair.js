// Use the new operation only if the earlier generator missed a group.
// Return exactly one of the two existing plans. No image or score inspection.
function repairEngine(bank){
  const impl=gatherEngine(bank);
  function run(text,seed=123,mode='repair',opts={}){
    if(mode!=='repair')return impl.run(text,seed,mode,opts);
    const proposed=impl.run(text,seed,'gather',opts),c=proposed.cluster;
    const old=impl.run(text,seed,'habitat',opts);
    if(!c)return old;
    const have=old.objects.filter(o=>o.name===c.name||o.category===c.name||o.term===c.term).length;
    return have===c.n?old:proposed;
  }
  return {run,draw:impl.draw,layout:impl.layout};
}
