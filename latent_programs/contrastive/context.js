// The silhouettes are fixed inputs to decoding. They never depend on evaluation labels.
const evidencePanel=$('why');
function explainTrial(index) {
  evidencePanel.replaceChildren();
  const element=(tag,text,host)=>{
    const node=document.createElement(tag);
    if(text!==null)node.textContent=text;
    host.append(node);
    return node;
  };
  for(const [j,entry] of audit[index].entries()) {
    const [word,pose,profiles,sources]=entry;
    const block=element('div',null,evidencePanel);
    block.className='selection';
    element('strong',word+'   ·   Pose '+(pose+1)+'   ·   Group '+(j+2),block);
    const list=element('div',null,block);
    list.className='outlines';
    for(const [i,data] of profiles.entries()){
      const item=element('div',null,list);
      item.className='outline'+(String(i)===$('fit').value?' active':'');
      const cv=element('canvas',null,item);cv.width=cv.height=48;
      const ctx=cv.getContext('2d'),bits=atob(data);
      ctx.fillStyle='#156054';
      for(let p=0;p<2304;p++) {
        if(bits.charCodeAt(p>>3)&(128>>(p%8)))ctx.fillRect(p%48,Math.floor(p/48),1,1);
      }
      element('small',['Previous','All photos','Exclusion'][i],item);
    }
    const table=element('table',null,block);
    const head=element('tr',null,table);
    for(const t of ['Photo','Rival word','Subject','Rival'])element('th',t,head);
    for(const [i,[key,v,t,r]] of sources.entries()) {
      const row=element('tr',null,table);
      const summary=x=>x[0]?(x[0]-x[2])+' / '+x[0]:'—';
      for(const s of ['ABC'[i]+' · '+key,v||'—',summary(t),summary(r)])element('td',s,row);
    }
  }
}
