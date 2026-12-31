// Choose a subject AFTER placement. The unedited program and probes remain reproducible.
function castScores(model,category,text,mode){
  const cues=Object.entries(model.cues).filter(([k,words])=>
    new RegExp('\\b('+words.split(' ').join('|')+')\\b','i').test(text)).map(([k])=>k);
  return model.groups[category].map((part,i)=>{
    const evidence=cues.map(k=>[k,part.cues[k]]);
    const match=evidence.reduce((s,[k,v])=>s+v,0)/Math.sqrt(Math.max(1,cues.length));
    const score=part.quality+(mode==='quality'?0:1.4*match);
    return {slot:i,image:part.image,quality:part.quality,evidence,score};
  });
}
function castSample(scores,seed,mode,avoid){
  if(mode==='best')return scores.reduce((a,b)=>b.score>a.score?b:a).slot;
  // Same random variates for the two stochastic variants.
  let state=seed>>>0,best=-Infinity,pick=0;
  for(const r of scores){
    state=(Math.imul(1664525,state)+1013904223)>>>0;
    const u=(state+.5)/4294967296;
    const v=r.score-2.2*Number(avoid.has(r.image))-.75*Math.log(-Math.log(u));
    if(v>best){best=v;pick=r.slot}
  }
  return pick;
}
function assignCast(all,p,bank,db,surface){
  const cast=p.cast;
  if(!cast)return;
  cast.layers=[];
  const seen=new Set();
  for(const [i,a] of all.entries()){
    const original=a.o,q=original.ordinal;
    if(!q)continue;
    const name=original.category,from=original.photo.view*3+q.index;
    const scores=castScores(bank.cast,name,p.text,cast.mode);
    const selected=cast.mode==='perch'?from:cast.fixed>=0?cast.fixed:
      castSample(scores,original.key,cast.mode,seen);
    const view=Math.floor(selected/3),index=selected%3;
    const rank=scores[selected],detail=bank.cast.groups[name][selected];
    seen.add(rank.image);
    const rec={name,layer:i,from,selected,photo:detail.image,scores,detail,
      frame:a.box.slice(),sources:bank.fields[name][view].sources};
    cast.layers.push(rec);
    if(selected===from){rec.output=a.box.slice();continue}
    const v=bank.fields[name][view];
    const o={...original,photo:{...original.photo,view,sources:v.sources,ratio:v.ratio}};
    mapClarity({objects:[o]},bank,p.clarity.style,p.clarity.warp,index);
    if(o.ordinal.source!==rank.image)throw Error('Source index mismatch');
    const c=ordinalLayer(surface(640),o,bank);
    const b=anchorBounds(c,o,db.model);
    const [l,t,r,bot]=a.box,[x,y,X,Y]=b.box;
    // Preserve the existing maximum extent, horizontal midpoint and baseline.
    const scale=Math.max(r-l,bot-t)/Math.max(X-x,Y-y);
    const cx=.5*(l+r),cx0=.5*(x+X);
    o.xy=[cx+(o.xy[0]-cx0)*scale,bot+(o.xy[1]-Y)*scale];
    o.scale*=scale;
    Object.assign(a,anchorBounds(c,o,db.model));
    rec.output=a.box.slice();
    rec.effective={xy:o.xy,scale:o.scale,ordinal:o.ordinal};
  }
}

function showCast(plan,bank){
  const rows=plan.cast.layers,container=$('candidates');
  container.replaceChildren();
  $('fixedSource').disabled=!rows.length||plan.cast.mode==='perch';
  $('castNote').textContent=rows.map(r=>r.name+' · '+r.sources[r.selected%3].author+
    ' · '+(r.detail.border?'touches frame':'inside frame')+
    ' · cues '+(r.scores[0].evidence.map(e=>e[0]).join(', ')||'none')).join(' / ')||'No fitted photo subject here.';
  $('origin').hidden=rows.length>0&&plan.cast.mode!=='perch';
  for(const row of rows){
    const h=document.createElement('p');h.textContent=row.name+' · click a rank map to select its slot for all subjects';container.append(h);
    for(const r of row.scores){
      const btn=document.createElement('button'),c=document.createElement('canvas');
      btn.type='button';btn.style.cssText='display:flex;align-items:center;width:100%;text-align:left;gap:9px;margin-top:5px;font-size:12px';
      c.width=c.height=128;c.style.cssText='width:62px;flex-shrink:0';
      const g=c.getContext('2d'),im=g.createImageData(128,128);
      const f=atob(bank.ranks[row.name][Math.floor(r.slot/3)][r.slot%3].field);
      for(let i=0;i<f.length;i++){
        const v=f.charCodeAt(i);im.data.set([v,v,v,v?255:0],4*i);
      }
      g.putImageData(im,0,0);
      const detail=document.createElement('span');
      detail.textContent=(r.slot===row.selected?'✓ ':'')+'#'+(r.slot+1)+' · shape '+r.quality.toFixed(2)+
        ' · total '+r.score.toFixed(2)+' '+r.evidence.map(([k,v])=>k+' '+v.toFixed(2)).join(' ');
      btn.append(c,detail);
      btn.onclick=()=>{if($('policy').value==='perch')$('policy').value='cast';$('fixedSource').value=r.slot;paint()};
      container.append(btn);
    }
  }
}
