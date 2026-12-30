// Appearance parameters only. The syntax engine owns the entire layout.
function fusionEngine(bank){
  const syntax=syntaxEngine(bank);
  function run(text,seed=123,mode='fusion',opts={}){
    if(!['compose','mask','mean','natural','fusion'].includes(mode))throw Error('Unknown appearance mode');
    const p=syntax.run(text,seed,'compose',opts);
    p.mode=mode;
    if(mode==='compose')return p;
    const nodes=p.layout.active?p.layout.nodes:syntax.parse(text).nodes;
    for(const [i,o] of p.objects.entries()){
      const views=bank.fields[o.category];
      if(!o.lines||!views?.length)continue;
      const view=i===0&&opts.view!=null?opts.view%views.length:(o.key>>>13)%views.length;
      const v=views[view],t=mode==='mean'||mode==='mask'?.5:((o.key>>>1)%4096)/4095;
      const node=p.layout.active?nodes[i]:nodes.find(n=>n.category===o.category);
      const explicit=!!((i===0&&opts.color)||node?.color);
      const weights=v.weights[0].map((w,j)=>w*(1-t)+t*v.weights[1][j]);
      o.photo={view,t,weights,sources:v.sources,ratio:v.ratio,flip:!!(o.key&1),
        theta:i===0?p.selection?.register?.theta||0:0,
        tint:mode==='mask'||(mode==='fusion'&&explicit)?o.ink:null};
    }
    return p;
  }
  return {run,draw:syntax.draw};
}

function photoLayer(c,tile,o,p,fields){
  const f=o.photo,v=fields[o.category][f.view];
  const idx=atob(v.index),pal=atob(v.palette);
  const ctx=tile.getContext('2d'),im=ctx.createImageData(128,128),d=im.data;
  const rgb=f.tint?.slice(1).match(/../g).map(s=>parseInt(s,16));
  const colors=[];
  let mass=0,total=0;
  for(let j=0;j<pal.length;j+=6){
    const col=[0,1,2].map(k=>(1-f.t)*pal.charCodeAt(j+k)+f.t*pal.charCodeAt(j+k+3));
    colors.push([...col,.25*col[0]+.60*col[1]+.15*col[2]]);
  }
  for(let i=0;i<idx.length;i++){
    const code=idx.charCodeAt(i);
    if(code){mass++;total+=colors[code-1][3]}
  }
  for(let i=0;i<idx.length;i++){
    const code=idx.charCodeAt(i);
    if(!code)continue;
    const color=colors[code-1],dl=color[3]-total/mass;
    for(let k=0;k<3;k++){
      const paint=rgb?.[k];
      d[4*i+k]=p.mode==='mask'?paint:!rgb?color[k]:
        paint+dl*(dl<0?.33+.004*paint:1.21-.0036*paint)+.12*(color[k]-color[3]);
    }
    d[4*i+3]=255;
  }
  ctx.putImageData(im,0,0);
  const g=c.getContext('2d'),w=528*Math.min(1,f.ratio),h=528*Math.min(1,1/f.ratio);
  g.save();g.translate(320,320);g.rotate(f.theta);g.scale(f.flip?-1:1,1);
  g.drawImage(tile,-w/2,-h/2,w,h);g.restore();
  if(p.shade)illuminate(g,p);
  return c;
}
