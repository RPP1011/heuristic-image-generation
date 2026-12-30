// A scene phrase picks a family. A seed recombines four masked training fields.
function habitatEngine(bank){
  const old=inlayEngine(bank),families=Object.keys(bank.places);
  function rank(query){
    const words=[...new Set(query.toLowerCase().match(/[a-z]+/g)||[])];
    return families.map(name=>{
      const family=bank.places[name];
      const cues=words.map(w=>[w,family.tokens[w]||0]).filter(x=>x[1]>0).sort((a,b)=>b[1]-a[1]).slice(0,5);
      const direct=(' '+words.join(' ')+' ').includes(' '+name+' ');
      return {name,n:family.n,cues,direct,score:(direct?9:0)+cues.reduce((a,x,i)=>a+x[1]/(1+i*.7),0)};
    }).sort((a,b)=>b.score-a.score);
  }
  function run(text,seed=123,mode='habitat',opts={}){
    if(!['inlay','blind','tone','patch','habitat'].includes(mode))throw Error('Unknown renderer');
    const match=/^(.*?)\s+with\s+(.+?)\s+in the background[.!]?$/i.exec(text.trim());
    const subject=match?match[1]:text;
    const query=opts.setting?.trim()||(match?match[2]:text);
    const p=old.run(subject,seed,'inlay',opts);
    p.text=text;p.mode=mode;
    if(mode==='inlay')return p;
    const random=sceneRng((seed^(opts.sceneSeed??0))>>>0);
    const randomFamily=families[Math.floor(random()*families.length)];
    const scores=mode==='blind'?[]:rank(query);
    const name=opts.place||((scores[0]?.score>0)?scores[0].name:randomFamily);
    const family=bank.places[name];
    if(!family)throw Error('Unknown setting');
    const examples=family.examples;
    const order=Array.from({length:25},(_,i)=>i%4);
    for(let i=order.length-1;i>0;i--){
      const j=Math.floor(random()*(i+1));[order[i],order[j]]=[order[j],order[i]];
    }
    const fit=matchTiles(examples,order,random);
    p.background={name,query,subject,manual:!!opts.place,blind:mode==='blind',fallback:!opts.place&&!scores[0]?.score,
      candidates:scores.slice(0,3),sources:examples.map(x=>x.source),initial:order,
      tiles:mode==='patch'?order:fit.best,before:fit.before,after:fit.after,flip:random()<.5,
      amount:opts.backdrop??1,showGrid:!!opts.showGrid,solo:!!opts.solo};
    return p;
  }
  return {run,draw:old.draw};
}
function sceneRng(seed){
  let state=seed>>>0;
  return ()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296};
}
function fieldRGB(x){
  const img=atob(x.index),pal=atob(x.palette),rgb=new Uint8Array(43200);
  for(let i=0;i<img.length;i++){
    const j=3*img.charCodeAt(i);
    for(let c=0;c<3;c++)rgb[3*i+c]=pal.charCodeAt(j+c);
  }
  return rgb;
}
function matchTiles(examples,order,random){
  const images=examples.map(fieldRGB),edges=[];
  // Compare colors on both sides of each potential overlap.
  for(let i=0;i<25;i++)for(const d of [1,5]){
    if(d===1?i%5===4:i>=20)continue;
    const costs=new Float32Array(16);
    for(let a=0;a<4;a++)for(let b=a+1;b<4;b++){
      let sum=0;
      for(let along=0;along<24;along+=2)for(const across of [22,24,26]){
        const x=i%5*24+(d===1?across:along),y=Math.floor(i/5)*24+(d===1?along:across);
        for(let c=0;c<3;c++){
          const k=(y*120+x)*3+c;sum+=Math.abs(images[a][k]-images[b][k]);
        }
      }
      costs[4*a+b]=costs[4*b+a]=sum/108;
    }
    edges.push([i,i+d,costs]);
  }
  function energy(t){
    let total=0;
    for(const [a,b,c] of edges)total+=c[4*t[a]+t[b]];
    return total/edges.length;
  }
  const t=order.slice(),before=energy(t);
  let best=t.slice(),current=before,after=before;
  for(let k=0;k<850;k++){
    const a=Math.floor(random()*25),b=Math.floor(random()*25);
    if(t[a]===t[b])continue;
    [t[a],t[b]]=[t[b],t[a]];
    const v=energy(t),temperature=2.8*(1-k/850)**2;
    if(v<=current||random()<Math.exp((current-v)/temperature)){
      current=v;
      if(v<after){after=v;best=t.slice()}
    }else [t[a],t[b]]=[t[b],t[a]];
  }
  return {before,after,best};
}
function paintSetting(g,plan,bank,surface){
  const p=plan.background,images=bank.places[p.name].examples.map(fieldRGB);
  const rgb=new Uint8ClampedArray(120*120*3);
  const axis=Array.from({length:120},(_,i)=>{
    const t=(i+.5)/24,j=Math.round(t),d=t-j;
    if(j>0&&j<5&&Math.abs(d)<.17){
      const f=(d+.17)/.34,w=f*f*(3-2*f);
      return [[j-1,1-w],[j,w]];
    }
    return [[Math.floor(t),1]];
  });
  for(let y=0;y<120;y++)for(let x=0;x<120;x++){
    const k=(y*120+x)*3;
    for(let c=0;c<3;c++){
      let s=0;
      for(const [a,u] of axis[y])for(const [b,v] of axis[x])s+=u*v*images[p.tiles[5*a+b]][k+c];
      rgb[k+c]=s;
    }
  }
  const n=plan.mode==='tone'?6:120,b=120/n;
  const canvas=surface(n),ctx=canvas.getContext('2d'),im=ctx.createImageData(n,n);
  for(let i=0;i<n*n;i++){
    for(let c=0;c<3;c++){
      let sum=0;
      for(let y=0;y<b;y++)for(let x=0;x<b;x++){
        sum+=rgb[((Math.floor(i/n)*b+y)*120+(i%n*b+x))*3+c];
      }
      im.data[4*i+c]=sum/(b*b);
    }
    im.data[4*i+3]=255;
  }
  ctx.putImageData(im,0,0);
  g.save();g.globalAlpha=p.amount;
  if(p.flip){g.translate(1024,0);g.scale(-1,1)}
  g.drawImage(canvas,0,0,1024,1024);
  if(p.showGrid){
    g.globalAlpha=.45;g.font='bold 32px system-ui';
    for(let i=0;i<25;i++){
      const x=i%5*204.8,y=Math.floor(i/5)*204.8;
      g.fillStyle=['#28b4b3','#eb8956','#ae7cff','#d4de63'][p.tiles[i]];
      g.fillRect(x,y,204.8,204.8);g.strokeStyle='white';g.lineWidth=3;g.strokeRect(x,y,204.8,204.8);
      g.save();g.translate(x+94,y+116);if(p.flip)g.scale(-1,1);g.fillStyle='#07101a';g.fillText(String(p.tiles[i]+1),0,0);g.restore();
    }
  }
  g.restore();
}
