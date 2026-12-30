// Human keypoints are training annotations. No photographs are used.
// Estimate inverse document frequency once from the training catalog.
function humanEngine(bank){
  const base=clayEngine(bank),freq=new Map();
  const norm=w=>w.replace(/(ing|ed|es|s)$/,'');
  const library=bank.poses.map(o=>{
    const terms=[...new Set(o.tags.map(norm))];
    for(const t of terms)freq.set(t,(freq.get(t)||0)+1);
    return {...o,terms};
  });
  function run(text,seed=123,mode='posed',opt={}){
    const render=base.run(text,seed,'clay',opt);
    render.mode=mode;
    if(mode==='clay')return render;
    const words=text.toLowerCase().match(/[a-z]+/g)||[];
    const cue=/\b(person|people|men|man|woman|women|boy|girl|child|children|players?|skier|surfer|skateboarder|cyclist|runner|batter|rider)\b/i;
    if(!cue.test(text)||/\b(no|without|empty of)\s+(a |any )?(person|people|players?)\b/i.test(text))return render;
    const bag=new Set(words.map(norm));
    const aliases={motorbike:'motorcycle',table:'dining table',television:'tv','teddy-bear':'teddy bear'};
    const items=render.objects.filter(o=>!cue.test(o.term)&&o.kind!=='analogy'&&o.kind!=='part').slice(0,3);
    const type=o=>aliases[o.name]||o.name;
    const ranked=library.map((sample,i)=>{
      let score=0;
      for(const t of sample.terms)if(bag.has(t))score+=Math.log((library.length+1)/(1+freq.get(t)));
      for(const o of items)if(sample.boxes[type(o)])score+=4;
      return {score,i};
    }).sort((a,b)=>b.score-a.score);
    const state=(Math.imul(seed,2654435761)>>>0);
    const top=ranked.filter(q=>q.score>=ranked[0].score*.85).slice(0,10);
    const pick=mode==='random'?state%library.length:top[state%top.length].i;
    const src=library[pick],j=src.joints;
    const center=[0,1].map(k=>(Math.max(...j.map(p=>p[k]))+Math.min(...j.map(p=>p[k])))/2);
    const person={name:'person',term:'person',kind:'actor',key:seed,id:src.id,
      ink:({red:'#d35d43',blue:'#3b83be',white:'#efe8d3',yellow:'#f1bb40',green:'#579971'})[opt.color]||
        ['#e16843','#4384bd','#48967c','#e1a83c'][state%4],
      joints:j,center,xy:[...center],scale:1,ops:[]};
    const occupied=new Set();
    let place=0;
    for(const o of items){
      const id=type(o),box=src.boxes[id];
      if(mode==='posed'&&box&&!occupied.has(id)){
        o.xy=box.slice(0,2);
        o.scale=Math.max(24,Math.min(320,box[2]))/Math.max(...extent(o),20);
        o.anchor=id;occupied.add(id);
      }else{
        o.xy=[center[0]+(place%2?-1:1)*(195+Math.floor(place/2)*145),center[1]+30];place++;
        o.scale=138/Math.max(...extent(o),20);
      }
    }
    const objects=[...items,person];
    let lim=[-Infinity,-Infinity],lo=[Infinity,Infinity];
    for(const o of objects){
      const span=o===person?[260,260]:extent(o).map(d=>d*o.scale+10);
      for(let k=0;k<2;k++){
        const s=span[k]/2;lim[k]=Math.max(lim[k],o.xy[k]+s);lo[k]=Math.min(lo[k],o.xy[k]-s);
      }
    }
    const zoom=816/Math.max(...lim.map((v,k)=>v-lo[k]));
    for(const o of objects){o.scale*=zoom;o.xy=o.xy.map((v,k)=>512+zoom*(v-(lo[k]+lim[k])/2))}
    return {...render,objects,applied:false,relation:'actor',selection:{trainingImage:src.id,
      sourceTags:src.tags,aligned:[...occupied],candidates:top.map(e=>[library[e.i].id,e.score])}};
  }
  function draw(p){
    if(!p.objects.some(o=>o.kind==='actor'))return base.draw(p);
    return base.draw({...p,objects:p.objects.map(o=>o.kind==='actor'?{...o,
      ops:[{from:o.joints[0],arcs:[]}]}:o)});
  }
  return {run,draw};
}
function figure(c,o,p){
  const g=c.getContext('2d'),k=o.joints;
  g.resetTransform();g.clearRect(0,0,640,640);
  g.setTransform(2.2,0,0,2.2,320-2.2*o.center[0],320-2.2*o.center[1]);
  const edge='#182e41',shirt=o.ink,legs='#435973',skin=['#ce8b60','#f2b78c','#9d6042','#e8a378'][(o.key>>>7)%4];
  const mid=(i,j)=>k[i].map((v,n)=>(v+k[j][n])/2);
  const neck=mid(1,2),pelvis=mid(7,8),head=k[0];
  const unit=Math.min(1.18,Math.max(.7,Math.hypot(neck[0]-pelvis[0],neck[1]-pelvis[1])/61));
  function stroke(pts,width,paint,closed=false){
    g.lineCap=g.lineJoin='round';g.beginPath();g.moveTo(...pts[0]);
    for(const q of pts.slice(1))g.lineTo(...q);
    if(closed)g.closePath();
    for(const [w,color] of [[width+4,edge],[width,paint]]){
      g.strokeStyle=color;g.lineWidth=w*unit;g.stroke();
      if(closed){g.fillStyle=color;g.fill()}
    }
  }
  function dot(x,y,r,color){
    g.beginPath();g.arc(x,y,r*unit,0,2*Math.PI);
    g.fillStyle=color;g.fill();
  }
  for(let i=0;i<2;i++){
    stroke([k[7+i],k[9+i],k[11+i]],17,legs);
    const ankle=k[11+i];
    stroke([ankle,[ankle[0]+(i?-10:10)*unit,ankle[1]+3]],10,edge);
  }
  stroke([head,neck],11,skin);
  stroke([k[1],k[2],k[8],k[7]],14,shirt,true);
  for(let i=0;i<2;i++){
    stroke([k[3+i],k[5+i]],10,skin);
    stroke([k[1+i],k[3+i]],15,shirt);
    dot(...k[5+i],8,edge);dot(...k[5+i],6,skin);
  }
  const [x,y]=head;
  dot(x,y,18,edge);dot(x,y+unit*2,15,skin);
  stroke([[x-13*unit,y-5*unit],[x-7*unit,y-12*unit],[x+9*unit,y-10*unit]],7,edge);
  dot(x-5*unit,y+unit,2,edge);dot(x+5*unit,y+unit,2,edge);
  g.resetTransform();if(p.shade)illuminate(g,p);return c;
}
