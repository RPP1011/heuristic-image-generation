// All new detail is applied to the existing pen program after assembly.
// No renderer reads a caption list, score, image, or learned neural weights.
function clayEngine(bank){
  const core=assemblyEngine(bank);
  function run(text,seed=123,mode='clay',options={}){
    if(!['contact','hollow','structure','light','clay'].includes(mode))throw Error('Unknown renderer');
    const p=core.run(text,seed,'contact',options);
    p.mode=mode;
    p.light=options.light??225;p.depth=Math.min(2,Math.max(0,options.depth??1));
    p.shade=['light','clay'].includes(mode)&&!p.outline;
    const detail=['structure','clay'].includes(mode);
    for(const o of p.objects){
      if(o.kind!=='part')continue;
      if(o.term==='handle'&&(detail||mode==='hollow')){
        // Paint the outside contour as a tube instead of filling the loop.
        o.finish='tube';
      }else if(detail&&o.term==='dial'){
        // Place a clock housing at the host center. Register its hub to the
        // drawing's joint (the nearest endpoints of the two longest paths).
        const body=p.objects[0];
        o.finish='clock';o.xy=[...body.xy];
        const span=extent(body);
        o.scale=body.scale*Math.max(80,Math.min(...span))*.64/236;
      }else if(detail&&o.term==='wheels')o.finish='spokes';
      else if(detail&&o.term==='wings')o.finish='veins';
    }
    return p;
  }
  return {run,draw:core.draw,parse:core.parse};
}
function extent(o){
  const pts=o.ops.flatMap(s=>[s.from,...s.arcs.map(a=>a.to)]);
  return [0,1].map(k=>{
    const q=pts.map(v=>v[k]);return Math.max(...q)-Math.min(...q);
  });
}
function finishLayer(c,o,p,path){
  if(!o.finish&&!p.shade)return c;
  const g=c.getContext('2d',{willReadFrequently:true});
  const [w,h]=extent(o),r=Math.min(w,h)/2;
  const ink=p.outline?o.ink:'#1a2938',fill=p.outline?'#fff8ed':o.ink;
  g.save();
  g.lineJoin=g.lineCap='round';
  function clear(){g.resetTransform();g.clearRect(0,0,640,640);g.setTransform(2.2,0,0,2.2,320,320)}
  function disk(radius,color,border=0){
    g.beginPath();g.arc(0,0,radius,0,2*Math.PI);
    g.fillStyle=color;g.fill();
    if(border){g.strokeStyle=ink;g.lineWidth=border;g.stroke()}
  }
  function ray(from,to,a,color,size){
    g.strokeStyle=color;g.lineWidth=size;
    g.beginPath();g.moveTo(from*Math.cos(a),from*Math.sin(a));g.lineTo(to*Math.cos(a),to*Math.sin(a));g.stroke();
  }
  if(o.finish==='tube'){
    clear();g.translate(-o.center[0],-o.center[1]);
    const line=o.ops[0],tube=Math.max(8,.28*r);
    for(const [size,color] of [[tube+1.6*p.width,ink],[tube,fill]]){
      g.strokeStyle=color;g.lineWidth=size;
      path(g,line);
    }
  }else if(o.finish==='clock'){
    clear();
    disk(118,fill,p.width);disk(99,'#fffae9',4);
    for(let i=0;i<12;i++)ray(i%3===0?75:83,90,i*Math.PI/6,ink,i%3===0?7:4);
    const seg=o.ops.map(s=>[s.from,s.arcs.at(-1).to]);
    const len=([a,b])=>Math.hypot(a[0]-b[0],a[1]-b[1]);
    seg.sort((a,b)=>len(b)-len(a));
    let best=Infinity,angles=[];
    for(let i of [0,1])for(let j of [0,1]){
      const gap=len([seg[0][i],seg[1][j]]);
      if(gap<best){
        best=gap;
        angles=[i,j].map((u,k)=>Math.atan2(seg[k][1-u][1]-seg[k][u][1],seg[k][1-u][0]-seg[k][u][0]));
      }
    }
    ray(-8,74,angles[0],ink,8);ray(-8,53,angles[1],ink,12);
    ray(0,68,angles[0],o.ink,4);ray(0,49,angles[1],o.ink,7);disk(9,fill,3);
  }else if(o.finish==='spokes'){
    g.translate(...o.center);
    disk(.78*r,ink);disk(.56*r,'#fdf2d9');
    for(let i=0;i<6;i++)ray(0,.6*r,i*Math.PI/3,ink,r*.11);
    disk(.24*r,fill,.09*r);
  }else if(o.finish==='veins'){
    // Clip tapered branches to the donor alpha, independently on each wing.
    g.translate(...o.center);
    g.globalCompositeOperation='source-atop';
    g.scale(o.rule.side==='left'?-1:1,1);
    g.lineWidth=2.5;g.strokeStyle='#192938a8';
    for(const sign of [-1,1]){
      for(const v of [.19,.40]){
        g.beginPath();g.moveTo(-.48*w,0);
        g.quadraticCurveTo(.05*w,sign*v*h*.25,.53*w,sign*v*h);g.stroke();
      }
    }
  }
  g.restore();
  g.resetTransform();
  if(p.shade)illuminate(g,p);
  return c;
}
// A two-pass chamfer transform approximates distance to the outer surface.
// The height field is the square root of distance with a softened ridge.
// Finite differences supply normals for diffuse light and a broad highlight.
function illuminate(g,p){
  const W=640,N=W*W,im=g.getImageData(0,0,W,W),rgba=im.data;
  let a=new Float32Array(N),b=new Float32Array(N);
  for(let i=W+1;i<N-W-1;i++)if(rgba[4*i+3]>96)
    a[i]=Math.min(1+Math.min(a[i-1],a[i-W]),1.414+Math.min(a[i-W-1],a[i-W+1]));
  let peak=1;
  for(let i=N-W-2;i>W;i--)if(a[i]){
    a[i]=Math.min(a[i],1+Math.min(a[i+1],a[i+W]),1.414+Math.min(a[i+W+1],a[i+W-1]));
    peak=Math.max(peak,a[i]);
  }
  for(let i=0;i<N;i++)a[i]=Math.sqrt(a[i]*peak);
  const radius=Math.max(1,Math.round(peak*.096));
  // Two separable running box filters smooth the medial axis.
  for(let pass=0;pass<4;pass++){
    const stride=pass%2?W:1,step=pass%2?1:W,n=radius*2+1;
    for(let j=0;j<W;j++){
      const start=j*step;
      let sum=0;
      for(let k=0;k<radius;k++)sum+=a[start+k*stride];
      for(let k=0;k<W;k++){
        if(k+radius<W)sum+=a[start+(k+radius)*stride];
        if(k>radius)sum-=a[start+(k-radius-1)*stride];
        b[start+k*stride]=sum/n;
      }
    }
    [a,b]=[b,a];
  }
  const az=p.light*Math.PI/180,x=.82*Math.cos(az),y=.82*Math.sin(az);
  for(let i=W+1;i<N-W-1;i++){
    const j=i*4;if(!rgba[j+3])continue;
    const dx=.72*p.depth*(a[i-1]-a[i+1]),dy=.72*p.depth*(a[i-W]-a[i+W]);
    const inv=1/Math.sqrt(1+dx*dx+dy*dy);
    const slope=x*dx+y*dy;
    const lambert=Math.max(0,(slope+.5724)*inv);
    const half=Math.min(1,Math.max(0,(slope+1.5724)*inv/1.7734));
    const gloss=57*Math.pow(half,35);
    const v=.52+.60*lambert+.04*a[i]/peak;
    for(let k=0;k<3;k++)rgba[j+k]=rgba[j+k]*v+gloss+(k===2?9*(1-lambert):0);
  }
  g.putImageData(im,0,0);
}
