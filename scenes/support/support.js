// Estimate the support site, then register the lower contour to visible material.
function supportModel(db,engine,solver,rig,land){
  const base=cameraModel(db,engine,solver,rig,land);
  const {stats,fabric}=db.supports;
  const clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
  const newCanvas=(n=1024)=>{
    const c=document.createElement('canvas');c.width=c.height=n;return c;
  };
  function estimate(a,b){
    const row=stats[b]||stats['*'],pair=stats[a+'|'+b],n=pair?.n||0;
    const w=n/(n+12);
    return {surface:row.n,pair:n,weight:w,values:row.med.map((x,i)=>x+(pair?pair.med[i]-x:0)*w)};
  }
  function run(text,seed,mode='contact',edit={}){
    if(!['camera','boxes','snap','contact','solid','seat'].includes(mode))throw Error('Unknown support mode');
    const material=text.toLowerCase().match(/\b(?:on|atop)\s+(?:[a-z]+\s+){0,4}(blanket|pillow|rug)\b/)?.[1];
    // The bed is a temporary furniture slot for the legacy solver.
    const parsed=material&&mode!=='camera'?text.replace(new RegExp('\\b'+material+'\\b','i'),'bed'):text;
    let p=base.run(parsed,seed,'camera',edit);
    const link=p.links.find(e=>e.r==='on'||(e.r==='ride'&&e.term.startsWith('sit')));
    const usable=link&&p.objects.length===2&&p.objects.every(o=>o.form&&!o.pose)
      &&(stats[p.objects[link.t].name]||material);
    if(!usable){
      if(parsed!==text)p=base.run(text,seed,'camera',edit);
      p.support={mode,active:false,reason:'Requires two objects linked by a supported surface relation.'};
      return p;
    }
    const a=p.objects[link.s],b=p.objects[link.t];
    if(material&&parsed!==text&&b.name==='bed'){
      const choices=fabric[material],id=(seed>>>0)%choices.length;
      b.name=b.term=b.label=material;b.ids=[choices[id].id];b.fabric=id;
      delete b.form;delete b.selection;
      p.setting=land.infer(text,seed);
      if(p.focus===link.t)p.focus=-1;
    }
    const model=estimate(a.name,b.name);
    p.support={mode,active:true,s:link.s,t:link.t,model,original:p.objects.map(o=>o.box.slice()),
      shift:edit.shift??0,pressure:edit.pressure??0};
    return p;
  }
  async function layer(p,i){
    const o=p.objects[i];
    if(o.fabric===undefined)return base.mixed.models.contrast.forms.layer(p,i);
    const src=fabric[o.name][o.fabric];
    const im=new Image();im.src='data:image/webp;base64,'+src.pixels;await im.decode();
    const canvas=newCanvas(256);canvas.getContext('2d').drawImage(im,20.48,20.48,215.04,215.04);
    return {canvas,args:o.box.slice()};
  }
  function args([x,y,w,h]){return [x-w*.08/.84,y-h*.08/.84,w/.84,h/.84]}
  function alpha(layer){
    const c=newCanvas(96),g=c.getContext('2d',{willReadFrequently:true});
    g.drawImage(layer.canvas,20.48,20.48,215.04,215.04,0,0,96,96);
    const d=g.getImageData(0,0,96,96).data,mask=new Uint8Array(9216),edge=[],points=[];
    for(let x=0;x<96;x++){
      let bottom=-1;
      for(let y=0;y<96;y++)if(d[(96*y+x)*4+3]>=128){
        mask[96*y+x]=1;bottom=y;
        if(x%3===0&&y%3===0)points.push([x/96,y/96]);
      }
      if(bottom>=0)edge.push([(x+.5)/96,(bottom+1)/96]);
    }
    return {edge,points,mask};
  }
  function inspect(A,B,a,b,site){
    const [x,y,w,h]=a,[l,t,W,H]=b;
    let hits=0,reward=0,overlap=0;
    for(const [u,v] of A.edge){
      const i=Math.floor(96*(x+w*u-l)/W),j=Math.floor(96*(y+h*v-t)/H);
      if(i<0||i>95||j< -3||j>95)continue;
      for(let d=0;d<=3&&j+d<96;d++)if(j+d>=0&&B.mask[(j+d)*96+i]){
        hits++;
        reward+=site[12*((j+d)>>3)+(i>>3)]/255;
        break;
      }
    }
    for(const [u,v] of A.points){
      const i=Math.floor(96*(x+w*u-l)/W),j=Math.floor(96*(y+h*v-t)/H);
      if(i>=0&&j>=0&&i<96&&j<96&&B.mask[96*j+i])overlap++;
    }
    return {touch:hits/Math.max(1,A.edge.length),site:reward/Math.max(1,A.edge.length),
      hidden:Math.min(1,overlap*w*h/(W*H*Math.max(1,B.points.length)))};
  }
  function place(p,A,B){
    const op=p.support,a=p.objects[op.s],b=p.objects[op.t];
    const site=(stats[b.name]||stats['*']).site;
    const [z,cx,cy,contact]=op.model.values;
    const orig=op.original;
    const dims=box=>box.slice(2).map(v=>v/Math.max(box[2],box[3]));
    const [w,h]=dims(orig[op.s]).map(x=>x*clamp(Math.exp(z),.23,.96));
    const [W,H]=b.fabric===undefined?dims(orig[op.t]):dims([0,0,fabric[b.name][b.fabric].aspect,1]);
    const box=([u,v])=>[u*W-w/2,v*H-h,w,h];
    const target=[clamp(cx+op.shift,.12,.88),clamp(cy+op.pressure,0,.98)];
    const assess=uv=>inspect(A,B,box(uv),[0,0,W,H],site);
    op.previous=inspect(A,B,orig[op.s],orig[op.t],site);
    op.predicted=assess(target);
    if(op.mode==='camera'){op.chosen=op.previous;return}
    let best=Infinity,chosen;
    const k=op.mode==='boxes'?0:6;
    for(let j=-k;j<=k;j++)for(let i=-k;i<=k;i++){
      const uv=[target[0]+.033*i,target[1]+.045*j];
      if(uv[0]<.05||uv[0]>.95||uv[1]<-.04||uv[1]>1.03)continue;
      const m=assess(uv);
      const score=.006*(i*i+j*j)+2.2*Math.max(.55,contact)*Math.max(0,.70-m.touch)
        +3*Math.max(0,m.hidden-.48)-.27*m.site;
      if(score<best){best=score;chosen={uv,...m}}
    }
    op.chosen=chosen;
    const [x,y]=box(chosen.uv);
    const l=Math.min(0,x),t=Math.min(0,y),r=Math.max(W,x+w),bot=Math.max(H,y+h);
    const span=Math.max(...orig.flatMap(o=>o.slice(2)));
    const s=Math.min(clamp(span*1.12,440,882),962/(r-l),944/(bot-t));
    const center=orig[op.t].slice(0,2).map((v,i)=>v+orig[op.t][2+i]*.5);
    const X=clamp(center[0]-W*s/2,28-l*s,996-r*s);
    const Y=clamp(center[1]-H*s/2,30-t*s,984-bot*s);
    a.box=[X+x*s,Y+y*s,w*s,h*s];b.box=[X,Y,W*s,H*s];
    a.depth=1;b.depth=0;
  }
  // Diagnostic substitution. Never use the image evaluator for choosing a shape.
  const model=base.mixed.models.contrast;
  function tableLayer(p,i){
    const o=p.objects[i],k=o.key>>>0;
    const canvas=newCanvas(768),g=canvas.getContext('2d');
    g.translate(.08*768,.08*768);g.scale(.84*768/1000,.84*768/1000);
    const tone=[[166,103,56],[187,133,81],[138,82,48],[204,151,93]][k%4];
    const ink=x=>'rgb('+tone.map(n=>Math.round(n*x)).join(',')+')';
    const d=270+(k%113),r=100+(k%47);
    function poly(fill,...xy){
      g.beginPath();g.moveTo(xy[0],xy[1]);
      for(let j=2;j<xy.length;j+=2)g.lineTo(xy[j],xy[j+1]);
      g.closePath();g.fillStyle=fill;g.fill();
    }
    function grad(x,y,X,Y,a,b){
      const v=g.createLinearGradient(x,y,X,Y);
      v.addColorStop(0,ink(a));v.addColorStop(1,ink(b));return v;
    }
    function leg(x,y,z,w){
      poly(grad(x,y,x,z,.43,.88),x,y,x+w,y,x+w*.86,z,x+w*.07,z);
      const u=x<500?x+w:x;
      const l=x<500?25:-25;
      poly(ink(.53),u,y,u+l,y-20,u+l*.63,z-18,u-l*.30,z);
    }
    leg(r+24,30,755,52);leg(924-r,30,755,52);
    poly(ink(.46),50,d,950,d,950,d+118,50,d+118);
    leg(42,d,1000,72);leg(886,d,1000,72);
    poly(grad(0,d,0,d+78,.94,.58),0,d,1000,d,1000,d+67,0,d+67);
    poly(grad(0,0,0,d,1.31,1.05),r,0,1000-r,0,1000,d,0,d);
    g.save();g.clip();
    let n=k;
    function rand(){n=(Math.imul(n,1664525)+1013904223)>>>0;return n/4294967296}
    for(let j=0;j<260;j++){
      const y=d*rand(),x=rand()*1050-130;
      g.beginPath();g.moveTo(x,y);
      g.bezierCurveTo(x+120,y+rand()*7,x+200,y-rand()*6,x+400,y);
      g.strokeStyle=j%2?'rgba(109,51,14,.13)':'rgba(255,234,177,.18)';
      g.lineWidth=.6+rand()*2;g.stroke();
    }
    g.restore();g.fillStyle=ink(1.39);g.fillRect(0,d-3,1000,5);
    o.table={tone,depth:d/1000,inset:r/1000,grainSeed:k,priorSources:o.ids};
    o.ids=[];
    return {canvas,args:args(o.box)};
  }
  // Optional custom furniture is applied after all original spatial decisions.
  function replacement(p,i){
    return db.furnitureLayer?.(p,i,args) || null;
  }
  const customScene=compositor(null,figure,land.paint,(p,i)=>
    replacement(p,i)||model.forms.layer(p,i));
  const solidScene=compositor(null,figure,land.paint,(p,i)=>
    p.objects[i].name==='dining table'?tableLayer(p,i):model.forms.layer(p,i));
  async function draw(p){
    const op=p.support;
    const solid=['solid','seat'].includes(op.mode)&&p.objects.some(o=>o.name==='dining table');
    if(!op.active||!p.objects.length){
      if(p.furniture?.enabled && p.objects.length){
        if(p.interaction.active)await base.draw(p);
        return customScene(p);
      }
      if(!solid)return base.draw(p);
      // Register human joints against the original silhouette to preserve the box.
      if(p.interaction.active)await base.draw(p);
      return solidScene(p);
    }
    const [original,prior]=await Promise.all([layer(p,op.s),layer(p,op.t)]);
    place(p,alpha(original),alpha(prior));
    const a=replacement(p,op.s)||original;
    const swap=solid&&p.objects[op.t].name==='dining table';
    const b=swap?tableLayer(p,op.t):(replacement(p,op.t)||prior);
    if(swap&&op.mode==='seat'){
      const surface=p.objects[op.t],obj=p.objects[op.s];
      const [x,y,w,h]=surface.box,[X,Y,W,H]=obj.box;
      const target=y+surface.table.depth*h*clamp(.58+op.pressure,.04,.97);
      const bottom=Math.max(...alpha(a).edge.map(e=>e[1]),.1);
      op.beforeSeat=obj.box.slice();
      const s=Math.min(1,(target-16)/(bottom*H),.85*w/W);
      obj.box=[clamp(X+W*(1-s)/2,x+.07*w,x+.93*w-W*s),target-H*s*bottom,W*s,H*s];
      op.topY=target;
    }
    if(op.mode==='camera')return base.draw(p);
    const obj=p.objects[op.s],surface=p.objects[op.t];
    const c=newCanvas(),g=c.getContext('2d');
    land.paint(g,p.setting);
    const [l,t,w,h]=surface.box;
    g.save();g.translate(l+w/2,t+h);g.scale(w*.59,h*.09+7);
    const ground=g.createRadialGradient(0,0,0,0,0,1);
    ground.addColorStop(0,'rgba(26,28,29,.31)');ground.addColorStop(1,'rgba(26,28,29,0)');
    g.fillStyle=ground;g.fillRect(-1,-1,2,2);g.restore();
    const baseLayer=newCanvas(),bg=baseLayer.getContext('2d');
    bg.drawImage(b.canvas,...args(surface.box));
    if(['contact','solid','seat'].includes(op.mode)){
      bg.globalCompositeOperation='source-atop';
      const [x,y,W,H]=obj.box;
      bg.save();bg.translate(x+W*.51,y+H);bg.scale(W*.62,Math.max(9,H*.1));
      const shadow=bg.createRadialGradient(0,0,0,0,0,1);
      shadow.addColorStop(0,'rgba(12,16,21,.56)');shadow.addColorStop(1,'rgba(12,16,21,0)');
      bg.fillStyle=shadow;bg.fillRect(-1,-1,2,2);bg.restore();
    }
    g.drawImage(baseLayer,0,0);
    g.drawImage(a.canvas,...args(obj.box));
    return c;
  }
  return {...base,run,draw,estimate};
}
