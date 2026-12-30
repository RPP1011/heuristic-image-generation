// Render the selected construction. No category-specific geometry is defined here.
function furnitureModel(db,engine,solver,rig,land){
  const bank=db.furniture;
  const base=supportModel({...db,furnitureLayer:render},engine,solver,rig,land);
  function run(text,seed,mode='contact',opts={}){
    if(!['contact','solid','pooled','fitted','distinct','flat','block','transfer'].includes(mode))throw Error('Unexpected furniture mode');
    const plan=base.run(text,seed,mode==='solid'?'solid':'contact',opts);
    const enabled=!['contact','solid'].includes(mode);
    const palette=[[164,106,61],[142,88,57],[196,144,90],[177,132,92],[121,77,48]];
    const choices=[];
    for(const [i,o] of plan.objects.entries()){
      if(!enabled||!o.form||!Object.hasOwn(bank,o.name))continue;
      const group=mode==='pooled'?'pooled':mode==='distinct'?'distinct/'+o.name:o.name;
      const k=(seed+Math.imul(0x9e3779b9,i+5))>>>0;
      const slot=opts.prototypeId??(k%bank[group].length);
      const design=bank[group][slot];
      if(!design)throw Error('Unknown prototype');
      const tint=palette[(k>>>5)%palette.length];
      choices.push({object:i,group,slot,program:design.index,tint});
    }
    plan.furniture={mode,enabled:choices.length>0,choices};
    return plan;
  }
  // Original and constructed shapes share a 256 × 256 material coordinate system.
  const surfaces=new WeakMap();
  async function draw(plan){
    if(plan.objects.length&&['flat','transfer','block'].includes(plan.furniture.mode)){
      const layers=new Map();
      for(const c of plan.furniture.choices){
        const native=await base.mixed.models.contrast.forms.layer(plan,c.object);
        layers.set(c.object,native.canvas);
      }
      surfaces.set(plan,layers);
    }
    return base.draw(plan);
  }
  function material(p,i,args,choice){
    const original=surfaces.get(p).get(i);
    const o=p.objects[i],mode=p.furniture.mode;
    const source=original.getContext('2d').getImageData(0,0,256,256).data;
    const canvas=document.createElement('canvas');canvas.width=canvas.height=256;
    const ctx=canvas.getContext('2d',{willReadFrequently:true});
    const ids=o.ids;
    if(mode!=='flat')ctx.drawImage(construct(p,i,args,choice).canvas,0,0,256,256);
    const image=ctx.getImageData(0,0,256,256),pixels=image.data;
    let filled=0,visible=0;
    const donor=new Int32Array(65536).fill(-1);
    if(mode==='transfer'){
      // Extend the source color field into uncovered pixels by a four-neighbor flood.
      const queue=new Int32Array(65536);
      let count=0;
      for(let k=0;k<65536;k++)if(source[k*4+3]>=128){queue[count++]=k;donor[k]=k}
      if(!count)throw Error('Empty material');
      for(let n=0;n<count;n++){
        const k=queue[n];
        for(const v of [k-1,k+1,k+256,k-256]){
          if(v<0||v>=65536||Math.abs((k&255)-(v&255))>1||donor[v]>=0)continue;
          donor[v]=donor[k];queue[count++]=v;
        }
      }
      o.ids=ids;
    }
    for(let k=0;k<65536;k++){
      const a=4*k;
      if(mode==='flat')pixels[a+3]=source[a+3];
      if(!pixels[a+3])continue;
      visible++;
      if(mode==='transfer'&&source[a+3]===0)filled++;
      for(let c=0;c<3;c++)pixels[a+c]=mode==='transfer'?
        source[4*(source[a+3]?k:donor[k])+c]:choice.tint[c];
    }
    o.materialControl={mode,visible,filled,layoutSources:ids};
    if(mode!=='transfer')o.ids=[];
    ctx.putImageData(image,0,0);
    return {canvas,args:args(o.box)};
  }
  function render(p,i,args){
    const choice=p.furniture?.choices.find(r=>r.object===i);
    if(!choice)return null;
    return surfaces.has(p)?material(p,i,args,choice):construct(p,i,args,choice);
  }
  function construct(p,i,args,choice){
    const o=p.objects[i],d=bank[choice.group][choice.slot],q=d.parameters;
    const canvas=document.createElement('canvas');canvas.width=canvas.height=768;
    const g=canvas.getContext('2d');
    const blocks=d.blocks.map(([name,x,z,y,X,Z,Y])=>{
      const pts=[];
      for(const a of [x,X])for(const b of [z,Z])for(const c of [y,Y])
        pts.push([a+(1-b)*(q.shear+q.taper*(1-2*a)),c+q.depth*b]);
      return {name,pts,x,z,y,X,Z,Y};
    });
    const all=blocks.flatMap(b=>b.pts);
    const span=k=>{const v=all.map(pt=>pt[k]);return [Math.min(...v),Math.max(...v)-Math.min(...v)]};
    const [l,w]=span(0),[t,h]=span(1);
    function color(k){return 'rgb('+choice.tint.map(v=>Math.round(v*k)).join(',')+')'}
    // Sort the support first, then the surface, then pieces resting on it.
    const level=name=>['post','panel','plinth'].includes(name)?0:name==='deck'?1:2;
    blocks.sort((a,b)=>level(a.name)-level(b.name)||a.z-b.z||(a.x-b.x)*Math.sign(q.shear));
    for(const b of blocks){
      const v=b.pts.map(([x,y])=>[768*(.08+.84*(x-l)/w),768*(.08+.84*(y-t)/h)]);
      function face(ids,lo,hi,grain=false){
        const pts=ids.map(i=>v[i]);
        const ys=pts.map(p=>p[1]),top=Math.min(...ys),bottom=Math.max(...ys);
        const paint=g.createLinearGradient(0,top,0,bottom+1);
        paint.addColorStop(0,color(lo));paint.addColorStop(1,color(hi));
        g.beginPath();g.moveTo(...pts[0]);for(const p of pts.slice(1))g.lineTo(...p);
        g.closePath();g.fillStyle=paint;g.fill();
        g.strokeStyle='rgba(64,27,9,.36)';g.lineWidth=1.2;g.stroke();
        if(!grain)return;
        g.save();g.clip();
        let state=(o.key^d.index)>>>0;
        const rand=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296};
        for(let j=0;j<150;j++){
          const y=top+rand()*(bottom-top),x=rand()*800-200;
          g.beginPath();g.moveTo(x,y);
          g.bezierCurveTo(x+90,y+rand()*5,x+240,y-rand()*5,x+450,y);
          g.strokeStyle=j%2?'rgba(65,26,7,.09)':'rgba(255,232,186,.18)';
          g.lineWidth=.6+rand();g.stroke();
        }
        g.restore();
      }
      if(v[0][0]<v[2][0])face([0,1,3,2],.67,.51);
      if(v[4][0]>v[6][0])face([4,5,7,6],.66,.49);
      const dark=level(b.name)===0;
      face([2,3,7,6],dark?.42:1.04,dark?.83:.78,b.name==='back');
      face([0,4,6,2],1.30,1.07,b.name==='deck');
    }
    o.construction={...choice,parameters:q,blocks:d.blocks,layoutSources:o.ids};
    o.ids=[];
    return {canvas,args:args(o.box)};
  }
  return {...base,run,draw};
}
