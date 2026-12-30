// Compose a person and an object in learned torso coordinates, then register
// the selected limb to opaque pixels in the deformed prop.
function interactionModel(db,engine,solver,rig,land){
  const base=viewModel(db,engine,solver,rig,land);
  const cap=(x,a,b)=>Math.min(b,Math.max(a,x));
  function choose(text,modes,seed,ratio,language,override){
    const words=new Set(text.toLowerCase().match(/[a-z0-9]+/g)||[]);
    const ranks=modes.map((m,id)=>{
      const terms=Object.entries(m.words).filter(([w])=>words.has(w));
      const evidence=language?terms.reduce((s,[w,v])=>s+v,0):0;
      const shape=Math.abs(Math.log(ratio)-m.dims[0]+m.dims[1]);
      const score=Math.log(m.n)+2.5*cap(evidence,-4,4)-.9*shape;
      return {id,score,terms:language?terms:[],shape,n:m.n};
    });
    const peak=Math.max(...ranks.map(r=>r.score));
    const mass=ranks.map(r=>Math.exp(r.score-peak));
    let u=((Math.imul(seed^0x32d721,2654435761)>>>0)+.5)/4294967296;
    u*=mass.reduce((a,b)=>a+b);
    const j=ranks.findIndex((r,i)=>(u-=mass[i])<=0);
    const id=override??Math.max(0,j);
    if(!modes[id])throw Error('Pose index outside available range');
    return {id,ranks};
  }
  function run(text,seed,mode='snap',edit={}){
    if(!['rules','blind','joint','snap','frame'].includes(mode))throw Error('Unknown mode');
    const plan=base.run(text,seed,'transfer',edit);
    plan.variant=mode;
    const os=plan.objects,i=os.findIndex(o=>o.pose),t=os.findIndex(o=>o.form);
    function skip(reason){plan.interaction={active:false,reason};return plan}
    if(mode==='rules')return skip('Previous rules');
    if(os.length!==2||i<0||t<0)return skip('Requires one person and one object');
    const link=plan.links[0];
    if(['left','right','above','below','front','behind'].includes(link.r)||
       (link.r==='beside'&&!['default','inferred'].includes(link.term)))return skip('Explicit spatial instruction');
    const person=os[i],prop=os[t],modes=db.motions.modes[prop.name];
    if(!modes?.length)return skip('Insufficient support for '+prop.name);
    const ratio=prop.box[2]/prop.box[3];
    const {id,ranks}=choose(text,modes,seed,ratio,mode!=='blind',edit.motion);
    const m=modes[id],j=m.anchor,p=m.joints,off=m.offset;
    const [W,H]=m.dims.map(Math.exp);
    // Fit the exact shape aspect, tempering area changes for very thin objects.
    const area=Math.sqrt(W*H),k=Math.sqrt(ratio);
    const shrink=cap(Math.max(W,H)/(area*Math.max(k,1/k)),.62,1.4);
    const w=area*k*shrink,h=area/k*shrink;
    const dist=Math.min(...m.distance);
    const near=dist<.32,hand=j===5||j===6,foot=j>10;
    const center=off.map((v,axis)=>{
      const learned=[W,H][axis],actual=[w,h][axis];
      const attach=cap((v-p[j][axis])/learned,-.54,.54);
      return near?v+.8*attach*(actual-learned):v;
    });
    const a=center[0]-w/2,b=center[1]-h/2;
    const lo=[0,1].map(axis=>Math.min(...p.map(q=>q[axis]))-.34);
    const hi=[0,1].map(axis=>Math.max(...p.map(q=>q[axis]))+.31);
    const l=Math.min(lo[0],a),r=Math.max(hi[0],a+w),u=Math.min(lo[1],b),v=Math.max(hi[1],b+h);
    const s=Math.min(870/(r-l),802/(v-u),274);
    const x=512-(l+r)*s/2,y=900-v*s;
    const pt=([dx,dy])=>[x+s*dx,y+s*dy];
    const straddle=plan.links.some(e=>e.r==='ride')&&m.distance[2]<.35;
    const front=near&&hand&&!straddle&&h<2.6;
    const contact=straddle?{type:'straddle',target:t}:front?{type:'grip',hand:j,target:t}:null;
    person.box=[...pt(lo),s*(hi[0]-lo[0]),s*(hi[1]-lo[1])];
    person.depth=front?0:1;
    const {palette,complexion}=person.pose;
    person.pose={scale:s,origin:[x,y],joints:p.map(pt),palette,complexion,contact,
      verb:'paired with '+prop.name,mode:id,examples:m.n,training:db.motions.size[prop.name]};
    prop.box=[...pt([a,b]),s*w,s*h];prop.depth=1-person.depth;
    plan.reflow='joint';
    plan.interaction={active:true,person:i,target:t,name:prop.name,id,ranks,center:m.center,
      anchor:j,part:hand?'wrist':foot?'ankle':'hip',distance:dist,near,
      initial:prop.box.slice(),scale:s};
    return plan;
  }

  // Experimental print-size and occlusion control. Compare alpha masks at
  // quarter resolution, including limbs that render before or after the prop.
  function guard(plan,layer,aim){
    const op=plan.interaction,person=plan.objects[op.person],prop=plan.objects[op.target];
    const actor=figure(plan,op.person);
    const mask=(draw)=>{
      const c=document.createElement('canvas');c.width=c.height=256;
      const ctx=c.getContext('2d');ctx.scale(.25,.25);draw(ctx);
      return ctx.getImageData(0,0,256,256).data;
    };
    const cut=canvas=>canvas&&mask(ctx=>ctx.drawImage(canvas,0,0));
    const body=cut(actor.canvas),back=cut(actor.back),hand=cut(actor.front);
    const stats=(front)=>{
      const pix=mask(ctx=>ctx.drawImage(layer.canvas,...layer.args));
      let a=0,b=0,hideA=0,hideB=0;
      for(let k=3;k<pix.length;k+=4){
        const top=hand?.[k]>127,mid=body[k]>127,low=back?.[k]>127,object=pix[k]>127;
        a+=+(top||mid||low);b+=+object;
        if(object&&(top||mid||low)){
          if(top||(!front&&mid))hideB++;
          else hideA++;
        }
      }
      return {person:1-hideA/Math.max(a,1),prop:1-hideB/Math.max(b,1),area:b*16};
    };
    const wasFront=prop.depth>person.depth,before=stats(wasFront);
    const [x,y,w,h]=prop.box;
    // Target a minimum opaque area, preserving the contact point and frame.
    const pivot=op.near?aim:[x+w/2,y+h/2];
    let factor=cap(Math.sqrt(18000/Math.max(before.area,1)),1,3.4);
    for(let j=0;j<2;j++){
      const u=pivot[j],v=prop.box[j],z=v+prop.box[j+2];
      if(u>v)factor=Math.min(factor,Math.max(1,(u-28)/(u-v)));
      if(z>u)factor=Math.min(factor,Math.max(1,(996-u)/(z-u)));
    }
    for(const box of [prop.box,layer.args]){
      for(let j=0;j<2;j++){
        box[j]+=(factor-1)*(box[j]-pivot[j]);
        box[j+2]*=factor;
      }
    }
    const current=stats(wasFront),other=stats(!wasFront);
    const quality=r=>Math.min(r.person,r.prop);
    const swap=quality(other)>quality(current)+.11;
    if(swap){
      person.depth=+wasFront;
      prop.depth=+!wasFront;
    }
    op.visibility={before,factor,swap,after:swap?other:current};
  }
  async function draw(plan){
    const op=plan.interaction;
    if(!op.active)return base.draw(plan);
    const prop=plan.objects[op.target],pose=plan.objects[op.person].pose;
    prop.box=op.initial.slice();
    if(plan.variant==='frame'&&!op.depths)op.depths=[prop.depth,plan.objects[op.person].depth];
    if(op.depths)[prop.depth,plan.objects[op.person].depth]=op.depths;
    const layer=await base.models.contrast.forms.layer(plan,op.target);
    const {canvas,args}=layer,[l,t,w,h]=args;
    const data=canvas.getContext('2d').getImageData(0,0,256,256).data;
    const [x,y]=pose.joints[op.anchor];
    // The chosen contact is a wrist, ankle or pelvis, not the center of the prop.
    const aim=[x,y+(op.part==='ankle'?.1:0)*pose.scale];
    let best=Infinity,dx=0,dy=0;
    for(let a=0;a<256;a++)for(let b=0;b<256;b++){
      if(data[4*(a*256+b)+3]<160)continue;
      const ex=aim[0]-l-w*(b+.5)/256,ey=aim[1]-t-h*(a+.5)/256;
      const d=ex*ex+ey*ey;
      if(d<best){best=d;dx=ex;dy=ey}
    }
    if(!isFinite(best))throw Error('No visible pixels');
    const gap=Math.sqrt(best),gain=['snap','frame'].includes(plan.variant)&&op.near?Math.min(1,.42*pose.scale/Math.max(gap,.001)):0;
    const mx=cap(dx*gain,Math.min(0,18-l),Math.max(0,1006-w-l));
    const my=cap(dy*gain,Math.min(0,18-t),Math.max(0,1006-h-t));
    args[0]+=mx;args[1]+=my;prop.box[0]+=mx;prop.box[1]+=my;
    op.registration={aim,shift:[mx,my],before:gap,after:Math.hypot(dx-mx,dy-my)};
    if(plan.variant==='frame')guard(plan,layer,aim);
    return compositor(null,figure,land.paint,()=>layer)(plan);
  }
  return {models:base.models,run,draw};
}
