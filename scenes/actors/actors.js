// Keep the subject's contact fixed while changing joint directions or scale.
// The earlier interaction model provides joint and object modes in torso units.
function actorModel(db,engine,solver,rig,land){
  const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
  const pair=(x,y)=>[(x[0]+y[0])/2,(x[1]+y[1])/2];
  const seats=['chair','bench','couch'],mounts=['horse','elephant','bicycle','motorcycle'];
  const boards=['skis','snowboard','skateboard','surfboard'];
  const hands=['baseball bat','tennis racket','umbrella','cell phone','laptop','book','frisbee','sports ball','cup','bottle','kite','handbag','suitcase'];
  const names=['joint','pose','scale','coupled','material','actors','context'];
  const unit=(key,k)=>((Math.imul(key^k,2654435761)>>>0)+.5)/4294967296;
  function target(p,i){
    const o=p.objects[i],text=p.actorSettings.text.toLowerCase();
    const hits=[];
    for(const [j,b] of p.objects.entries()){
      if(!b.form||!db.motions.modes[b.name]?.length)continue;
      const n=b.name;
      let type;
      if(seats.includes(n)&&/\b(sit|sitting|sat|sits|seated|lounging|resting)\b/.test(text))type='seat';
      else if(mounts.includes(n)&&/\b(on|riding|rides|ride|mounted|atop|rider|cycling|biker)\b/.test(text))type='ride';
      else if(boards.includes(n))type='board';
      else if(hands.includes(n))type='hand';
      if(!type)continue;
      const link=p.links.find(e=>e.s===i&&e.t===j||e.s===j&&e.t===i);
      const match=o.pose.contact?.target===j||p.binding.seat?.s===i&&p.binding.seat.t===j;
      const rank=4*Number(match)+2*Number(type!=='hand')+Number(!!link)-.01*j;
      hits.push({rank,type,j});
    }
    return hits.sort((a,b)=>b.rank-a.rank)[0];
  }
  function choose(p,o,context){
    const {type,j}=context,prop=p.objects[j],b=prop.box;
    const words=new Set(p.actorSettings.text.toLowerCase().match(/[a-z]+/g)||[]);
    const modes=db.motions.modes[prop.name];
    const anchor=type==='hand'?[5,6]:type==='board'?[11,12]:[7,8];
    const ranks=modes.map((m,id)=>{
      const cues=Object.entries(m.words).filter(([w])=>words.has(w));
      const language=clamp(cues.reduce((x,[,v])=>x+v,0),-2,2);
      const err=Math.abs(Math.log(b[2]/b[3])-m.dims[0]+m.dims[1]);
      const near=type==='hand'?m.distance[0]:type==='board'?m.distance[1]:m.distance[2];
      const knee=pair(m.joints[9],m.joints[10]),foot=pair(m.joints[11],m.joints[12]);
      const posture=type==='seat'?1.65*Math.abs(knee[1]-.18)+.45*Math.abs(foot[1]-1):0;
      const weight=.7*Math.log(m.n)+.82*language-.49*err-1.1*Math.min(2,near)-posture;
      // Gumbel sampling keeps the selected mode independent of the ablation switches.
      const u=unit(o.key,Math.imul(12371,id+13));
      return {id,weight,language,posture,err,near,score:weight-.45*Math.log(-Math.log(u))};
    }).sort((a,b)=>b.score-a.score);
    const chosen=ranks[0],m=modes[chosen.id];
    const estimate=Math.sqrt((b[2]*b[3])/Math.exp(m.dims[0]+m.dims[1]));
    const src=o.pose,old=src.joints;
    const pivot=anchor.map(a=>[a,Math.hypot(old[a][0]-b[0]-b[2]*.5,old[a][1]-b[1]-b[3]*.5)]).sort((a,b)=>a[1]-b[1])[0][0];
    const index=anchor.includes(src.contact?.hand)?src.contact.hand:pivot;
    const fixed=anchor[0]===7?pair(old[7],old[8]):old[index];
    const predicted=m.joints;
    const original=old.map(pt=>pt.map((x,d)=>(x-src.origin[d])/src.scale));
    // Both states use the same torso convention. Align left/right image space.
    const dir=z=>z[1][0]-z[2][0];
    const reflect=dir(predicted)*dir(original)<0;
    const basis=predicted.map(([x,y])=>[reflect?-x:x,y]);
    const changePose=['pose','coupled','actors','context'].includes(p.actorSettings.mode);
    const changeSize=['scale','coupled','actors','context'].includes(p.actorSettings.mode);
    const mix=changePose?p.actorSettings.blend:0;
    const local=original.map((pt,j)=>pt.map((x,d)=>x*(1-mix)+basis[j][d]*mix));
    const at=index===7||index===8?pair(local[7],local[8]):local[index];
    const desired=changeSize?clamp(estimate/src.scale,.60,1.56)**.78*p.actorSettings.size:1;
    let max=Infinity;
    const limits=[0,1].map(d=>[Math.min(...local.map(v=>v[d]))-.29,Math.max(...local.map(v=>v[d]))+.30]);
    for(const [d,[l,h]] of limits.entries()){
      max=Math.min(max,Math.max(5,fixed[d]-5)/Math.max(.001,at[d]-l),
                       Math.max(5,1019-fixed[d])/Math.max(.001,h-at[d]));
    }
    const scale=changeSize?Math.min(Math.max(src.scale*.60,max),src.scale*desired):src.scale;
    const origin=fixed.map((x,d)=>x-scale*at[d]);
    const joints=local.map(pt=>pt.map((x,d)=>origin[d]+scale*x));
    const box=[...limits.map(([l],d)=>origin[d]+scale*l),...limits.map(([l,h])=>scale*(h-l))];
    return {trace:{...context,prop:prop.name,mode:chosen.id,examples:m.n,ranks,estimate,anchor:index,
      fixed,previousScale:src.scale,scale,blend:mix,desired,reflect},pose:{...src,origin,scale,joints},box};
  }
  function run(text,seed,mode='actors',opts={}){
    if(!names.includes(mode))throw Error('Unknown actor operation');
    const p=base.run(text,seed,'joint',opts);
    p.actorSettings={text,mode,blend:opts.blend??.86,size:opts.actorSize??1,transfer:opts.transfer??.5};
    return p;
  }

  function canvas(w=1024,h=w){
    const c=document.createElement('canvas');c.width=w;c.height=h;return c;
  }
  const pixels=new Map();
  async function decode(row){
    if(!pixels.has(row.id))pixels.set(row.id,(async()=>{
      const im=new Image();im.src='data:image/webp;base64,'+row.tile;await im.decode();
      const ctx=canvas(im.width,im.height).getContext('2d');ctx.drawImage(im,0,0);
      const d=ctx.getImageData(0,0,im.width,im.height).data;
      const [x,y,w,h]=row.box;
      const mean=[0,0,0];let n=0;
      for(let j=0;j<im.height;j++)for(let i=0;i<im.width;i++){
        const u=x+w*(i+.5)/im.width,v=y+h*(j+.5)/im.height;
        const k=4*(j*im.width+i);
        if(d[k+3]<128||Math.abs(u)>.31||v>-.12||v<-.94)continue;
        n++;for(let c=0;c<3;c++)mean[c]+=d[k+c];
      }
      return {d,w:im.width,h:im.height,mean:mean.map(x=>n?x/n:128)};
    })());
    return pixels.get(row.id);
  }
  function rank(p,o,points){
    const types={seat:'seat',ride:'ride',board:'board',hand:'carry'};
    const group=types[o.adjustment?.type];
    const terms=new Set(p.actorSettings.text.toLowerCase().match(/[a-z]{3,}/g)||[]);
    const ranks=db.actorBank.map((r,id)=>{
      function distance(sign){
        let loss=0;
        for(let j=0;j<13;j++){
          const dx=points[j][0]-sign*r.joints[j][0],dy=points[j][1]-r.joints[j][1];
          loss+=Math.min(2,dx*dx+dy*dy)*(j===0?1.5:1);
        }
        return loss/13;
      }
      const left=distance(-1),right=distance(1),mse=Math.min(left,right);
      const cues=p.actorSettings.mode==='context'?Object.entries(db.actorTerms[r.id]).filter(([word])=>terms.has(word)):[];
      const evidence=cues.reduce((s,[,x])=>s+x,0);
      // Cap the language bonus. A match cannot fully override incompatible geometry.
      return {id,flip:left<right,mse,cues,score:mse-.105*Math.min(5,evidence)+(group&&group!==r.group ? .045 : 0)+unit(o.key,(id+17)*7919)*.029};
    }).sort((a,b)=>a.score-b.score);
    const alt=ranks[1+Math.floor(unit(o.key,98171)*Math.min(5,ranks.length-1))];
    return [ranks[0],alt];
  }
  function warp(img,row,mirror,points,delta){
    const n=288,N=32;
    const c=canvas(n),ctx=c.getContext('2d'),out=ctx.createImageData(n,n);
    const [x,y,w,h]=row.box;
    const L=mirror?-x-w:x;
    const source=row.joints.map(([a,b])=>[mirror?-a:a,b]);
    const displacement=source.map(([a,b],i)=>{
      const u=a-points[i][0],v=b-points[i][1];
      const f=Math.min(.85,.53/Math.max(.001,Math.hypot(u,v)));
      return [u*f,v*f];
    });
    const min=[0,1].map(d=>Math.min(...source.map((v,i)=>v[d]-displacement[i][d]),d?y:L)-.49);
    const max=[0,1].map(d=>Math.max(...source.map((v,i)=>v[d]-displacement[i][d]),d?y+h:L+w)+.49);
    const side=Math.max(max[0]-min[0],max[1]-min[1]);
    const map=new Float32Array(2*(N+1)**2);
    for(let j=0;j<=N;j++)for(let i=0;i<=N;i++){
      const u=min[0]+side*i/N,v=min[1]+side*j/N;
      let sx=0,sy=0,total=0;
      for(let q=0;q<13;q++){
        const wt=1/((u-points[q][0])**2+(v-points[q][1])**2+.042)**1.5;
        sx+=wt*displacement[q][0];sy+=wt*displacement[q][1];total+=wt;
      }
      const k=2*(i+(N+1)*j);
      map[k]=((mirror?-1:1)*(u+sx/total)-x)/w*img.w-.5;
      map[k+1]=(v+sy/total-y)/h*img.h-.5;
    }
    // Bilinear interpolation of the control grid and masked source pixels.
    for(let j=0;j<n;j++)for(let i=0;i<n;i++){
      const I=(i+.5)*N/n,J=(j+.5)*N/n,X=I|0,Y=J|0,f=I-X,g=J-Y;
      const k=2*(X+Y*(N+1)),t=k+2*(N+1);
      const u=(map[k]*(1-f)+map[k+2]*f)*(1-g)+(map[t]*(1-f)+map[t+2]*f)*g;
      const v=(map[k+1]*(1-f)+map[k+3]*f)*(1-g)+(map[t+1]*(1-f)+map[t+3]*f)*g;
      if(u<0||u>=img.w-1||v<0||v>=img.h-1)continue;
      const ix=u|0,iy=v|0,a=u-ix,b=v-iy;
      const m=4*(ix+iy*img.w),e=m+4*img.w,z=4*(j*n+i),d=img.d;
      const A=(1-a)*(1-b)*d[m+3],B=a*(1-b)*d[m+7],C=(1-a)*b*d[e+3],D=a*b*d[e+7];
      const alpha=A+B+C+D;
      if(alpha<2)continue;
      out.data[z+3]=alpha;
      const torso=clamp((v/img.h*h+y+1.12)/.21,0,1)*clamp((.03-v/img.h*h-y)/.18,0,1);
      for(let q=0;q<3;q++)out.data[z+q]=(A*d[m+q]+B*d[m+4+q]+C*d[e+q]+D*d[e+4+q])/alpha+torso*delta[q];
    }
    ctx.putImageData(out,0,0);
    return {image:c,min,side};
  }
  async function renderActor(p,i){
    const o=p.objects[i],pose=o.pose;
    const pts=pose.joints.map(v=>v.map((x,j)=>(x-pose.origin[j])/pose.scale));
    const [best,alt]=rank(p,o,pts);
    const src=db.actorBank[best.id],other=db.actorBank[alt.id];
    const [im,secondary]=await Promise.all([decode(src),decode(other)]);
    const color=engine.colors[o.color],goal=color||secondary.mean;
    const delta=goal.map((x,k)=>(x-im.mean[k])*(color ? .87 : p.actorSettings.transfer));
    const material=warp(im,src,best.flip,pts,delta),side=material.side*pose.scale;
    const left=pose.origin[0]+pose.scale*material.min[0],top=pose.origin[1]+pose.scale*material.min[1];
    const c=canvas(),ctx=c.getContext('2d');
    ctx.drawImage(material.image,left,top,side,side);
    let front=null,back=null;
    const link=pose.contact;
    if(link?.type==='straddle'){
      back=canvas();const bg=back.getContext('2d');
      const a=pose.joints[7],b=pose.joints[9],f=pose.joints[11];
      bg.beginPath();bg.moveTo(...a);bg.lineTo(...b);bg.lineTo(...f);bg.lineWidth=.31*pose.scale;
      bg.lineCap='round';bg.lineJoin='round';bg.stroke();
      bg.globalCompositeOperation='source-in';bg.drawImage(c,0,0);
      ctx.globalCompositeOperation='destination-out';ctx.drawImage(back,0,0);
    }
    if(link?.type==='grip'){
      front=canvas();const fg=front.getContext('2d');
      fg.beginPath();fg.arc(...pose.joints[link.hand],pose.scale*.12,0,2*Math.PI);fg.clip();
      fg.drawImage(c,0,0);
    }
    o.ids=color||!p.actorSettings.transfer?[src.id]:[src.id,other.id];
    o.actor={shape:src.id,donor:o.ids[1],color,delta,mirror:best.flip,group:src.group,
      cues:best.cues,error:best.mse,textureBox:[left,top,side,side]};
    return {canvas:c,args:[0,0],front,back};
  }
  // Cache the adjusted layer because the existing interaction solver may paint twice.
  const vector=figure,prepared=new WeakMap();
  figure=function(p,i){
    const o=p.objects[i],mode=p.actorSettings?.mode;
    if(!mode||mode==='joint')return vector(p,i);
    if(prepared.has(o))return prepared.get(o);
    const context=target(p,i);
    if(context){
      const {trace,pose,box}=choose(p,o,context);
      o.adjustment=trace;
      if(mode!=='material'){
        o.pose=pose;o.box=box;
      }
    }
    const layer=['material','actors','context'].includes(mode)?renderActor(p,i):vector(p,i);
    prepared.set(o,layer);
    return layer;
  };
  const base=bindingModel(db,engine,solver,rig,land);
  return {...base,run};
}
