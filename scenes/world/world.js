// One ground plane and one light for the scene and the person/object layers.
function worldModel(db,engine,solver,rig,land){
  const base=frameModel(db,engine,solver,rig,land),N=1024;
  const clamp=(x,l=0,h=1)=>Math.min(h,Math.max(l,x));
  const modes=['frames','plane','light','stage','world'];
  function canvas(n=N){
    const c=document.createElement('canvas');c.width=c.height=n;return c;
  }
  function clock(text){
    for(const [name,re] of [
      ['dusk',/\b(sunset|sunrise|dusk|dawn|twilight|golden hour|evening)\b/i],
      ['night',/\b(night|nighttime|moonlit|midnight|nightfall|neon|moonlight)\b/i],
      ['cloud',/\b(cloudy|overcast|rainy|foggy|misty|fog|rain|stormy|mist)\b/i],
      ['day',/\b(sunny|daylight|sunlight|sunshine|sunlit|daytime|noon|morning)\b/i]
    ])if(re.test(text))return name;
    return 'auto';
  }
  function run(text,seed,mode='world',opts={}){
    if(mode==='factored'){
      // Separate time cues before scene search. Keep the original caption for
      // clock selection. This is an optional, exploratory text-only policy.
      const label=clock(text);
      const cues=/\b(?:(?:in|at|under|during|by|on)\s+)?(?:(?:a|an|the)\s+)?(?:(?:bright|late|early|warm|soft|cold|clear|dark)\s+)?(?:sunset|sunrise|dusk|dawn|twilight|golden hour|evening|night|nighttime|moonlit|midnight|nightfall|moonlight|cloudy|overcast|rainy|foggy|misty|stormy|sunny|daylight|sunlight|sunshine|sunlit|daytime|noon|morning)(?:\s+(?:hours?|time|sky|weather|conditions))?\b/gi;
      const content=label==='auto'?text:text.replace(cues,' ').replace(/\s+([,.;!?])/g,'$1').replace(/\s+/g,' ').trim();
      const sky=opts.sky&&opts.sky!=='auto'?opts.sky:label;
      const p=run(content,seed,'world',{...opts,sky});
      p.world.mode=mode;p.world.content=content;p.world.cue=label;
      return p;
    }
    if(!modes.includes(mode))throw Error('Unknown world operation');
    // Use exactly the same object program as the previous renderer.
    const p=base.run(text,seed,'frames',opts);
    if(mode==='frames')return p;
    const sky=opts.sky&&opts.sky!=='auto'?opts.sky:clock(text);
    const shade=mode!=='plane',plane=mode!=='light',interact=mode==='world'||mode==='plane';
    const time=shade?sky:'auto',profile=db.worldFit.light[time==='auto'?'day':time];
    if(!profile)throw Error('Unknown illumination');
    const rand=((Math.imul(seed^0xb926d377,1664525)+1013904223)>>>0)/4294967296;
    const x=opts.side==='left'?185:opts.side==='right'?839:rand<.5?185:839;
    p.world={mode,time,profile,plane,shade,interact,sky,source:[x,135],
      intensity:clamp(opts.intensity??1,0,1.5),depth:clamp(opts.depth??1,0,1.35)};
    return p;
  }
  // Work from the actual silhouette after pose, support and material changes.
  function support(p,layer){
    const w=p.world,s=p.setting,small=canvas(256),g=small.getContext('2d');
    g.drawImage(layer,0,0,256,256);
    const rgba=g.getImageData(0,0,256,256).data;
    let hash=2166136261;
    for(let i=0;i<rgba.length;i++)hash=Math.imul(hash^rgba[i],16777619);
    w.raster=(hash>>>0).toString(16);
    const candidates=[];
    for(const [i,o] of p.objects.entries()){
      if(p.links.some(e=>e.s===i&&['inside','on','ride'].includes(e.r)||e.t===i&&['hold','wear','eat'].includes(e.r)))continue;
      if(['airplane','kite','frisbee','bird','clock','sports ball','traffic light','tie'].includes(o.name))continue;
      const [x,y,b,h]=o.box;
      const a=clamp(Math.floor(x/4),0,255),z=clamp(Math.ceil((x+b)/4),1,256);
      let foot=-1,lo,hi;
      for(let j=clamp(Math.floor((y+h)/4),0,255);j>Math.max(0,y/4)&&j>=(foot<0?0:foot-2);j--)
        for(let u=a;u<z;u++)if(rgba[4*(256*j+u)+3]>158){
          if(foot<0){foot=j;lo=hi=u}
          lo=Math.min(lo,u);hi=Math.max(hi,u);
        }
      if(foot<0||foot*4<Math.max(295,y+.42*h))continue;
      const bottom=foot*4+3,rec=db.worldFit.planes[o.name];
      const weight=rec?rec.n/(rec.n+45):0;
      const slope=rec?rec.slope:.55;
      const inferred=bottom-h*slope;
      const estimate=.63*inferred+.37*(rec?.horizon??s.horizon)*1024;
      candidates.push({i,name:o.name,x:(lo+hi+1)*2,foot:bottom,width:4*(hi-lo+1),h,b,
                       n:rec?.n||0,slope,inferred,estimate,weight});
    }
    const old=1024*s.horizon;
    let line=old;
    if(w.plane&&candidates.length){
      const weight=candidates.reduce((v,c)=>v+c.weight,0);
      const mean=candidates.reduce((v,c)=>v+c.weight*c.estimate,old)/(1+weight);
      const low=s.inside?500:270;
      const bound=Math.min(...candidates.map(c=>c.foot-19));
      const suggested=clamp(Math.min(mean,bound),low,s.inside?730:720);
      line=clamp(old+(suggested-old)*w.depth,low,740);
    }
    w.originalLine=old;w.line=Math.round(line);
    w.contacts=candidates.map(c=>({...c,active:c.foot>=line-4,distance:1024/Math.max(10,c.foot-line)}));
    w.source[1]=w.time==='dusk'&&!s.inside?Math.round(.73*line):135;
    w.receiver=s.ground;
    return {...s,horizon:line/1024,sunX:w.source[0],sunY:w.source[1],clock:w.time};
  }
  function noise(x,y,key){
    let v=Math.imul(x,374761393)^Math.imul(y,668265263)^key;
    v=Math.imul(v^(v>>>13),1274126177);
    return ((v^(v>>>16))>>>0)/4294967296;
  }
  function spot(g,x,y,a,b,color,opacity){
    g.save();g.translate(x,y);g.scale(Math.max(a,.5),Math.max(b,.5));
    const t=g.createRadialGradient(0,0,0,0,0,1);
    t.addColorStop(0,color);t.addColorStop(1,'transparent');
    g.globalAlpha=clamp(opacity);g.fillStyle=t;g.fillRect(-1,-1,2,2);g.restore();
  }
  // Use the same measured luminance and chromaticity distribution on both layers.
  function light(ctx,s,w,object){
    if(!w.shade||!w.intensity)return;
    const {time,profile:f,source:[sx,sy]}=w;
    const night=time==='night',gold=time==='dusk',cloud=time==='cloud';
    const [black,mid,white]=f.luma;
    const strength=w.intensity*(time==='auto'?.46:1);
    const contrast=clamp((white-black)/174,.74,1.24);
    const exposure=clamp(mid/136,.47,1.14);
    const src=ctx.getImageData(0,0,N,N),d=src.data;
    const neutral=f.upper.reduce((a,b)=>a+b)/3;
    const red=clamp(f.upper[0]/neutral,.83,1.22);
    const blue=clamp(f.upper[2]/neutral,.78,1.24);
    const c=night?[.49,.69,1.04]:gold?[1.18,.84,.63]:cloud?[.91,.98,1.06]:[1.04,1,.95];
    const k=object?.78:1;
    for(let y=0;y<N;y++){
      const sky=!object&&!s.inside?clamp(1-y/w.line):0;
      const dy=(y-sy)/680;
      const amt=clamp(strength*(object?.88:.98));
      for(let x=0,i=4*y*N;x<N;x++,i+=4){
        if(!d[i+3])continue;
        const dx=(x-sx)/770;
        const proximity=1/(1+dx*dx+dy*dy);
        const v=1-.083*((x-512)**2+(y-500)**2)/512**2;
        const l=.213*d[i]+.715*d[i+1]+.072*d[i+2];
        const sat=cloud?.48:night?.75:gold?1.06:1;
        const lum=(l-128)*(contrast-1)*.44;
        const power=(night?.81:gold?.94:1)*exposure;
        const value=(1+(power-1)*k)*v*(.91+(cloud?.12:.28)*proximity);
        const warm=gold?(.7*proximity+.3*(1-sky)):0;
        const halo=(night?6:gold?25:cloud?3:13)*proximity;
        const r=(l+sat*(d[i]-l)+lum)*value*(c[0]*.82+.18*red)+halo+warm*24;
        const g=(l+sat*(d[i+1]-l)+lum)*value*(c[1]*.82+.18)+halo*.88;
        const b=(l+sat*(d[i+2]-l)+lum)*value*(c[2]*.82+.18*blue)+halo*.7+sky*(night?13:gold?32:4);
        d[i]+=amt*(r-d[i]);d[i+1]+=amt*(g-d[i+1]);d[i+2]+=amt*(b-d[i+2]);
      }
    }
    ctx.putImageData(src,0,0);
    if(object)return;
    if(!s.inside&&night){
      for(let i=0;i<145;i++){
        const x=N*noise(i,8,s.seed),y=.42*w.line*noise(i,11,s.seed);
        spot(ctx,x,y,1+i%3,1+i%3,'#e1edff',.43);
      }
    }
    if(!cloud){
      ctx.save();ctx.globalCompositeOperation='screen';
      spot(ctx,sx,sy,s.inside?360:gold?355:215,335,night?'#7eabff':gold?'#ffae4a':'#fff0bc',strength*(gold?.72:.35));
      ctx.restore();
    }
  }
  // Back-project each ground pixel to a level plane. Synthesize a multiscale
  // field in plane coordinates so its footprint decreases toward the horizon.
  function terrain(g,s,w){
    if(!w.plane)return;
    const rough=clamp(w.profile.detail[0]/11,.53,1.6);
    const water=s.ground==='water',grass=s.ground==='grass',wood=s.inside;
    const h=1024-w.line,data=g.getImageData(0,w.line,1024,h),d=data.data;
    for(let y=0;y<h;y++){
      const depth=920/Math.max(8,y+1),near=Math.min(1,(y+10)/340);
      const z=Math.floor(depth*139);
      for(let x=0,i=y*4096;x<1024;x++,i+=4){
        const u=Math.floor((x-512)*depth*(water?.034:.27));
        const a=noise(u,z,s.seed)-.5,b=noise(u>>2,z>>2,s.seed+9)-.5;
        const grain=(a*(water?34:grass?24:17)+b*13)*near*rough;
        const sheen=water||wood?Math.max(0,1-Math.abs(x-w.source[0])/(86+145*near)):0;
        const spec=sheen*(water?Math.max(0,a)*129:12);
        const f=grain+spec-9*near;
        d[i]+=f;d[i+1]+=f;d[i+2]+=f*(w.time==='dusk'?.64:1);
      }
    }
    g.putImageData(data,0,w.line);
  }
  function project(g,layer,p,s){
    const w=p.world;
    if(!w.interact)return;
    const [sx]=w.source,sign=sx>512?-1:1;
    const gain=w.time==='cloud'?.14:w.time==='night'?.22:.39;
    const wet=s.ground==='water'||s.ground==='floor'||s.ground==='paving';
    // A vertical cutout casts onto the plane away from the shared light.
    for(const c of w.contacts){
      if(!c.active)continue;
      const [x,y,b,h]=p.objects[c.i].box;
      const drift=sign*(w.time==='dusk'?.98:.55)*w.depth;
      const rise=clamp(1.23/c.distance,.065,.44)*w.depth;
      const shadow=canvas(512),a=shadow.getContext('2d');
      a.scale(.5,.5);a.beginPath();a.rect(0,w.line,1024,1024-w.line);a.clip();
      a.transform(1,0,-drift,-rise,drift*c.foot,c.foot*(1+rise));
      a.drawImage(layer,x,y,b,h,x,y,b,h);
      a.setTransform(1,0,0,1,0,0);
      a.globalCompositeOperation='source-in';a.fillStyle='#16202d';a.fillRect(0,0,512,512);
      g.save();g.globalAlpha=gain;g.filter='blur(6px)';
      g.drawImage(shadow,0,0,1024,1024);g.restore();
      if(wet){
        g.save();g.globalAlpha=s.ground==='water'?.29:.115;
        g.translate(0,1.74*c.foot);g.scale(1,-.74);g.filter='blur(3px)';
        g.drawImage(layer,x,y,b,h,x,y,b,h);g.restore();
      }
      spot(g,c.x,c.foot,.6*c.width+9,clamp(h*.046,5,27),'#08131c',.58);
      c.cast=[drift,rise];c.reflected=wet;
    }
  }
  function rim(ctx,layer,w){
    if(!w.shade||!w.intensity)return;
    const d=w.source[0]>512?-1:1;
    const c=canvas(),a=c.getContext('2d');
    a.drawImage(layer,0,0);
    a.globalCompositeOperation='destination-out';a.drawImage(layer,4*d,4);
    a.globalCompositeOperation='source-in';a.fillStyle=w.time==='night'?'#98cfff':w.time==='dusk'?'#ffd088':'#fff6d7';a.fillRect(0,0,N,N);
    ctx.save();ctx.globalCompositeOperation='source-atop';
    ctx.globalAlpha=clamp((w.time==='cloud'?.14:.49)*w.intensity);ctx.drawImage(c,0,0);
    ctx.restore();
  }
  function occlude(ctx,p,s){
    const w=p.world;
    if(!w.interact)return;
    for(const c of w.contacts){
      if(!c.active)continue;
      const water=s.ground==='water',grass=s.ground==='grass',snow=s.ground==='snow';
      if(!water&&!grass&&!snow)continue;
      const span=clamp(.62*c.width,9,c.b*.7+10),len=clamp(c.h*.052,3,20);
      c.occluder={span,len};
      for(let i=0;i<span*1.3;i++){
        const x=c.x+span*(noise(i,c.i,s.seed)*2-1);
        const y=c.foot+5*noise(i,39,s.seed);
        const h=len*noise(i,72,s.seed);
        ctx.fillStyle=water?'#86c3ccaa':snow?'#e3f1ffd2':i%2?'#648441d8':'#93a456db';
        if(water||snow)ctx.fillRect(x-6,y-.22*h,12,water?1.7:3);
        else{
          ctx.beginPath();ctx.moveTo(x-1,y);ctx.lineTo(x+3,y-h);
          ctx.lineTo(x+1,y+2);ctx.fill();
        }
      }
    }
  }
  async function draw(p){
    const layer=await base.draw(p);
    if(!p.world)return layer;
    const w=p.world,scene=canvas(),g=scene.getContext('2d');
    const s=support(p,layer);
    land.paint(g,s);
    light(g,s,w,false);terrain(g,s,w);
    const ctx=layer.getContext('2d');
    if(w.mode!=='stage'){light(ctx,s,w,true);rim(ctx,layer,w)}
    project(g,layer,p,s);
    g.drawImage(layer,0,0);
    occlude(g,p,s);
    return scene;
  }
  return {...base,run,draw};
}
