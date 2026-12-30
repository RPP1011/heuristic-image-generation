// All modes consume exactly the same foreground plan and transparent object pixels.
function surfaceModel(db,engine,solver,rig,land){
  const base=worldModel(db,engine,solver,rig,land);
  const estimator=surfaceEstimator(db.scenes,db.surfaces);
  const floors=['table','floor','cloth','wood','rug'];
  const walls=['wall','window','storage','brick','stone','panels','tiles'];
  const clamp=(x,l=0,h=1)=>Math.min(h,Math.max(l,x));
  function parse(text){
    const first=rules=>rules.find(([kind,re])=>re.test(text))?.[0];
    const floor=first([
      ['cloth',/\b(quilt|bed|blanket|duvet|sheet|fabric|towel|tablecloth|cloth|bedspread|pillow|couch|sofa)s?\b/i],
      ['rug',/\b(rug|carpet|mat|carpeting)s?\b/i],
      ['table',/\b(counter(?:top)?|table(?:top)?|desk|workbench|shelf)s?\b/i],
      ['wood',/\b(hardwood|(?:wood|wooden|plank) (?:floor|deck|porch|boards?))\b/i],
      ['floor',/\b(floors?|flooring|linoleum)\b/i],
      ['grass',/\b(grass|grassy|lawn|turf|meadow|pasture|playing field)\b/i],
      ['sand',/\b(beach|sandy|sand|dunes?)\b/i],
      ['snow',/\b(snow|snowy|snowfield|ice rink)\b/i],
      ['earth',/\b(mud|dirt|muddy|gravel|soil|earth)\b/i],
      ['paving',/\b(sidewalk|pavement|courtyard|cobblestone|concrete|patio|walkway)\b/i],
      ['road',/\b(road|street|railroad|highway|asphalt|runway)\b/i],
      ['water',/\b(river|ocean|sea|pond|lake|bay|canal|harbor|harbour)\b/i]]);
    const back=first([
      ['brick',/\b(brick|bricks|brickwork)\b/i],
      ['tiles',/\b(tile|tiled|tiles|ceramic) (?:bathroom )?walls?\b/i],
      ['stone',/\b(stone|rock|concrete) walls?\b/i],
      ['panels',/\b(paneling|panelling|panelled|paneled|wood(?:en)? walls?)\b/i],
      ['window',/\b(window|windows|curtains?)\b/i],
      ['fence',/\b(fence|fencing|railing)\b/i],
      ['storage',/\b(cupboards?|cabinets?|shelves)\b/i],
      ['wall',/\b(walls?|wallpaper)\b/i],
      ['mountain',/\b(mountain|mountains|peak|mountainous)\b/i],
      ['trees',/\b(forest|trees|woods|grove)\b/i],
      ['city',/\b(skyline|skyscrapers|city|buildings)\b/i]]);
    const pattern=first([['checks',/\b(checkered|checked|checkerboard|check|plaid|gingham)\b/i],
      ['stripes',/\b(stripe|striped|stripes)\b/i],['tile',/\b(tile|tiled|tiles)\b/i],
      ['stone',/\b(marble|granite|stone|concrete)\b/i],['wood',/\b(wood|wooden|oak|hardwood|pine)\b/i]]);
    return {floor,back,pattern};
  }
  function run(text,seed,mode='directed',opts={}){
    const p=base.run(text,seed,'world',opts);
    if(mode==='world')return p;
    const retain=mode==='rooms';
    if(retain)mode='directed';
    if(!['finish','predict','fitted','directed'].includes(mode))throw Error('Unknown surface policy');
    const scene=mode!=='finish'&&opts.scene?.trim()||text;
    const estimate=estimator.estimate(scene),literal=mode==='directed'?parse(scene):{};
    const old=p.setting,prior=mode==='finish';
    let floor=prior?old.ground:estimate.base,back=prior?(old.inside?'window':old.skyline):estimate.back;
    const override=(value,list,fallback)=>list.includes(value)?value:fallback;
    if(!prior)floor=override(opts.floor,db.surfaces.base,literal.floor||floor);
    if(!prior)back=override(opts.back,db.surfaces.back,literal.back||back);
    const constrained=!!(literal.floor||literal.back||opts.floor&&opts.floor!=='auto'||opts.back&&opts.back!=='auto');
    // Reconcile interior/exterior contradictions using the constrained plane first.
    if(!prior){
      if((literal.back||opts.back&&opts.back!=='auto')&&!(literal.floor||opts.floor&&opts.floor!=='auto')){
        if(walls.includes(back)&&!floors.includes(floor))floor=back==='brick'||back==='stone'?'paving':'floor';
        if(!walls.includes(back)&&floors.includes(floor))floor='grass';
      }
      if(floors.includes(floor)&&!walls.includes(back)&&!(literal.back||opts.back&&opts.back!=='auto'))back='wall';
      if(!floors.includes(floor)&&walls.includes(back)&&!(literal.back||opts.back&&opts.back!=='auto'))back='trees';
    }
    const inside=floors.includes(floor);
    const rec=db.surfaces.classes.find(x=>x[0]===floor);
    const q=p.surfaces={mode,estimate,literal,floor,back,inside,constrained,
      pattern:literal.pattern||null,detail:mode!=='predict',edge:rec[2],observations:rec[1]};
    if(retain){
      q.mode='rooms';
      q.preserve=back==='wall'&&literal.back!=='wall'&&opts.back!=='wall';
    }
    if(scene!==text)q.caption=scene;
    if(prior)return p;
    const ground=({wood:'floor',rug:'floor'})[floor]||floor;
    // Preserve the previous plan for the comparison and use a rendering-only setting.
    const s=q.setting={...old,inside,ground,skyline:back,
      horizon:clamp(.62*old.horizon+.38*rec[2]/1024,.28,.74),
      layers:old.layers.map(o=>({...o}))};
    for(const layer of s.layers){
      if(['mountain','city','trees','storage','fence'].includes(layer.name)){
        const v=layer.name===back?190:0;layer.avg=v;layer.mid=v;
      }
    }
    return p;
  }
  return {...base,run};
}

function paintSurfaces(ctx,s,p,layer){
  const q=p.surfaces,w=p.world;
  if(!q||!q.detail)return;
  const Y=w.line,N=1024;
  let state=(p.seed^0x7e319acb)>>>0;
  const rnd=()=>((state=Math.imul(state,1664525)+1013904223>>>0)/4294967296);
  const rect=(x,y,b,h,c)=>{ctx.fillStyle=c;ctx.fillRect(x,y,b,h)};
  function fade(top,end,a,b){
    const t=ctx.createLinearGradient(0,top,0,end);t.addColorStop(0,a);t.addColorStop(1,b);
    rect(0,top,N,end-top,t);
  }
  function panels(kind){
    const brick=kind==='brick',tile=kind==='tiles',wood=kind==='panels',stone=kind==='stone';
    fade(0,Y,wood?'#7c5536':tile?'#909a9e':'#aaa495',wood?'#35261c':'#777368');
    const H=brick?49:tile?119:wood?Y+10:86;
    const W=brick?126:tile?119:wood?92:174;
    const pad=wood?3:tile?4:7;
    for(let j=0;j*H<Y;j++){
      for(let x=-W*(1+.5*(j%2)*(brick||stone));x<N;){
        const b=W*(stone?.58+rnd()*.87:1);
        const y=Y-H*(j+1),a=b-pad,h=H-pad;
        const c=brick?[152,77,55]:wood?[159,107,68]:tile?[193,213,210]:[156,150,135];
        const v=(rnd()-.5)*(tile?14:56);
        rect(x,y,a,h,'rgb('+c.map(u=>Math.round(u+v)).join(',')+')');
        rect(x,y,a,3,'#fff5dc49');rect(x+a-3,y,3,h,'#140f1138');rect(x,y+h-3,a,3,'#110b0d42');
        if(tile){rect(x+5,y+6,a-11,8,'#ffffff30');rect(x+6,y+9,5,h-21,'#ffffff30')}
        else for(let k=0;k<(wood?130:55);k++){
          const u=rnd()*(a-8),z=rnd()*h;
          rect(x+u,y+z,wood?1+rnd()*2:Math.min(a-u,rnd()*19),wood?Math.min(h-z,rnd()*152):rnd()*5,
            k%2?'#211a2021':'#fff7d71f');
        }
        x+=b;
      }
    }
  }
  ctx.save();
  ctx.beginPath();ctx.rect(0,0,N,Y);ctx.clip();
  if(['brick','tiles','stone','panels'].includes(q.back))panels(q.back);
  else if(q.back==='wall'&&!q.preserve){
    fade(0,Y,'#d6c5ac','#f7e7cd');
    rect(0,Y-23,N,24,'#ebdec4');rect(0,Y-24,N,2,'#beae98');
  }else if(q.back==='fence'){
    ctx.beginPath();
    for(let i=-400;i<1500;i+=30)for(const d of [-1,1]){
      ctx.moveTo(i,Y);ctx.lineTo(i+240*d,Y-288);
    }
    ctx.lineWidth=2.2;ctx.strokeStyle='#4b504ed4';ctx.stroke();
    for(let x=40;x<N;x+=332)rect(x,Y-304,12,304,'#485250');
    rect(0,Y-296,N,10,'#616961');
  }
  if(['wall','brick','panels','stone','tiles'].includes(q.back)){
    ctx.filter='blur(15px)';ctx.globalAlpha=.18;
    const c=document.createElement('canvas');c.width=N;c.height=N;
    const g=c.getContext('2d');g.drawImage(layer,0,0);
    g.globalCompositeOperation='source-in';g.fillStyle='#160d16';g.fillRect(0,0,N,N);
    ctx.drawImage(c,w.source[0]<512?24:-24,15);
  }
  ctx.restore();
  const ground=q.floor;
  const indoor=['table','floor','wood','rug','cloth'].includes(ground);
  if(indoor||ground==='paving'||ground==='road'||ground==='earth'||ground==='sand'||ground==='snow'){
    const tile=q.pattern==='tile'||ground==='floor'&&!q.pattern||ground==='paving'&&q.pattern!=='stone';
    const fabric=['rug','cloth'].includes(ground)||['checks','stripes'].includes(q.pattern);
    const wood=!fabric&&!tile&&q.pattern!=='stone'&&['wood','table','floor'].includes(ground);
    const stone=q.pattern==='stone';
    const start=Y,span=N-Y;
    const z=(y)=>1/(.43+(y-start)*1.23/span);
    const palettes=ground==='snow'?[219,230,237]:ground==='earth'?[154,117,86]:ground==='sand'?[233,207,160]:
      stone?[169,167,161]:wood?[174,125,84]:tile?[192,185,169]:fabric?[218,201,179]:[111,112,114];
    const a=ctx.getImageData(0,start,N,span),d=a.data;
    const phase=Math.floor(rnd()*983);
    const ink=[[138,48,43],[34,83,113],[44,102,85],[135,82,120]][Math.floor(4*rnd())];
    const noise=(u,v)=>{
      let b=Math.imul(u,1367130551)^Math.imul(v,1116937813)^phase;
      b=Math.imul(b^(b>>>15),1597334677);return ((b^(b>>>12))>>>0)/4294967296-.5;
    };
    for(let y=start;y<N;y++){
      const depth=z(y),v=480*depth+phase;
      for(let x=0,i=(y-start)*4096;x<N;x++,i+=4){
        const u=(x-512)*depth+1900;
        const ix=Math.floor(u),iy=Math.floor(v);
        let grain=noise(ix,iy)*12+noise(ix>>2,iy>>2)*6+noise(ix>>4,iy>>4)*4;
        let dye=0;
        if(wood){
          const seam=v%122;
          const wave=v+4*Math.sin(u/103+v/75)+2*Math.cos(u/46+Math.sin(v/9));
          grain+=Math.sin(wave*2)*3.8+Math.cos(.72*wave)*4+noise(ix>>5,Math.floor(wave*1.7))*16+
             noise(0,Math.floor(v/122))*24+(seam<2?-41:seam<3.5?24:0);
        }else if(fabric){
          const uu=u+5*Math.sin(.035*v+.014*u),vv=v+3*Math.sin(.03*u);
          const stripes=q.pattern==='stripes';
          const i1=Math.floor(uu/54)%2,i2=Math.floor(vv/54)%2;
          dye=stripes?.88*i1:q.pattern==='checks'?.43*(i1+i2):.32;
          grain+=3*Math.sin(u*2)+4*Math.cos(v*2)+7*Math.cos(.035*u+.016*v);
        }else if(tile){
          const k=ground==='paving'?122:208;
          const tx=u%k,ty=v%k;
          grain+=noise(Math.floor(u/k),Math.floor(v/k))*21+(tx<3||ty<3?-49:tx<6||ty<6?19:0);
        }else if(stone)grain+=noise(ix>>1,iy>>1)*47+Math.sin((u+v+28*Math.sin(v/42))*.022)*9;
        else grain+=noise(ix>>2,iy>>2)*17+noise(ix>>3,iy>>3)*12;
        const gain=1.07-.17*((y-Y)/span)+.04*Math.sin(u/170);
        for(let c=0;c<3;c++){
          const target=((1-dye)*palettes[c]+dye*ink[c])*gain+grain;
          d[i+c]=indoor||stone||tile?target:.53*target+.47*d[i+c];
        }
      }
    }
    ctx.putImageData(a,0,start);
  }
  if(indoor||['wall','brick','tiles','panels','stone'].includes(q.back))
    fade(Y,Math.min(Y+76,N),'#2a1d203c','#2a1d2000');
}
