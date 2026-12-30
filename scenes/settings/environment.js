// Learned vertical profiles and a small, shared library of procedural marks.
function environment(model){
  function infer(text,seed,mode='scene'){
    const rows=model.base.slice(),words=[];
    for(const w of new Set(text.toLowerCase().match(/[a-z]+/g)||[])){
      if(!Object.hasOwn(model.words,w))continue;
      const [count,delta]=model.words[w];
      words.push({w,count});
      for(let j=0;j<rows.length;j++)rows[j]+=delta[j];
    }
    const layers=model.groups.map((name,j)=>{
      const column=Array.from({length:6},(_,i)=>Math.max(1,rows[i*model.groups.length+j]));
      const avg=column.reduce((a,b)=>a+b)/6;
      if(mode==='flat')column.fill(avg);
      return {name,column,avg,top:(column[0]+column[1])/2,mid:(column[2]+column[3])/2,
              low:(column[4]+column[5])/2};
    });
    const L=Object.fromEntries(layers.map(o=>[o.name,o]));
    function best(choices,stat){return choices.split(' ').sort((a,b)=>L[b][stat]-L[a][stat])[0]}
    const interior=layers.filter(o=>['wall','window','floor','storage','table','cloth'].includes(o.name))
                          .reduce((a,o)=>a+o.avg,0);
    const inside=interior>layers.reduce((a,o)=>a+o.avg,0)*.48;
    const ground=inside?best('table floor cloth','low'):best('water grass earth sand snow road paving','low');
    const skyline=best('trees city mountain sky','mid');
    const h=L[ground].column.findIndex((v,i)=>v>=L[ground].low*.7&&i>=1);
    const horizon=inside?.635:Math.max(.39,Math.min(.71,(h+.4)/6));
    const opaque=layers.sort((a,b)=>b.avg-a.avg);
    return {mode,seed,words,inside,ground,skyline,horizon,layers:opaque};
  }

  function paint(ctx,plan){
    const {mode,seed,ground,inside,skyline}=plan;
    let state=(seed^0xb926d377)>>>0;
    function rand(){
      state=(Math.imul(state,1664525)+1013904223)>>>0;
      return state/4294967296;
    }
    const L=Object.fromEntries(plan.layers.map(o=>[o.name,o]));
    const colors={sky:'#92cbe1',water:'#4089a2',city:'#a88e77',trees:'#548169',mountain:'#788b9e',
      fence:'#b38a68',road:'#747f86',paving:'#bcae98',grass:'#8ca653',sand:'#e9c58a',earth:'#bd8358',
      snow:'#e4edf2',wall:'#e4c7a6',window:'#a7d9df',table:'#ac704a',storage:'#aa7655',floor:'#bd936d',cloth:'#947787'};
    const mix=(a,b,t)=>'#'+[1,3,5].map(j=>Math.round(parseInt(a.slice(j,j+2),16)*(1-t)+parseInt(b.slice(j,j+2),16)*t).toString(16).padStart(2,'0')).join('');
    const dark=(a,t)=>mix(a,'#182c3b',t),light=(a,t)=>mix(a,'#fff4dc',t);
    function rect(x,y,w,h,color){ctx.fillStyle=color;ctx.fillRect(x,y,w,h)}
    function ellipse(x,y,a,b,c){ctx.fillStyle=c;ctx.beginPath();ctx.ellipse(x,y,a,b,0,0,Math.PI*2);ctx.fill()}
    function poly(pts,color){
      ctx.fillStyle=color;ctx.beginPath();ctx.moveTo(...pts[0]);
      for(const p of pts.slice(1))ctx.lineTo(...p);
      ctx.closePath();ctx.fill();
    }
    function fade(y,Y,a,b){
      const g=ctx.createLinearGradient(0,y,0,Y);g.addColorStop(0,a);g.addColorStop(1,b);rect(0,y,1024,Y-y,g)
    }
    const y=Math.round(1024*plan.horizon),base=colors[ground],sun=rand()<.5?185:839;
    const sky=ground==='snow'?'#88adc9':colors.sky;
    if(inside)fade(0,y,'#ccac91','#ffe6bf');
    else fade(0,y,sky,'#fff1ce');
    fade(y,1024,light(base,.32),dark(base,.12));
    if(mode==='palette')return;

    function mountains(line,height,col,snow){
      const a=[[-80,line]],peaks=[];
      let x=-130;
      while(x<1100){
        const span=190+rand()*310,h=height*(.54+rand()*.46),peak=x+span*(.3+.45*rand());
        const A=[x,line-h*.36],B=[peak,line-h],C=[x+span,line-h*.35];
        a.push(A,[x+(peak-x)*.56,line-h*.65],B,[peak+.23*(C[0]-peak),line-h*.8],C);
        peaks.push([A,B,C,h]);x+=span;
      }
      poly([...a,[1200,line],[-80,line]],col);
      for(const [A,B,C,h] of peaks){
        const [u,v]=B;
        poly([B,C,[u+.36*(C[0]-u),line],[u-.08*h,v+.33*h]],dark(col,.12));
        if(snow)poly([B,[u+.23*(C[0]-u),v+.2*h],[u+.1*h,v+.17*h],[u+.06*h,v+.29*h],
                       [u-.03*h,v+.157*h],[u+.37*(A[0]-u),v+.27*h]],'#eff3ed');
      }
    }
    function tree(x,Y,h,c,pine){
      const w=h*.021;
      rect(x-w,Y-h*.79,w*2,h*.79,dark(c,.63));
      if(pine){
        for(let k=0;k<3;k++){
          const a=h*(.124+.04*k),b=Y-h*(1-.18*k);
          poly([[x,b],[x-a,b+.435*h],[x+a,b+.435*h]],k===0?light(c,.06):dark(c,.077*k));
          if(ground==='snow')poly([[x,b],[x-.53*a,b+.23*h],[x+.51*a,b+.22*h]],'#eef4f2');
        }
      }else{
        const r=h*.206;
        ellipse(x,Y-.68*h,r*1.2,r*1.41,c);
        for(let i=0;i<17;i++){
          const a=rand()*6.283,b=r*(.76+rand()*.4);
          ellipse(x+b*Math.cos(a),Y-h*.68+1.1*b*Math.sin(a),r*(.38+rand()*.33),r*.54,
             Math.sin(a)<-.2?light(c,rand()*.24):dark(c,rand()*.19));
        }
        poly([[x-w,Y-.44*h],[x-4*w,Y-.63*h],[x+w,Y-.5*h],[x+6*w,Y-.65*h],[x+w,Y-.43*h]],dark(c,.52));
      }
    }
    function buildings(line,h,c,detail){
      for(let x=-50;x<1024;){
        const w=62+rand()*106,H=h*(.28+.71*rand()),top=line-H;
        const col=rand()<.48?light(c,.29*rand()):dark(c,.28*rand());
        rect(x,top,w,H,col);rect(x,top,w*.2,H,dark(col,.17));
        rect(x-2,top-5,w+3,6,dark(col,.25));
        if(rand()>.58)rect(x+.42*w,top-19,.34*w,15,dark(col,.1));
        if(detail){
          for(let j=top+13;j<line-16;j+=31)for(let u=x+.28*w;u<x+w-14;u+=24){
            rect(u,j,13,19,rand()<.18?'#ffe4a9':dark(col,.56));
            rect(u,j+15,13,4,light(col,.06));
          }
        }
        x+=w-1;
      }
    }
    function water(Y,Y2){
      fade(Y,Y2,'#91c5ce','#347f96');
      for(let i=0;i<350;i++){
        const r=rand(),l=4+rand()*(22+52*r),u=rand()*1024;
        rect(u,Y+r*(Y2-Y),l,.8+2*r,Math.abs(u-sun)<96*r+27?'#fff8d997':rand()<.44?'#d6f2e75c':'#16497732');
      }
    }
    if(!inside){
      ellipse(sun,135,63,63,'#fff1c7');
      for(let i=0;i<9;i++){
        const x=rand()*1120-70,u=rand()*(y*.6)+30;
        for(let j=0;j<6;j++)ellipse(x+j*24,u-rand()*11,34+23*rand(),7+15*rand(),'#fcf9ed66');
      }
      const high=L.mountain.mid>54||ground==='snow'||skyline==='mountain';
      const urban=L.city.mid>78||skyline==='city';
      const forest=L.trees.mid>132;
      const coast=ground==='sand'&&L.water.avg>28;
      const line=coast?Math.round(y*.8):y;
      if(high||(!urban&&L.mountain.avg>26)){
        mountains(line,high?y*.72:138,'#9aafba',high);
        mountains(line,high?y*.42:74,'#718d99',false);
      }
      if(urban){
        buildings(line,.41*y,'#a9b5b4',false);
        buildings(line,.67*y,colors.city,true);
      }
      if(L.trees.mid>38&&L.trees.mid>L.water.mid*.33){
        const h=forest?.65*y:urban?.13*y:.21*y;
        for(let k=0;k<2;k++)for(let x=-50;x<1100;x+=12+rand()*h*.24){
          tree(x,line,h*(.5+.6*rand())*(1-.26*k),k?'#416860':'#72937a',high||forest);
        }
      }
      if(ground==='water'||coast)water(line,coast?y:1024);
      if(coast)for(let i=0;i<80;i++)ellipse(1024*rand(),y,18+rand()*55,3+rand()*9,'#fffae69e');
      if(ground==='road'||ground==='paving'){
        const center=410+rand()*205;
        poly([[0,y],[center-50,y],[center-840,1024],[0,1024]],'#c6bca9');
        poly([[1024,y],[center+50,y],[center+840,1024],[1024,1024]],'#d8c8b0');
        for(const side of [-1,1]){
          poly([[center+side*44,y],[center+side*50,y],[center+side*840,1024],[center+side*797,1024]],'#fff1c1');
          for(let i=0;i<5;i++){
            const r=(i+1)/7;
            const t=y+r*r*(1024-y),X=center+side*(75+882*r*r),H=53+440*r*r;
            rect(X,t-H,H*.035,H,'#374849');rect(X-H*.057,t-H,H*.15,H*.074,'#374849');
            rect(X-H*.031,t-H*.98,H*.1,H*.04,'#ffe4a1');
          }
        }
      }
      if(ground!=='water'){
        for(let i=0;i<1100;i++){
          const t=rand(),X=rand()*1024,Y=y+(1024-y)*t;
          const a=rand()>.53?'#29372d20':'#fff8d334';
          if(ground==='grass')poly([[X,Y],[X+4*t,Y-18*t*rand()],[X+5*t,Y]],a);
          else rect(X,Y,rand()*42*t+1,t*3+.3,a);
        }
      }
      if(forest||(skyline==='trees'&&ground==='grass')){
        for(const x of [26,985])tree(x,y+82+rand()*160,320+rand()*531,'#345d50',high||forest);
      }
      if(L.fence.mid>53){
        for(let x=0;x<1024;x+=90)rect(x,y-60,10,78,'#82654c');
        for(let i=0;i<2;i++)rect(0,y-53+i*34,1024,9,'#bd9b75');
      }
    }else{
      rect(0,0,1024,32,'#ffeed3');
      rect(0,y-31,1024,31,'#f6e6c6');
      rect(0,y,1024,8,'#51392969');
      for(let i=-5;i<=5;i++)poly([[510+i*112,y],[514+i*112,y],[514+i*224,1024],[508+i*224,1024]],'#492b2535');
      for(let i=0;i<5;i++)rect(0,y+Math.pow(i/5,1.6)*(1024-y),1024,3,'#58342642');
      const u=sun<500?52:654;
      rect(u-16,105,344,378,'#fff5d9');rect(u,120,312,346,'#9ecbda');
      for(let i=0;i<5;i++)tree(u+60*i+26,465,80+rand()*121,'#759975',false);
      rect(u+146,112,17,356,'#fff6e0');rect(u,308,312,15,'#fff6e0');
      rect(u-30,470,373,25,'#aa7850');
      const v=u===52?653:59;
      if(L.storage.avg>36){
        for(let j=0;j<2;j++){
          const x=v+161*j;
          rect(x,60,156,506,'#886444');rect(x+10,71,135,478,'#bd8758');
          rect(x+132-j*113,287,10,46,'#563934');
        }
      }else{
        rect(v,129,270,238,'#805336');rect(v+12,141,246,214,'#fbebcc');
        rect(v+31,161,208,173,'#93bccc');ellipse(v+94,216,32,32,'#f5c478');
        poly([[v+31,334],[v+97,252],[v+167,301],[v+239,231],[v+239,334]],'#4e7467');
      }
      if(ground==='table'||ground==='cloth'){
        fade(y-30,1024,light(base,.31),base);
        for(let i=0;i<58;i++)rect(rand()*1024,y+rand()*385,rand()*326,rand()*4,'#64351d21');
      }else poly([[u,y],[u+302,y],[u+483,913],[u+37,913]],'#fff2c95e');
    }
    const fog=ctx.createRadialGradient(512,506,45,512,506,626);
    fog.addColorStop(0,'#fff4df45');fog.addColorStop(1,'#fff4df00');rect(0,0,1024,1024,fog);
  }
  return {infer,paint};
}
if(typeof module!=='undefined')module.exports=environment;
