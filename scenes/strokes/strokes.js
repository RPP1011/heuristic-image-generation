// Programs are sequences of pen moves. Geometry and paint are independent.
function strokeEngine(bank){
  const known=new Map(Object.keys(bank.programs).map(k=>[k.toLowerCase(),k]));
  const extra=new Map(Object.keys(bank.extra||{}).map(k=>[k.toLowerCase(),k]));
  const colors={red:'#e05240',orange:'#ef8b33',blue:'#448acf',yellow:'#f3bf3a',gold:'#e7a331',
    green:'#4da373',purple:'#9b6abb',pink:'#e8839e',black:'#45434a',white:'#f8f4e8',
    silver:'#a1b1bb',gray:'#8b969c',grey:'#8b969c',brown:'#ad6846',turquoise:'#35acaa'};
  const defaults=['#e3694a','#408db6','#f3b43c','#56a28a','#b17baa','#dc8267'];
  const ignored=new Set(('an the and with from under over near beside next right left above below on over in of to for at into behind front two three one tiny very large small tall little '+
    'sketch imaginative photograph watercolor drawing illustration realistic painting painted pen paper cream portrait colored photo detailed macro simple print background ink close view oil paint picture image art cartoon style cream').split(' '));
  const many={two:2,three:3,four:4};
  function rand(seed,i){
    let a=Math.imul(seed^Math.imul(i+7,0x9e3779b1),0x85ebca6b);
    a=Math.imul(a^(a>>>16),0xc2b2ae35);return ((a^(a>>>16))>>>0)/4294967296;
  }
  function parse(text,mode){
    const words=text.toLowerCase().match(/[a-z]+(?:-[a-z]+)*/g)||[];
    const isFull=mode==='support',useWords=mode!=='direct';
    const items=[],missing=[];
    let color=null,size=1,count=1;
    for(let i=0;i<words.length;){
      const w=words[i];
      if(Object.hasOwn(colors,w)&&!(w==='orange'&&i===words.length-1)){color=w;i++;continue}
      if(Object.hasOwn(many,w)){count=many[w];i++;continue}
      if(['tiny','little','small','large','big','huge'].includes(w)){
        size=['tiny','little','small'].includes(w)?.6:1.22;i++;continue
      }
      if(ignored.has(w)||w.length<2){i++;continue}
      let match=null;
      const options=[];
      for(let n=Math.min(4,words.length-i);n>0;n--){
        const t=words.slice(i,i+n).join(' ');
        const forms=[t];
        if(t.endsWith('ies'))forms.push(t.slice(0,-3)+'y');
        if(t.endsWith('es'))forms.push(t.slice(0,-2));
        if(t.endsWith('s'))forms.push(t.slice(0,-1));
        for(const term of forms){
          const name=known.get(term)||(isFull&&extra.get(term));
          const candidates=Object.hasOwn(bank.lookup,term)?bank.lookup[term]:null;
          if(name)options.push({term,name,n,kind:known.has(term)?'learned':'extension',score:1.1+.3*n});
          else if(useWords&&candidates){
            const [donor,s]=candidates[0];
            if(s>=.64||(!items.length&&n>=1))options.push({term,name:donor,n,kind:'analogy',candidates,score:s+.3*n});
          }
        }
      }
      match=options.sort((a,b)=>b.score-a.score)[0];
      if(!match){missing.push(w);i++;continue}
      for(let j=0;j<count&&items.length<5;j++)items.push({...match,at:i,color,size});
      i+=match.n;color=null;size=1;count=1;
    }
    const between=items.length<2?'':words.slice(items[0].at+items[0].n,items[1].at).join(' ');
    let relation='row';
    if(/\b(left|right|above|below|under|beneath|over|atop|on)\b/.test(between)){
      relation=/\bleft\b/.test(between)?'left':/\bright\b/.test(between)?'right':
       /\b(below|under|beneath)\b/.test(between)?'below':'above';
    }
    return {items,missing,relation};
  }
  function run(text,seed=123,mode='transfer',opts={}){
    if(!['direct','transfer','chords','support'].includes(mode))throw Error('Unknown program');
    if(mode==='support'&&!bank.extra)throw Error('Extension not bundled');
    const {items,missing,relation}=parse(text,mode);
    const n=items.length;
    const objects=items.map((item,i)=>{
      const row=bank.programs[item.name]||bank.extra?.[item.name];
      const key=(seed+Math.imul(i+1,541))>>>0;
      const id=i===0&&Number.isInteger(opts.view)?Math.max(0,Math.min(row.length-1,opts.view)):
        Math.min(row.length-1,Math.floor(rand(key,3)*row.length));
      const src=row[id],ops=[];
      const jitter=Math.max(0,Math.min(2,opts.variation??1));
      const point=(x,y)=>{
        const u=x/255-.5,v=y/255-.5;
        return [x+18*jitter*(rand(key,7)-.5)*v+6*jitter*Math.sin(5*u+rand(key,6)*6)*v,
          y+15*jitter*(rand(key,9)-.5)*u+9*jitter*Math.sin(4*v+rand(key,10)*6)*u].map(a=>Math.round(a*100)/100);
      };
      for(const [j,st] of src.strokes.entries()){
        const a={from:point(st[0],st[1]),votes:st[2],arcs:[]};
        for(let b=3;b<st.length;b+=3){
          const edit=i===0&&opts.path===j&&opts.arc===(b-3)/3;
          const bend=edit&&bank.arcs[opts.bend]?opts.bend:st[b+2];
          a.arcs.push({to:point(st[b],st[b+1]),bend:mode==='chords'?-1:bend});
        }
        ops.push(a);
      }
      const coords=ops.flatMap(a=>[a.from,...a.arcs.map(v=>v.to)]);
      const bounds=[0,1].map(k=>[Math.min(...coords.map(p=>p[k])),Math.max(...coords.map(p=>p[k]))]);
      const span=Math.max(...bounds.map(([a,b])=>b-a),170);
      const center=bounds.map(([a,b])=>(a+b)*.5);
      const pos=n===2&&['right','below'].includes(relation)?1-i:i;
      const vertical=n===2&&['above','below'].includes(relation);
      const line=n<=3,cols=line?n:Math.ceil(n/2);
      const u=line?(pos+.5)/n:((i%cols)+.5)/cols;
      const v=line?.5:i<cols?.285:.715;
      const scale=Math.min(n===1?717:880/cols,(n===1?735:920/cols)*item.size)/span;
      const preferred=(i===0&&opts.color)||item.color;
      const ink=Object.hasOwn(colors,preferred)?colors[preferred]:defaults[(Math.floor(rand(seed,55)*6)+i*2)%6];
      return {...item,key,id,fit:src.fit,ops,center,scale,ink,xy:[(vertical?v:u)*1024,(vertical?u:v)*1024]};
    });
    return {text,seed,mode,relation,objects,missing,outline:!!opts.outline||/\b(pen sketch|ink drawing|line art)\b/i.test(text),
      width:Math.max(1,Math.min(13,opts.width??5.8))};
  }
  function surface(w){
    const c=document.createElement('canvas');c.width=c.height=w;return c;
  }
  function path(g,op){
    g.beginPath();let [x,y]=op.from;g.moveTo(x,y);
    for(const a of op.arcs){
      const [u,v]=a.to,dx=u-x,dy=v-y,code=bank.arcs[a.bend];
      if(code){
        const p=[];
        for(let j=0;j<6;j+=2)p.push([x+dx*code[j]-dy*code[j+1],y+dy*code[j]+dx*code[j+1]]);
        for(let j=0;j<3;j++){
          const [h,k]=p[j],[r,s]=p[j+1]||a.to;
          g.quadraticCurveTo(h,k,(h+r)*.5,(k+s)*.5);
        }
      }
      g.lineTo(u,v);x=u;y=v;
    }
    g.stroke();
  }
  function raster(o,plan){
    const w=640,scale=2.2;
    const c=surface(w),g=c.getContext('2d',{willReadFrequently:true});
    const x=w/2-scale*o.center[0],y=w/2-scale*o.center[1];
    g.setTransform(scale,0,0,scale,x,y);
    g.strokeStyle='#172637';g.lineJoin=g.lineCap='round';g.lineWidth=plan.width+3;
    for(const op of o.ops)path(g,op);
    g.resetTransform();
    // Seal short gaps, flood from the exterior, then paint each enclosed region.
    const data=g.getImageData(0,0,w,w),d=data.data;
    const labels=new Int32Array(w*w),queue=new Int32Array(w*w);
    for(let k=0;k<labels.length;k++)if(d[4*k+3]>82)labels[k]=-1;
    let region=0;
    const rgb=o.ink.slice(1).match(/../g).map(r=>parseInt(r,16));
    const light=plan.outline?[255,251,237]:rgb;
    for(let i=0;i<labels.length;i++)if(!labels[i]){
      region++;
      let start=0,end=1;queue[0]=i;labels[i]=region;
      const push=t=>{if(labels[t]===0){labels[t]=region;queue[end++]=t}};
      while(start<end){
        const k=queue[start++],col=k%w;
        if(col)push(k-1);if(col+1<w)push(k+1);
        if(k>=w)push(k-w);if(k<w*w-w)push(k+w);
      }
      if(region===1)continue;
      const tint=end<1100?.78:.08+.27*rand(o.key,region+70);
      for(let j=0;j<end;j++){
        const k=queue[j],r=k%w,h=(k/w)|0;
        const a=plan.outline?1:tint+.15*(1-h/w)+.06*(1-r/w);
        for(let b=0;b<3;b++)d[k*4+b]=light[b]*(1-a)+[255,248,229][b]*a;
        d[4*k+3]=255;
      }
    }
    for(let i=0;i<labels.length;i++)if(labels[i]===-1){
      for(let k=0;k<3;k++)d[4*i+k]=(plan.outline?[246,242,230]:light)[k];
      d[4*i+3]=255;
    }
    g.putImageData(data,0,0);g.setTransform(scale,0,0,scale,x,y);
    g.lineWidth=plan.width;g.strokeStyle=plan.outline?o.ink:'#192938';
    for(const op of o.ops)path(g,op);
    return c;
  }
  function draw(p){
    const c=surface(1024),g=c.getContext('2d');
    const wash=g.createLinearGradient(0,0,224,1024);
    wash.addColorStop(0,'#fffdf3');wash.addColorStop(1,'#f1e7ce');
    g.fillStyle=wash;g.fillRect(0,0,1024,1024);
    for(const o of p.objects){
      const layer=raster(o,p),w=640*o.scale/2.2;
      g.save();g.translate(...o.xy);
      g.shadowColor='#7c513236';g.shadowOffsetX=3;g.shadowOffsetY=8;g.shadowBlur=13;
      g.drawImage(layer,-w/2,-w/2,w,w);g.restore();
    }
    const im=g.getImageData(0,0,1024,1024),d=im.data;
    for(let i=0;i<d.length;i+=4){
      const a=(rand(1253,i/4)-.5)*10;
      for(let k=0;k<3;k++)d[i+k]+=a;
    }
    g.putImageData(im,0,0);
    return c;
  }
  return {run,draw,parse};
}
