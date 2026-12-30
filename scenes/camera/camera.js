// One similarity for the whole plan. Preserve relations and move pose coordinates too.
function cameraModel(db,engine,solver,rig,land){
  const base=structureModel(db,engine,solver,rig,land);
  const model=db.framing;
  const clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
  function predict(text,name){
    const words=text.toLowerCase().match(/[a-z0-9]+/g)||[];
    const keys=new Set([...words,...words.slice(1).map((w,i)=>words[i]+' '+w)]);
    const prior=model.base[name]||model.globalMean;
    const raw=prior.map((x,i)=>x+model.intercept[i]),terms=[];
    for(const k of keys){
      if(!Object.hasOwn(model.terms,k))continue;
      const [count,...delta]=model.terms[k];
      terms.push({k,count,delta});
      for(let j=0;j<3;j++)raw[j]+=delta[j];
    }
    return {prior,raw,terms,intercept:model.intercept};
  }
  function run(text,seed,mode='camera',edit={}){
    if(!['fixed','category','scale','camera'].includes(mode))throw Error('Unknown framing mode');
    const p=base.run(text,seed,'predicted',edit),os=p.objects;
    if(!os.length){p.camera={mode,reason:'No recognized foreground'};return p}
    const ids=os.map((o,i)=>i);
    function size(i){const o=os[i];return o.box[2]*o.box[3]*(o.inferred?.4:1)}
    const id=ids.sort((a,b)=>size(b)-size(a))[0],o=os[id];
    const info=predict(text,o.name),{prior,raw}=info;
    const [x,y,w,h]=o.box;
    const cx=x+w/2,cy=y+h/2;
    const want=[clamp(Math.exp(mode==='category'?prior[0]:raw[0]),.08,.965),
      ...(mode==='camera'?raw:prior).slice(1)];
    const c=p.camera={mode,id,name:o.name,...info,want,original:os.map(a=>a.box.slice())};
    if(mode==='fixed')return p;
    const min=[0,1].map(i=>Math.min(...os.map(a=>a.box[i])));
    const max=[0,1].map(i=>Math.max(...os.map(a=>a.box[i]+a.box[i+2])));
    const s=Math.min(want[0]*1024/Math.max(w,h)*(edit.zoom??1),1000/(max[0]-min[0]),1000/(max[1]-min[1]));
    const offset=[cx,cy].map((v,i)=>clamp(1024*(want[i+1]+(edit.pan?.[i]??0))-s*v,12-min[i]*s,1012-max[i]*s));
    const move=([u,v])=>[u*s+offset[0],v*s+offset[1]];
    const transform=([u,v,a,b])=>[...move([u,v]),a*s,b*s];
    for(const a of os){
      a.box=transform(a.box);
      if(a.pose){
        a.pose.joints=a.pose.joints.map(move);
        a.pose.origin=move(a.pose.origin);
        a.pose.scale*=s;
      }
    }
    const op=p.interaction;
    if(op.active){
      op.initial=transform(op.initial);op.scale*=s;
    }
    c.factor=s;c.offset=offset;
    c.delivered=[Math.max(w,h)*s/1024,...move([cx,cy]).map(a=>a/1024)];
    return p;
  }
  return {...base,predict,run};
}
