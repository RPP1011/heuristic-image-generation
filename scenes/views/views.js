// The contour and texture coordinates are shared. Keep one donor's high-frequency
// pattern and transfer the local mean and contrast from a small registered group.
function transferStatistics(mask,tiles){
  const n=256,w=n+1,N=n*n,K=w*w;
  const out=mask.slice(),mass=new Float64Array(N);
  const a=new Float64Array(K),b=new Float64Array(K);
  const means=tiles.map(()=>new Float32Array(N)),sd=tiles.map(()=>new Float32Array(N));
  function integral(tile,c){
    for(let y=1;y<=n;y++){
      let p=0,q=0;
      for(let x=1;x<=n;x++){
        const i=4*((y-1)*n+x-1),z=tile?tile[i+c]:1;
        p+=mask[i+3]*z;q+=mask[i+3]*z*z;
        const k=y*w+x;a[k]=a[k-w]+p;b[k]=b[k-w]+q;
      }
    }
  }
  function sum(s,x,y){
    const X=Math.max(0,x-10),U=Math.min(n,x+11);
    const Y=w*Math.max(0,y-10),V=w*Math.min(n,y+11);
    return s[V+U]-s[V+X]-s[Y+U]+s[Y+X];
  }
  integral(null,0);
  for(let y=0;y<n;y++)for(let x=0;x<n;x++)mass[y*n+x]=1/Math.max(1,sum(a,x,y));
  let gain=0,count=0;
  for(let c=0;c<3;c++){
    for(let j=0;j<3;j++){
      integral(tiles[j],c);
      for(let y=0;y<n;y++)for(let x=0;x<n;x++){
        const i=y*n+x;
        if(!mask[4*i+3])continue;
        const u=sum(a,x,y)*mass[i];
        means[j][i]=u;
        sd[j][i]=Math.sqrt(36+Math.max(0,sum(b,x,y)*mass[i]-u*u));
      }
    }
    for(let i=0;i<N;i++){
      if(!mask[4*i+3])continue;
      const u=.62*means[0][i]+.19*(means[1][i]+means[2][i]);
      const ratio=(.46*sd[0][i]+.27*(sd[1][i]+sd[2][i]))/sd[0][i];
      const g=Math.max(.68,Math.min(1.45,ratio));
      out[4*i+c]=u+g*(tiles[0][4*i+c]-means[0][i]);
      gain+=g;count++;
    }
  }
  return {data:out,shares:null,weights:{mean:[.62,.19,.19],contrast:[.46,.27,.27],radius:10,gain:gain/count}};
}

function viewModel(db,engine,solver,rig,land){
  const {catalog,bank,materials}=db.views;
  const models={};
  for(const key of ['typical','contrast','legacy']){
    if(key==='legacy'&&!db.outlines)continue;
    const shapes=key==='legacy'?db.outlines:Object.fromEntries(Object.entries(catalog)
      .map(([name,group])=>[name,group[key].map(v=>bank[v.key])]));
    const forms=quiltRenderer(shapes,key==='legacy'?db.registered:materials,engine.colors,null,transferStatistics);
    models[key]={forms,shapes,ground:grounding(db.evidence,solver,rig,land,forms),
      draw:compositor(null,figure,land.paint,forms.layer)};
  }
  function run(text,seed,mode,edit={}){
    const source={legacy:'legacy',typical:'typical',contrast:'contrast',transfer:'contrast',single:'contrast'}[mode];
    if(!models[source])throw Error('Unknown view set');
    const method=mode==='transfer'?'transfer':mode==='single'?'nearest':'scale';
    const plan=models[source].ground.run(text,seed,'selective',method,edit);
    plan.variant=mode;plan.sourceBank=source;
    for(const o of plan.objects){
      if(!o.form||source==='legacy')continue;
      const meta=catalog[o.name][source][o.form.view];
      o.selection={...meta,contributors:materials[meta.key].matches};
      // Credit all three shape sources even in the one-texture control.
      o.ids=o.selection.contributors.map(c=>c.source);
    }
    return plan;
  }
  return {models,run,draw:plan=>models[plan.sourceBank].draw(plan)};
}
