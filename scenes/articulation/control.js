// All stochastic choices are pure functions of seed and subject slot.
function poseControl(atlas,solver){
  const models=atlas.models;
  const patterns=Object.entries(atlas.patterns).map(([k,s])=>[k,new RegExp('\\b(?:'+s+')\\b','i')]);
  const actions=Object.keys(models).filter(k=>k!=='any');
  function sample(items,weight,u){
    const w=items.map(weight);
    let v=u*w.reduce((s,n)=>s+n,0);
    for(let i=0;i<w.length;i++)if((v-=w[i])<0)return i;
    return w.length-1;
  }
  function random(seed,salt){
    let x=(seed^salt)>>>0;
    x=Math.imul(x^(x>>>16),0x7feb352d);
    x=Math.imul(x^(x>>>15),0x846ca68b);
    return ((x^(x>>>16))>>>0)/4294967296;
  }
  function compose(graph,text,seed,method='contact',override='auto'){
    const scene=solver.compose(graph,seed,'plan');
    if(method==='plan')return scene;
    if(!['blind','action','distinct','contact'].includes(method))throw Error('Unknown mode');
    scene.method=method;
    for(const [i,o] of scene.objects.entries()){
      if(o.name!=='person')continue;
      const edge=scene.links.find(e=>e.s===i&&['ride','hold','on'].includes(e.r));
      const target=edge&&scene.objects[edge.t];
      const hit=patterns.find(([,p])=>p.test(text));
      let verb=hit?.[0]||'stand';
      if(edge?.r==='ride'){
        verb=['motorcycle','bicycle'].includes(target.name)?'cycle':
          ['horse','elephant'].includes(target.name)?'mount':'sit';
      }
      if(override!=='auto')verb=override;
      const k=method==='blind'?actions[sample(actions,a=>models[a].total,random(o.key,327))]:verb;
      const m=models[k]||models.any,highlight=['distinct','contact'].includes(method);
      const idx=sample(m.modes,r=>r.n*(highlight?(r.lift||1):1),random(o.key,37));
      const rec=m.modes[idx],p=rec.p;
      const [x,y,w,h]=o.box;
      let scale=Math.min(227,h/3.45),cx=x+w/2,cy=y+h/2;
      const touch=method==='contact'&&edge;
      let contact=null;
      // Seat the pelvis over the support and put one leg behind a mount.
      if(touch&&(edge.r==='ride'||(edge.r==='on'&&verb==='sit'))){
        const [u,v,W,H]=target.box;
        const seat=verb==='sit',bike=verb==='cycle';
        scale=Math.min(215,(v+H*(seat?.52:.23)-28)/1.82,
                       seat?H*.52:bike?Math.max(W*.23,H*.34):Math.max(W*.19,H*.34));
        cx=u+W*(bike?.42:.5);cy=v+H*(seat?.52:bike?.16:.25);
        o.depth=target.depth+1;
        contact={type:seat?'seat':'straddle',target:edge.t};
      }
      // Contain all joints in the frame without anisotropic stretching.
      const bounds=[0,1].map(j=>[Math.min(...p.map(q=>q[j]))-.35,Math.max(...p.map(q=>q[j]))+.35]);
      scale=Math.min(scale,...bounds.map(([l,r])=>966/(r-l)));
      const contain=(z,[l,r])=>Math.max(28-l*scale,Math.min(996-r*scale,z));
      cx=contain(cx,bounds[0]);cy=contain(cy,bounds[1]);
      const joints=p.map(([u,v])=>[cx+u*scale,cy+v*scale]);
      if(touch&&edge.r==='hold'&&target.name!=='person'){
        const [,,tw,th]=target.box;
        // Reach to the open side. Equal-length two-link IK, elbow down.
        const side=cx<512?1:-1;
        const hand=side*(joints[1][0]-joints[2][0])>0?5:6;
        const [ax,ay]=joints[hand-4];
        const down=['suitcase','handbag'].includes(target.name);
        const reach=scale*side*(down?.42:.83),drop=scale*(down?.98:.28);
        const hx=Math.max(68,Math.min(956,ax+reach)),hy=Math.max(68,Math.min(956,ay+drop));
        const dx=hx-ax,dy=hy-ay;
        const offset=Math.sqrt(Math.max(0,(.55*scale)**2/Math.max(1,dx*dx+dy*dy)-.25));
        joints[hand-2]=[ax+dx/2-side*dy*offset,ay+dy/2+side*dx*offset];
        joints[hand]=[hx,hy];
        const [fraction,size]=({
          umbrella:[.88,1.84],suitcase:[.06,1.28],bottle:[.49,.64],cup:[.48,.52],
          'tennis racket':[.82,1.51],'baseball bat':[.86,1.7],'teddy bear':[.37,1.1],
          'sports ball':[.55,.48],'cell phone':[.5,.32]
        })[target.name]||[.46,1.08];
        const factor=Math.min(scale*size/Math.max(tw,th),(hx-15)/(.5*tw),(1009-hx)/(.5*tw),
                              (hy-15)/(fraction*th),(1009-hy)/((1-fraction)*th));
        const W=factor*tw,H=factor*th;
        target.box=[hx-W/2,hy-fraction*H,W,H];
        target.depth=o.depth+1;
        contact={type:'grip',target:edge.t,hand,fraction};
      }
      o.layoutBox=o.box;
      const lx=Math.min(...joints.map(q=>q[0]))-.29*scale;
      const ly=Math.min(...joints.map(q=>q[1]))-.29*scale;
      o.box=[lx,ly,Math.max(...joints.map(q=>q[0]))+.29*scale-lx,
             Math.max(...joints.map(q=>q[1]))+.135*scale-ly];
      o.ids=[]; // no human texture or silhouette is rendered
      o.pose={verb,action:k,mode:idx,examples:rec.n,training:m.total,lift:rec.lift,
              scale,origin:[cx,cy],joints,contact,palette:Math.floor(random(o.key,19)*6),
              complexion:Math.floor(random(o.key,117)*5)};
      if(method!=='blind'&&hit)scene.ignored=scene.ignored.filter(t=>!hit[1].test(t));
    }
    return scene;
  }
  return {compose,actions};
}
if(typeof module!=='undefined')module.exports=poseControl;
