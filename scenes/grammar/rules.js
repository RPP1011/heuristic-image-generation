// All coordinates are in a 16 by 16 normalized contour grid.
// A clause selects a source view and translates a 4 by 4 region at all scales.
function contourRules(){
  const bit=(m,x,y)=>x<0||y<0||x>15||y>15?0:(m[y]>>x)&1;
  const shifts=[[0,0],[-2,0],[2,0],[0,-2],[0,2],[-2,-2],[2,-2],[-2,2],[2,2]];
  function globalCost(a,b){
    let diff=0;
    for(let y=0;y<16;y++){
      let x=a.mask[y]^b.mask[y];
      while(x){diff++;x&=x-1}
    }
    return [diff/256,Math.abs(Math.log(a.ratio/b.ratio))];
  }
  function proposals(target,sources){
    const global=sources.map(b=>globalCost(target,b));
    return Array.from({length:16},(_,i)=>{
      const x=(i%4)*4,y=(i>>2)*4,rows=[];
      for(let j=0;j<sources.length;j++){
        const b=sources[j],a=target;
        for(const [dx,dy] of shifts){
          if(x+dx<0||y+dy<0||x+dx>12||y+dy>12)continue;
          let core=0,lost=0,near=0,far=0,fill=0,disagree=0,edges=0;
          for(let v=-4;v<8;v++)for(let u=-4;u<8;u++){
            const X=x+u,Y=y+v,U=X+dx,V=Y+dy;
            const s=bit(a.mask,X,Y),t=bit(b.mask,U,V);
            const d=s^t;
            far+=d;
            if(u>=-2&&v>=-2&&u<6&&v<6)near+=d;
            if(u<0||v<0||u>=4||v>=4)continue;
            core+=d;fill+=s;lost+=s*d;
            if(!s)continue;
            for(const [h,k] of [[1,0],[-1,0],[0,1],[0,-1]]){
              let ca=0,cb=0;
              while(ca<8&&bit(a.mask,X+h*ca,Y+k*ca))ca++;
              while(cb<8&&bit(b.mask,U+h*cb,V+k*cb))cb++;
              disagree+=Math.abs(ca-cb);edges+=+(ca===1);
            }
          }
          const f=[global[j][0],global[j][1],Math.abs(dx)+Math.abs(dy),core/16,
            lost/Math.max(fill,1),near/64,far/144,disagree/Math.max(fill*4,1),
            fill/16,edges/Math.max(1,fill*4),x/12,y/12,Math.abs(dx),Math.abs(dy)];
          rows.push({key:b.key,x,y,dx,dy,f});
        }
      }
      return rows;
    });
  }
  function modelScore(t,f){
    let i=0;
    while(t.left[i]>=0)i=f[t.axis[i]]<=t.cut[i]?t.left[i]:t.right[i];
    return t.value[i];
  }
  function select(target,refs,fit,mode,key,edit={}){
    const bag=proposals(target,refs);
    const weight=edit.cohesion??.23;
    const seed=edit.layoutSeed??key;
    function jitter(i){
      let z=Math.imul(seed^(i*16807),0x7feb352d);
      z=Math.imul(z^(z>>>16),0x846ca68b);
      return ((z^(z>>>16))>>>0)/4294967296;
    }
    const near=bag[0].filter(r=>!r.dx&&!r.dy).sort((a,b)=>a.f[0]+.095*a.f[1]-b.f[0]-.095*b.f[1])[0].key;
    const full=mode==='nearest',single=mode==='local';
    let serial=0;
    for(const group of bag)for(const r of group){
      const f=r.f;
      const learned=fit.trees.reduce((a,t)=>a+modelScore(t,f),0)/fit.trees.length;
      const prior=f[0]+.095*f[1]+.12*f[2]+.65*f[4]+.45*f[5]+.18*f[7];
      const predicted=mode==='fixed'?prior:learned;
      r.score=full||!f[8]?+(r.key!==near)+f[2]:predicted+.34*f[4]+.028*f[2]+.035*jitter(++serial);
    }
    // A 2 by 2 parent chooses a view. Child clauses can disagree when their
    // contour evidence is strong enough to pay the boundary cost.
    const parents=[];
    for(let j=0;j<4;j++){
      const start=2*(j%2)+8*(j>>1),children=[start,start+1,start+4,start+5];
      const ranked=refs.map(s=>({key:s.key,cost:children.reduce((a,i)=>a+
        (bag[i][0].f[8]?Math.min(...bag[i].filter(r=>r.key===s.key).map(r=>r.score)):0),0)}));
      parents.push(ranked.sort((a,b)=>a.cost-b.cost)[0].key);
    }
    const grid=bag.map(rows=>rows.reduce((a,b)=>a.score<=b.score?a:b));
    if(!full&&!single){
      for(let pass=0;pass<4;pass++)for(let step=0;step<16;step++){
        const i=pass%2?15-step:step,x=i%4,y=i>>2;
        if(!bag[i][0].f[8])continue;
        const neighbors=[x?i-1:-1,x<3?i+1:-1,y?i-4:-1,y<3?i+4:-1].filter(j=>j>=0&&grid[j].f[8]);
        let best=Infinity;
        for(const r of bag[i]){
          let cost=r.score+weight*.43*(r.key!==parents[(x>>1)+2*(y>>1)]);
          for(const j of neighbors){
            const z=grid[j];
            cost+=weight*(z.key!==r.key?.42:.085*(Math.abs(r.dx-z.dx)+Math.abs(r.dy-z.dy)));
          }
          if(cost<best){best=cost;grid[i]=r}
        }
      }
    }
    return {parents,near,grid};
  }
  return {proposals,select};
}
if(typeof module!=='undefined')module.exports=contourRules;
