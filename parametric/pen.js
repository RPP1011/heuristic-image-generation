// Continuous composition with the same convention as program.Pen.
const slots=[];
data.model.ops.forEach((op,j)=>{
  for(const [tail,max] of op.branches)
    for(let n=1;n<=max;n++)slots.push([j,tail,n]);
});
function run(p,x=0,y=0,angle=0,scale=1,depth=0,role='stamp'){
  if(depth>32)throw Error('Nesting too deep');
  if(typeof p==='number'){
    if(p<8)p=[[0,0,2*p+1.5]];
    else{
      const [op,tail,count]=slots[p-8];
      p={op,tail,count};
    }
  }
  const move=(u,v)=>[x+scale*(u*Math.cos(angle)-v*Math.sin(angle)),y+scale*(u*Math.sin(angle)+v*Math.cos(angle))];
  if(Array.isArray(p))return p.map(([u,v,r])=>[...move(u,v),scale*r,role]);
  const op=data.model.ops[p.op],step=op.step.slice(),out=[];
  for(const [k,w] of (p.axes||[]).entries())
    for(let i=0;i<2;i++)step[i]+=w*op.modes[k][i];
  for(let n=0;n<(p.count??1);n++){
    out.push(...run(p.head??op.head,x,y,angle,scale,depth+1,role));
    [x,y]=move(...step);
    angle+=(p.turn??0)*Math.PI/180;
    scale*=p.taper??1;
  }
  out.push(...run(p.tail??op.branches[0][0],x,y,angle,scale,depth+1,'tip'));
  return out;
}
