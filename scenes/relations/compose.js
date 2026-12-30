function compositor(painter,rig=null,scenery=null,custom=null){
  function paper(){
    const c=document.createElement('canvas');c.width=c.height=1024;
    return c;
  }
  async function render(program){
    const canvas=paper(),ctx=canvas.getContext('2d');
    const gradient=ctx.createLinearGradient(0,0,154,1024);
    gradient.addColorStop(0,'#fcfbf1');gradient.addColorStop(.64,'#f2f1e8');gradient.addColorStop(1,'#cfd1cc');
    ctx.fillStyle=gradient;ctx.fillRect(0,0,1024,1024);
    if(scenery&&program.setting)scenery(ctx,program.setting);
    const layers=await Promise.all(program.objects.map(async (o,i)=>{
      if(rig&&o.pose)return rig(program,i);
      if(custom&&o.form)return custom(program,i);
      const {canvas,a}=await painter.object(o.label,o.key);
      const [x,y,w,h]=o.box,[l,t,bw,bh]=a.box;
      return {canvas,args:[x-l*w/bw,y-t*h/bh,1024*w/bw,1024*h/bh]};
    }));
    const ids=program.objects.map((o,i)=>i).sort((a,b)=>program.objects[a].depth-program.objects[b].depth);
    const bottom=Math.max(...program.objects.map(o=>o.box[1]+o.box[3]));
    for(const o of program.objects){
      const [x,y,w,h]=o.box;
      if(y+h<bottom-80)continue;
      ctx.save();ctx.translate(x+w/2,y+h*1.015);ctx.scale(w*.60,o.pose?14:h*.074+12);
      const grad=ctx.createRadialGradient(0,0,0,0,0,1);
      grad.addColorStop(0,'rgba(22,36,40,.32)');grad.addColorStop(1,'rgba(22,36,40,0)');
      ctx.fillStyle=grad;ctx.fillRect(-1,-1,2,2);ctx.restore();
    }
    function paint(i){ctx.drawImage(layers[i].canvas,...layers[i].args)}
    for(const i of ids)if(layers[i].back)ctx.drawImage(layers[i].back,0,0);
    for(const i of ids){
      paint(i);
      if(program.method==='flat')continue;
      // Partial occlusion by the front lip of a container.
      for(const e of program.links)if(e.r==='inside'&&e.s===i){
        const [x,y,w,h]=program.objects[e.t].box;
        ctx.save();ctx.beginPath();ctx.rect(x-.12*w,y+.62*h,1.24*w,h*.55);
        ctx.clip();paint(e.t);ctx.restore();
      }
    }
    for(const i of ids)if(layers[i].front)ctx.drawImage(layers[i].front,0,0);
    return canvas;
  }
  return render;
}
