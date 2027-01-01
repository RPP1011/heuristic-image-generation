import { Part, scene, mix } from "./draw.mjs";
import { stream } from "./random.mjs";
import { COLORS } from "./plan.mjs";

const ink = "121638", ivory = "fff2ce";

// A ring is two projected half-annuli, with the sphere between them in depth.
function planet(p, center, radius, color, angle) {
  const a = new Part(p,"planet",center,radius);
  p.groups.planet.turn_deg=angle;
  const dark=mix(ink,color,.42), light=mix(ivory,color,.38);
  function rings(sign) {
    const arc = r => Array.from({length:45},(_,i)=>{
      const t = i*Math.PI/44;
      return [r*Math.cos(t),r*.235*Math.sin(t)*sign];
    });
    for (const [inside,outside,c] of [[1.22,1.28,dark],[1.31,1.63,light],[1.66,1.71,color],[1.79,1.82,ivory]]) {
      a.shape([...arc(inside),...arc(outside).reverse()],c,{to:mix(c,color,.46),grain:4});
    }
  }
  rings(-1);
  const spots={shade:[.49,.42,.72,.8,[-103,-56,-34]],glow:[-.38,-.53,.51,.58,[41,32,17]]};
  a.oval(0,0,1,1,light,{name:"globe",to:color,spots,grain:5});
  // Each latitude ends on the circular limb, even after a change of tilt.
  const latitude = v => Array.from({length:35},(_,i)=>{
    const t=i*Math.PI/34;
    return [Math.sqrt(1-v*v)*Math.cos(t),v+.17*(1-v*v)*Math.sin(t)];
  });
  for (const [v,h,c] of [[-.84,.04,light],[-.68,.15,color],[-.45,.04,color],[-.36,.12,ivory],
    [-.19,.21,color],[.12,.09,light],[.32,.22,color],[.69,.08,light]]) {
    a.shape([...latitude(v),...latitude(v+h).reverse()],c,{to:mix(c,ink,.14),spots,grain:4});
  }
  rings(1);
}

function rocket(p,spec,origin,angle,scale) {
  const a = new Part(p,"rocket",origin,scale);
  p.groups.rocket.turn_deg=angle;
  const color=COLORS[spec.resolved.color||"red"], shade=mix(ink,color,.5);
  const r=stream(spec.seed,"exhaust");
  for (const [w,h,c,tail] of [[9,170,"f34129","8d2946"],[6.6,116,"ff8e21","f4422c"],[4,74,"fffbd3","ffbc39"]]) {
    a.shape([[-w,39],[-w*.7,h*.65],[0,h+25],[w*.8,h*.60],[w,39]],c,{to:tail,grain:5});
  }
  for(let j=0;j<23;j++){
    const x=r.choice([-1,1])*r.uniform(10,36), y=r.uniform(51,162);
    a.stroke(x,y,x,y+r.uniform(2,31),r.uniform(.38,1.25),r.choice(["ffb258","f0573b","fee39c"]));
  }
  a.shape([[-8,27],[-11,42],[11,42],[8,27]],ink,{to:"426280",side:true,name:"engine"});
  for(const d of [-1,1]){
    a.shape([[d*9,4],[d*22,19],[d*26,28],[d*27,45],[d*17,35],[d*6,31]],
      color,{to:shade,grain:4,name:d===1?"starboard":"port"});
    a.stroke(d*19,18,d*24,29,1.4,"ff9855");
  }
  a.shape([[-8,34],[-14,14],[-14,-16],[-9,-36],[0,-55],[9,-36],[14,-16],[14,14],[8,34],[0,35]],
    "fff6d7",{smooth:true,side:true,to:"7791ad",grain:4,name:"hull",
      pattern:spec.resolved.rocket_striped ? a.stripes("fff6d7",10) : undefined, spots:{shine:[-5,-9,6,35,[57,51,48]]}});
  a.shape([[-9.5,-34],[-6,-43],[0,-56],[6,-43],[9.5,-34],[0,-32]],
    "ff6333",{to:shade,side:true,smooth:true,name:"nose"});
  a.shape([[-12.7,19],[0,21],[12.7,19],[10,29],[0,31],[-10,29]],color,{to:shade,side:true});
  a.stroke(-12,17,12,17,.9,ink);
  for(const [w,c] of [[8.8,"feffff"],[7.7,"31526d"],[6.8,ink],[5.9,"146792"]])
    a.oval(0,-10,w,w,c,{to:ink});
  a.shape([[-5,-10],[-3,-14],[2,-15],[-1,-12]],"82eddf",{smooth:true});
  a.shape([[0,5],[-3,25],[0,45],[3,25]],color,{smooth:true,to:shade,side:true});
}

export function space(spec) {
  const p=scene(), r=stream(spec.seed,"orbit");
  const {side,planet_color,moon_color,time,title,count}=spec.resolved;
  const hasRocket=spec.resolved.rocket;
  const at=u=>side==="right"?u:256-u;
  const sky = new Part(p,"space");
  const haze={dawn:"9e4384",night:"165574",day:"148daa",sunset:"de5b40"}[time];
  sky.rect(-1,-1,257,257,"090f30",{to:haze,grain:5,
    spots:{nebula:[at(43),157,94,68,[48,17,27]],deep:[at(246),93,62,53,[-21,-10,-26]]}});
  for(let i=0;i<165;i++) {
    const u=r.uniform(6,249),v=r.uniform(3,240);
    if (title && v<56 && u>35 && u<221) continue;
    const w = i%12 ? r.uniform(.27,.76):r.uniform(1.3,3);
    const c = r.choice([ivory,"8be5e2","fcc879"]);
    if (w<1) sky.oval(u,v,w,w,c);
    else sky.star(u,v,w,w*1.6,c);
  }
  // The lower horizon stays behind the thruster and the moons.
  const land = new Part(p,"horizon");
  for (const [v,c] of [[617,"8ee8df"],[621,"e3efcc"],[626,"266080"],[631,ink]])
    land.oval(77,v,406,406,c,{to:ink,grain:5});
  if(spec.resolved.planet) {
    const x=hasRocket?r.uniform(61,76):r.uniform(109,121);
    const y=hasRocket?r.uniform(104,119):r.uniform(129,141);
    planet(p,[at(x),y],hasRocket?r.uniform(32,39):r.uniform(55,64),COLORS[planet_color],r.uniform(14,26));
  }
  const sites=hasRocket?[[54,182,12],[136,74,7],[222,178,9]]:[[57,198,12],[211,74,8],[184,207,7]];
  for(let i=0;i<count;i++) {
    const [u,v,w]=sites[i];
    const a=new Part(p,"moon_"+(i+1),[at(u+r.uniform(-5,5)),v+r.uniform(-5,5)],w);
    const c=COLORS[moon_color];
    a.oval(0,0,1,1,mix(ivory,c,.34),{to:c,side:true,grain:5,spots:{night:[.45,.41,.65,.85,[-88,-97,-61]]}});
    for(const [x,y,d] of [[-.4,-.4,.19],[-.6,.14,.12],[-.14,.04,.25],[.1,-.59,.09]])
      a.oval(x,y,d,d,mix(c,ink,.32),{to:c});
  }
  if(hasRocket) rocket(p,spec,[at(r.uniform(162,181)),r.uniform(title?128:113,149)],
    (side==="right"?-1:1)*r.uniform(26,43),r.uniform(1.14,1.35));
  return p;
}
