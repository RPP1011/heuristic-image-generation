// The same pottery, flowers and fruit can occupy the table independently.
// Origins are support points. Each vase carries its stems and flower heads.
import { Part, mix, scene } from "./draw.mjs";
import { stream } from "./random.mjs";
import { COLORS } from "./plan.mjs";

const cream = "fff1c9", ink = "162f43";
const palettes = {
  day:    ["6bbab4", "ffe6ac", "ffc872", "c95835", "7d3833"],
  dawn:   ["77a8ac", "ffdeac", "ffb26e", "cc5340", "743237"],
  sunset: ["bf665f", "ffc473", "ed9357", "a74342", "532838"],
  night:  ["1b3153", "476585", "887291", "46324c", "261f35"],
};

function room(p, spec) {
  const [wall, light, top, edge] = palettes[spec.resolved.time];
  const r = stream(spec.seed, "window");
  const a = new Part(p, "window_light");
  a.rect(-2,-2,258,259,wall,{ to:mix(wall,ink,.39), grain:6 });
  const origin = r.uniform(-34,12), slope = r.uniform(.30,.52);
  // Project the panes through the same sheared coordinate system.
  for (const [x,w] of [[origin,84],[origin+91,119]]) {
    for (const [y,h] of [[-60,94],[41,114]]) {
      const point = (u,v) => [x+u+(y+v)*slope, y+v-(x+u)*.08+44];
      a.shape([point(0,0),point(w,0),point(w,h),point(0,h)],mix(light,wall,.06),
        { to:mix(light,wall,.29), grain:5 });
    }
  }
  const b = new Part(p,"table");
  b.rect(-4,154,260,260,top,{to:edge,grain:6});
  for (let i=0;i<43;i++) {
    const x = r.uniform(-48,242), y = r.uniform(155,252);
    b.stroke(x,y,x+r.uniform(7,90),y,r.uniform(.15,.78),
      mix(mix(top,edge,(y-154)/106),r.choice([cream,ink]),.22));
  }
  // A woven runner in perspective.
  const stripe = (u,v,color) => b.shape([[u,154],[v,154],[1.36*v-86,260],[1.36*u-86,260]],color,{grain:5});
  stripe(42,118,mix(cream,top,.26));
  for (const x of [46,49,109,112]) stripe(x,x+1.3,edge);
  for (let i=0;i<21;i++) {
    const y = 156+i*4.7, t = (y-154)/106;
    b.stroke(42-71*t,y,118-44*t,y,.4,mix(cream,edge,.28));
  }
}

function blossom(p, a, i, x, y, radius, color, r) {
  const b = new Part(p,"flower_"+(i+1),a.pt(x,y),a.scale*radius,false,a.name);
  const n = r.randint(9,13), offset = r.random(), height = r.uniform(.77,1);
  for (let j=0;j<n;j++) {
    const angle = j*2*Math.PI/n+offset, length = r.uniform(.88,1.07);
    const pt = (v,w) => [length*v*Math.cos(angle)-w*Math.sin(angle),
      height*(length*v*Math.sin(angle)+w*Math.cos(angle))];
    b.shape([pt(.12,0),pt(.6,-.18),pt(.96,-.13),pt(1,0),pt(.9,.14),pt(.56,.19)],
      mix(color,"ee8550",.08),{smooth:true,to:mix(color,"a84733",.21),grain:3});
    b.stroke(...pt(.26,0),...pt(.72,0),.024,mix(color,"c34735",.30));
  }
  b.oval(0,0,.34,.33*height,"feac26",{to:"953615",grain:7,name:"heart"});
  for (let k=0;k<12;k++) {
    const u = k*2.4, d = Math.sqrt(k)*.072;
    b.oval(d*Math.cos(u),height*d*Math.sin(u),.047,.043,k%3?"ffcb3b":"822a1f");
  }
}

function bouquet(p, spec, x, y, scale) {
  const {flowers, flower_color, vase_color, time} = spec.resolved;
  const a = new Part(p,"vase",[x,y],scale);
  const base = COLORS[vase_color], shade = mix(base,ink,.62), rim = mix(base,cream,.51);
  const r = stream(spec.seed,"bouquet");
  a.oval(24,0,51,8,palettes[time][4],{name:"shadow"});
  a.oval(0,-70,17,4,shade);
  const heads = [];
  for (let i=0;i<flowers;i++) {
    const u = flowers===1 ? 0 : (2*i/(flowers-1)-1);
    const dx = u*(flowers<=3?32:46)+r.uniform(-3,3);
    const dy = -125 + (i%2 ? 24 : 0) + Math.abs(u)*13 + r.uniform(-4,4);
    const root = 8*u;
    a.stroke(root,-68,dx,dy,2,"27573e");
    a.stroke(root-.65,-68,dx-.65,dy,.55,"83ae53");
    heads.push([dx,dy,(flowers>5?13:flowers>3?16:20)*r.uniform(.9,1.07)]);
  }
  if (flowers) for (const dir of [-1,1]) {
    for (const [h,w,q] of [[-71,53,16],[-75,37,30],[-72,18,41],[-69,36,6]]) {
      const u = dir*w;
      a.shape([[dir*4,h],[u*.44,h-q*.72-5],[u,h-q],[u*.7,h-q*.43+5]],
        "19433e",{smooth:true,to:"478556",side:true,grain:4});
      a.shape([[dir*4,h],[u*.44,h-q*.72-5],[u,h-q]],"87a743",{to:"1e7047"});
    }
  }
  heads.forEach(([u,v,d],i)=>blossom(p,a,i,u,v,d,COLORS[flower_color],r));
  const line = [[-17,-70],[-14,-60],[-17,-51],[-31,-38],[-31,-18],[-21,-2],[-14,1]];
  a.shape([...line,[0,2],...line.slice().reverse().map(([u,v])=>[-u,v]),[0,-67]],
    mix(base,cream,.23),{name:"glaze",
      pattern:spec.resolved.vase_striped ? a.stripes(base,10,0,.12) : undefined, smooth:true,side:true,to:shade,grain:5,
      spots:{bounce:[-13,-34,12,19,[21,36,36]],edge:[31,-27,4,18,[25,22,21]]}});
  for (const v of [-67,-63,-52]) a.shape([[-15,v-1],[0,v+1],[15,v-1],[15,v+.7],[0,v+3],[-15,v+.7]],rim);
  if (!spec.resolved.vase_striped) for (let i=-4;i<=4;i++) {
    const t = i/4, u = t*25;
    a.shape([[u*.59,-47-2*t*t],[u*1.16,-34],[u*1.09,-18],[u*.68,-5],[u*.9,-20],[u*.98,-33]],
      mix(rim,base,(t+1)*.33),{smooth:true,to:base,grain:3});
  }
  a.oval(-22,-39,3.7,2,cream);
  a.oval(-25,-34,1.3,1.5,cream);
}

function mug(p, spec, i, x, y, scale) {
  const a = new Part(p,"mug_"+(i+1),[x,y],scale,x<128);
  const base = COLORS[spec.resolved.mug_color], dark = mix(base,"36233c",.62);
  const r = stream(spec.seed,"steam"+i);
  a.oval(12*a.dir,0,53,9,palettes[spec.resolved.time][4],{name:"shadow"});
  a.oval(0,-4,42,12,"916853",{to:"ead0a9"});
  a.oval(0,-6,42,11,cream,{to:"f3cf9b",grain:3});
  a.oval(0,-6,34,8,"b37a56",{to:"e1c38c"});
  a.shape([[22,-42],[39,-43],[45,-37],[44,-25],[30,-14],[20,-13],
    [22,-19],[33,-24],[39,-33],[36,-37],[22,-35]],base,{smooth:true,to:dark,name:"handle"});
  a.oval(0,-9,19,5,dark);
  a.shape([[-27,-44],[-26,-26],[-20,-12],[0,-8],[20,-12],[26,-26],[27,-44],[0,-47]],
    mix(base,cream,.21),{to:dark,side:true,smooth:true,name:"enamel",grain:4,
      pattern:spec.resolved.mug_striped ? a.stripes(base,8) : undefined,
      spots:{shine:[-12,-31,10,20,[38,29,16]]}});
  a.shape([[-23,-38],[-19,-37],[-17,-19],[-20,-21]],mix(cream,base,.32),{smooth:true});
  a.oval(0,-44,27,7,cream,{name:"rim"});
  a.oval(0,-44,24.6,5.8,"aa714c");
  a.oval(0,-43,24,4.9,"492231",{to:"803d1b",grain:5,name:"coffee"});
  a.oval(-11,-44,7,.65,"dda665");
  for (let j=0;j<3;j++) {
    const u = 10*(j-1), h = r.uniform(20,42), d = r.uniform(4,8);
    const wave = Array.from({length:14},(_,k)=>{
      const t = k/13;
      return [u+d*Math.sin(6*t+j)-7*t,-50-h*t];
    });
    a.shape([...wave,...wave.map(([x,y],k)=>[x+2*Math.sin(k*Math.PI/13),y]).reverse()],
      "fff4cc",{to:"fffbe6"});
  }
}

function apple(p, spec, i, x, y, scale) {
  const a = new Part(p,"apple_"+(i+1),[x,y],scale);
  const base = COLORS[spec.resolved.apple_color], dark = mix(base,"42172d",.62);
  a.oval(11,-1,28,5,palettes[spec.resolved.time][4],{name:"shadow"});
  a.shape([[0,-33],[-11,-35],[-19,-27],[-17,-12],[-9,-1],[0,-2],[9,-1],[18,-13],[19,-28],[11,-35]],
    mix(base,"ffbd36",.23),{to:dark,side:true,smooth:true,grain:5,name:"skin",
      pattern:spec.resolved.apple_striped ? a.stripes(base,6,79,.14) : undefined,
      spots:{blush:[-7,-25,8,10,[43,26,14]],foot:[0,0,19,8,[-42,-30,-17]]}});
  a.oval(-11,-27,3,2,"ffe19a");
  a.oval(0,-31,5,1.5,dark);
  const d = i%2?1:-1;
  a.stroke(0,-31,3*d,-44,2.2,"493622");
  a.shape([[2*d,-38],[-6*d,-47],[-18*d,-46],[-9*d,-38]],"437541",{smooth:true,to:"1b4d3d"});
  a.stroke(2*d,-38,-13*d,-45,.68,"96ad53");
}

export function table(spec) {
  const p = scene(), r = stream(spec.seed,"tabletop");
  const {vase,mugs,apples,side,title,flowers} = spec.resolved;
  const at = u => side==="left"?u:256-u;
  room(p,spec);
  if (vase) {
    const scale = flowers ? (title? .93:1.13) : (mugs?1.42:1.78);
    bouquet(p,spec,at((mugs?78:apples?93:119)+r.uniform(-7,7)),r.uniform(192,200),scale);
  }
  for (let i=0;i<mugs;i++) {
    const x = vase ? (mugs===1 ? 177 : 136+68*i) : (mugs===1 ? 104 : 70+113*i);
    const scale = vase ? (mugs===1 ? 1.16 : .78) : (mugs===1 ? 1.9 : 1.3);
    mug(p,spec,i,at(x+r.uniform(-4,4)),r.uniform(191,200)-i*13,scale);
  }
  for (let i=0;i<apples;i++) {
    const solo = !vase && !mugs;
    const size = solo ? (apples===1 ? 2.8 : 1.72) : 1.02;
    const x = solo ? 115+(i-(apples-1)/2)*58
      : (vase&&mugs?114:vase?181:169) + (i-(apples-1)/2)*38;
    apple(p,spec,i,at(x+r.uniform(-2,2)),(solo?202:222)+(i%2?9:0)+r.uniform(-4,4),size);
  }
  return p;
}
