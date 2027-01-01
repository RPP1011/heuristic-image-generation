import { Part, mix } from "../draw.mjs";
import { stream } from "../random.mjs";
import { glint } from "./atmosphere.mjs";

const palettes = {
  dawn:   "ffe1ad 218899 102b57 7fe3cf f8b570 b93867",
  day:    "95efd8 038fa7 072456 73f0d9 ffc770 df4051",
  sunset: "ffd297 287b90 292052 9ae1cc ff985c ce2d69",
  night:  "20436e 0b4a70 080f32 60e6ea 7bebe0 7251be",
};

function currents(p, spec, c) {
  const r = stream(spec.seed, "currents");
  const a = new Part(p, "lagoon");
  const y = 112;
  const sun = r.uniform(80,175);
  // Match the two ends of each light shaft with the depth of the water.
  for (const [top, end, near, far] of [[-4,y,c.surface,c.mid], [y,261,c.mid,c.deep]]) {
    a.rect(-4,top,260,end,near,{to:far, grain:4});
    for (const [offset,w,angle,amount] of [
      [-65,15,-0.48,0.08], [-36,24,-0.26,0.12], [-10,3,-0.2,0.1],
      [1,18,-0.14,0.19], [27,9,0.08,0.13], [71,15,0.24,0.09],
    ]) {
      const x = v => sun + offset + v*angle;
      const edge = v => x(v)+w*(1+v/148);
      const topColor = mix(near,c.glow,amount*(1-top/264));
      const endColor = mix(far,c.glow,amount*(1-end/264));
      a.shape([[x(top),top],[edge(top),top],[edge(end),end],[x(end),end]],topColor,
        {to:endColor, grain:3.5});
    }
  }
  for (let i = 0; i < 54; i++) {
    const v = r.uniform(3, spec.resolved.title ? 18 : 30);
    glint(a,r.uniform(0,256),v,r.uniform(4,24),r.uniform(0.4,2.7),
      mix(c.surface, r.choice([c.glow,c.mid,"fff5cf"]), r.uniform(0.12,0.57)));
  }
  for (let i = 0; i < 84; i++) {
    const s = r.uniform(0.13,0.54);
    a.oval(r.uniform(4,252),r.uniform(spec.resolved.title ? 60 : 20,193),s,s,
      mix(c.glow,c.mid,r.random()));
  }
}

function fish(p, spec, index, position, color) {
  // Local x runs from the caudal fin at -46 to the snout at 38.
  const [x,y,scale] = position;
  const r = stream(spec.seed,"swimmer_"+index);
  const mirror = spec.resolved.side === "right";
  const origin = [mirror ? x : 256-x, y];
  const a = new Part(p,"fish_"+index,origin,scale,mirror);
  p.groups[a.name].turn_deg = r.uniform(-13,12);
  const ink = "101d38", cream = "fff5cc";
  const bright = mix(color,"ffefcb",0.21), shade = mix(color,"56163b",0.45);
  const tang = index % 3 === 2;
  // Soft fins behind the tapered body, with a continuous dark edge.
  const fin = (key, u, v, pts, scale) => {
    const rim = pts.map(([x,y]) => [u+(x-u)*scale,v+(y-v)*scale]);
    a.shape(pts, ink, { smooth:true, name:key });
    a.shape(rim, bright, { smooth:true, to:shade, grain:3 });
  };
  if (tang) {
    fin("tail",-27,0,[[-25,-1],[-47,-16],[-43,-1],[-47,15],[-25,3]],0.82);
    fin("dorsal",0,-8,[[-28,-3],[-19,-9],[-14,-15],[-22,-32],
      [-3,-24],[10,-19],[23,-11],[8,3]],0.89);
  } else {
    fin("tail",-27,0,[[-25,-2],[-35,-8],[-45,-10],[-49,0],[-45,11],[-34,9],[-25,4]],0.84);
    for (const v of [-6,-3,0,3,6]) a.stroke(-31,1,-44,v,0.52,shade);
    fin("dorsal",0,-10,[[-24,-5],[-20,-14],[-13,-17],[-8,-23],
    [3,-25],[14,-21],[21,-11]],0.88);
  }
  for (let u = -8; u <= 11; u+=3) a.stroke(u-3,-21,u,-15,0.4,shade);
  fin("anal",-9,11,[[-24,4],[-20,15],[-9,21],[1,14],[7,11]],0.84);
  fin("pelvic",8,12,[[0,14],[5,24],[14,19],[15,12]],0.86);
  const profile = [[-31,-3],[-24,-6],[-12,-14],[3,-17],[17,-15],[28,-10],
    [37,-2],[38,1],[34,2.4],[36,3.4],[26,11],[14,15],[1,17],[-12,14],[-25,6],[-31,4]];
  a.shape(profile,ink,{smooth:true,name:"outline"});
  a.shape(profile.map(([x,y])=>[x*0.974, y*0.94]),bright,
    {to:shade, smooth:true, grain:3.4, name:"body",
      pattern:spec.resolved.fish_striped ? a.stripes(color,13,76,.15) : undefined, spots:{flank:[4,-6,18,8,[14,8,-4]]}});
  // Curved bands run gill to belly in the same body coordinates.
  const bands = tang ? [[-18,9,2,-3],[-8,14,1.4,-4],[4,16,1.4,-5],[23,11.5,3.7,3]]
    : [[-23,6.2,2.5,-1],[-6,15,6,-4],[16,14.8,4.9,3]];
  if (!spec.resolved.fish_striped) for (const [i,[u,h,w,bend]] of bands.entries()) {
    const band = (k,t) => [
      [u-w*k,-h*t], [u+w*k,-h*t], [u+w*k+bend,0], [u+w*k*0.84,h*t],
      [u-w*k*0.86,h*t], [u-w*k+bend,1],
    ];
    a.shape(band(1,0.95),ink,{smooth:true});
    if (!tang) a.shape(band(0.65,0.84),cream,{to:"9fd4d0", smooth:true, name:"stripe_"+(i+1)});
  }
  fin("pectoral",5,5,[[10,2],[8,7],[1,12],[-5,10],[-6,4],[2,1]],0.81);
  for (let j = 0; j < 3; j++) a.stroke(7,4,-3,5+2*j,0.45,shade);
  for (const [u,v,w] of [[2,-10,2],[7,-8,1.2],[4,-6,1],[-16,-7,1.2],[-18,-4,0.8]]) {
    a.oval(u,v,w,0.6,mix(cream,bright,0.42));
  }
  a.oval(26,-3,4.05,4.05,ink,{name:"eye"});
  a.oval(26,-3,3.24,3.24,"ffd262");
  a.oval(26.6,-3,2.58,2.58,ink);
  a.oval(27.7,-4.2,0.85,0.85,"fffef0");
  a.shape([[36,2.4],[28,3.1],[26.8,2.3],[28.2,4.2],[35.6,3.5]],ink);
}

function sponge(a, x, y, w, h, c, dir) {
  const dx = h*dir;
  a.shape([[x-w*0.66,y],[x+dx-w,y-h],[x+dx+w,y-h],[x+w*0.74,y]],c.gold,
    {to:c.coral,side:true,grain:4});
  a.oval(x+dx,y-h,w*1.04,w*0.46,"ffdead");
  a.oval(x+dx,y-h,w*0.72,w*0.29,mix(c.coral,c.deep,0.65));
  for (let j=1; j<6; j++) {
    const t = j/7;
    a.oval(x+t*dx-w*0.32,y-t*h,w*0.12,w*0.19,mix(c.coral,c.deep,0.22));
  }
}

function coral(a, r, x, y, length, angle, width, depth, color, end) {
  const u = x+length*Math.sin(angle), v = y-length*Math.cos(angle);
  a.stroke(x,y,u,v,width,color,{to:mix(color,end,0.22)});
  const tip = depth === 0 ? end : color;
  a.oval(u,v,width*0.54,width*0.54,tip);
  if (!depth) return;
  for (const side of [-1,1]) {
    const heading = angle*0.66 + side*r.uniform(0.32,0.92);
    coral(a,r,u,v,length*r.uniform(0.59,0.84),heading,width*0.72,depth-1,color,end);
  }
}

function grass(a, r, x, y, height, c, count) {
  for (let i=0; i<count; i++) {
    const h = height*r.uniform(0.56,1.28);
    const lean = (i/(count-1)-0.5)*0.92*h;
    const bend = r.uniform(-0.24,0.24)*h;
    const w = r.uniform(0.046,0.13)*h;
    a.shape([[x,y], [x+0.54*lean+bend-w,y-h*0.42], [x+lean-w,y-h*0.8],
      [x+lean*1.15,y-h], [x+lean+w*0.3,y-h*0.76], [x+0.54*lean+bend+w,y-h*0.38]],
      mix(c.glow,c.mid,r.uniform(0.05,0.86)), { to:c.deep, smooth:true, grain:3 });
  }
}

function garden(p, spec, c) {
  const r = stream(spec.seed,"garden");
  const sand = new Part(p,"sand");
  sand.shape([[-4,215],[60,197],[116,211],[162,205],[212,191],[260,202],[260,261],[-4,261]],
    mix(c.glow,c.mid,0.51), {to:c.deep, grain:6});
  for (let j=0; j<30; j++) {
    glint(sand,r.uniform(20,236),r.uniform(213,254),r.uniform(2,15),r.uniform(0.4,1.4),
      mix(c.glow,c.deep,r.uniform(0.44,0.91)));
  }
  for (const d of [0,1]) {
    const a = new Part(p,"reef_"+(d+1),[256*d,0],1,!!d);
    const h = r.uniform(170,185);
    grass(a,r,23,h+16,r.uniform(29,56),c,7);
    coral(a,r,43,h+25,16,0.32,4,3,mix(c.deep,c.mid,0.35),c.mid);
    for (let j=0; j<7; j++) {
      const x=r.uniform(0,86);
      a.oval(x,h+17+x*0.39, r.uniform(12,35),r.uniform(18,26),mix(c.mid,c.deep,0.42),
        {to:c.deep, grain:5});
    }
    const startX = 32+25*d;
    coral(a,r,startX,233,20,0.19,7.5,4,c.coral,mix(c.gold,"ffe5d2",0.48));
    const tubes = d ? 20 : 69;
    for (let j=0; j<4; j++) {
      sponge(a,tubes+7*j,240,4+j%2,r.uniform(31,51),c,(j-1.5)*0.11);
    }
    grass(a,r,d ? 92 : 17,244,36,c,8);
    const ink = mix(c.deep,"060e30",0.68);
    a.shape([[-7,214],[13,208],[36,219],[56,222],[74,231],[102,237],[123,258],[-3,260]],
      mix(c.mid,c.deep,0.68), {to:ink,grain:5});
    for(let i=0;i<8;i++) {
      const x=14+i*11, y=222+x*0.27;
      a.oval(x,y,12,10, mix(c.mid,c.deep,r.uniform(0.6,0.85)),{to:ink,grain:3});
    }
    grass(a,r,d ? 33 : 57,251,24,c,8);
    coral(a,r,d ? 8 : 84,257,13,0.27,5,3,d ? c.coral : c.gold,c.gold);
    a.shape([[-4,228],[35,242],[66,243],[115,256],[124,261],[-4,261]],ink);
  }
}

export function reef(p, spec, color) {
  const { count,time,title } = spec.resolved;
  const [surface,mid,deep,glow,gold,coral] = palettes[time].split(" ");
  const c = { surface,mid,deep,glow,gold,coral };
  currents(p,spec,c);
  garden(p,spec,c);
  const star = new Part(p,"starfish",[128,230],1);
  const points = Array.from({length:10},(_,i) => {
    const distance = i%2 === 0 ? 11 : 3.8;
    return [distance*Math.sin(i*Math.PI/5+0.38), -0.65*distance*Math.cos(i*Math.PI/5+0.38)];
  });
  star.shape(points.map(([x,y]) => [x+0.6,y+1.3]),mix(deep,mid,0.4),{smooth:true});
  star.shape(points,gold,{to:coral,smooth:true,grain:4});
  for (let i=0; i<10; i+=2) {
    const [x,y] = points[i];
    for (const k of [0.23,0.47,0.7]) star.oval(x*k,y*k,0.6,0.48,"ffe5c1");
  }
  const r = stream(spec.seed,"school");
  const occupied = [];
  const shift = title ? 12 : 0;
  const large = count === 1;
  const leader = large
    ? [r.uniform(144,164), r.uniform(95+shift,126+shift), 1.5]
    : [164,108+shift,1.13];
  const slots = [
    leader, [71,135+shift*0.6,0.79],
    [99,69+shift,0.62],[147,167+shift*0.32,0.56],[42,82+shift,0.46],
    [187,title ? 78 : 53,0.47],[98,179+shift*0.21,0.35],[222,165,0.33],
  ];
  for (const [i,[x,y,s]] of slots.slice(0,count).entries()) {
    const position = [x+r.uniform(-6,6), y+r.uniform(-6,6),s*r.uniform(0.93,1.07)];
    fish(p,spec,i+1,position,color ?? ["f65c15","ffca17","ef4c25","ff912b","ffe052"][i%5]);
    occupied.push([spec.resolved.side === "right" ? position[0] : 256-position[0],position[1],position[2]]);
  }
  const bubbles = new Part(p,"bubbles");
  for (const [x,y,n] of [[32,134,8],[219,114,6],[119,197,5]]) {
    for (let i=0; i<n; i++) {
      const u = x+r.uniform(-7,7), v = y-i*9;
      const w = r.uniform(0.6,2.36);
      if (occupied.some(([u0,v0,s])=>Math.abs(u-u0)<54*s+2.5 && Math.abs(v-v0)<33*s+2.5)) continue;
      bubbles.oval(u,v,w,w,mix(c.glow,"fff9cc",0.35));
      bubbles.oval(u,v+0.12*w,w*0.80,w*0.80,mix(c.mid,c.glow,0.14));
      bubbles.oval(u-0.34*w,v-0.48*w,w*0.24,w*0.18,"fffbea");
    }
  }
}
