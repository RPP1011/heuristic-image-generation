import { Part, mix } from "../draw.mjs";
import { stream } from "../random.mjs";
import { atmosphere, glint } from "./atmosphere.mjs";

// Snow breaks along the ridge and collects in narrow gullies. Each peak
// carries its own connected shadow face, snow cap and loose rock.
function peak(p, name, x, y, size, mirror, c, distant) {
  const a = new Part(p, name, [x, y], size, mirror);
  const fog = distant ? 0.48 : 0.08;
  const shade = mix(c.ink, c.middle, 0.37 + fog);
  const rock = mix(shade, c.cloud, 0.44);
  const snow = mix(c.night ? "9bdef0" : "fff9dd", c.cloud, 0.26 + fog);
  const ice = mix(shade, snow, 0.48);
  const lit = [[-94, 92], [-72, 63], [-56, 51], [-49, 40], [-41, 39], [-29, 21],
    [-25, 23], [-17, 16], [-13, 15], [-7, 7], [0, 0]];
  const dark = [[0, 0], [6, 3], [11, 15], [14, 16], [18, 25], [28, 35], [32, 33],
    [40, 42], [47, 53], [56, 58], [77, 87]];
  const spine = [[28, 87], [14, 66], [16, 61], [10, 46], [4, 41], [5, 35], [0, 26],
    [2, 24], [-2, 13], [1, 8], [0, 0]];
  a.shape([...lit, ...dark.slice(1), [123, 135], [-138, 135]], rock,
    { to: mix(shade, c.haze, 0.44), grain: 5, name: "rock" });
  a.shape([...dark, [123, 135], [52, 135], ...spine], shade,
    { to: mix(shade, c.middle, 0.56), grain: 5, name: "shadow" });
  a.shape([...lit.slice(2), ...spine.slice(-8).reverse(), [1, 37], [-6, 30], [-3, 40],
    [-8, 38], [-17, 61], [-13, 36], [-21, 43], [-13, 25], [-21, 30], [-34, 48],
    [-29, 31], [-46, 51], [-41, 44]], snow, { to: mix(snow, rock, 0.26), grain: 3, name: "summit" });
  a.shape([...dark.slice(0, 8), [23, 31], [16, 26], [23, 39], [19, 35], [26, 51],
    [14, 36], [8, 19], [9, 31], [2, 21], [-2, 13], [1, 8]], ice, { to: shade, grain: 4 });
  for (const [u,v,w,h] of [[-8,14,4,7], [-27,27,7,5], [-46,55,5,7], [-16,33,3,3], [-5,42,4,11]]) {
    a.shape([[u,v], [u-w, v+h], [u-0.27*w, v+h*0.56]], shade);
  }
  for (const [u,v,w,h] of [[-21,45,-24,26], [-48,53,-18,11], [-11,49,-4,20],
    [28,40,13,26], [34,39,19,20], [7,45,15,30], [-3,33,-7,36]]) {
    a.shape([[u,v], [u+0.3*w+2,v+h*0.52], [u+w,v+h], [u+w*0.56,v+h*0.43]],
      u < 0 ? snow : ice, { to: shade });
  }
}

function fir(a, x, y, h, color, snow) {
  const w = h * 0.21;
  const side = d => {
    const points = [];
    for (let i = 1; i <= 5; i++) {
      const u = w * d * (0.18 + i*0.17), v = y - h * (0.79 - i*0.15);
      points.push([x+u, v], [x+u*0.34, v-h*0.084]);
    }
    return points;
  };
  a.shape([[x,y-h], ...side(1), [x+0.07*w,y], [x-0.07*w,y], ...side(-1).reverse()], color);
  if (snow) {
    for (let i = 0; i < 4; i++) {
      const u = w * (0.35 + i*0.17), v = y - h * (0.64 - i*0.15);
      a.shape([[x-u,v], [x,v-h*0.22], [x-u*0.34,v-h*0.04]], snow);
    }
  }
}

function valley(p, spec, deck, c) {
  const a = new Part(p, "valley");
  const r = stream(spec.seed, "valley");
  const water = c.night ? "176985" : "45b9b6";
  a.rect(-3, deck-8, 260, 260, mix(water, c.haze, 0.55), { to: water, grain: 5, name: "river" });
  for (let i = 0; i < 46; i++) {
    glint(a, r.uniform(24,232), r.uniform(deck,247), r.uniform(3,18), r.uniform(0.3,1.4),
      mix(water, r.choice([c.ink, c.disk]), r.uniform(0.2,0.7)));
  }
  for (let z = 0; z < 3; z++) {
    const bank = new Part(p, "slope_" + z, [z === 1 ? 256 : 0, deck], 1, z === 1);
    const u = 202 - 46*z + r.uniform(-10,10), y = 16 + 16*z;
    const top = -55 + 19*z;
    const tone = mix(c.ink, c.night ? "327f94" : "45958b", 0.87 - 0.27*z);
    const ridge = Array.from({length: 24}, (_, i) => {
      const s = i / 23;
      return [-4 + (u+4)*s, top + (y-top)*s + r.uniform(-4,0)];
    });
    bank.shape([...ridge, [u+6,y], [-5,y]], tone, { to: mix(tone,c.haze,0.28), grain: 4 });
    for (const [x,v] of ridge) fir(bank, x, v+3, r.uniform(5,12)+z*2, tone);
    glint(bank, u-45, y+0.3, 55, 1, c.cloud);
  }
}

function bridge(p, deck, c, seed) {
  const a = new Part(p, "viaduct", [128, deck]);
  const stone = c.night ? "536584" : "e0ac7c";
  const shadow = c.night ? "24304c" : "85484c";
  const rng = stream(seed, "masonry");
  const arch = (x, radius) => Array.from({length: 25}, (_,i) => {
    const t = Math.PI*i/24;
    return [x-radius*Math.cos(t), 27-radius*Math.sin(t)];
  });
  for (let x = -100; x <= 100; x += 50) {
    // Thin inner face and a keystone rim follow the same rising curve.
    const curve = arch(x,19.8);
    a.shape([[x-24,96], [x-22,27], ...arch(x,18.7), [x+17,96], [x+26,96],
      [x+26,1], [x-26,1]], c.ink, { name: "soffit_" + (x+100)/50 });
    a.shape([[x-25,1], [x-25,105], [x-17,105], ...curve, [x+17,105], [x+25,105], [x+25,1]],
      stone, { to: shadow, grain: 6 });
    a.shape([...arch(x,22), ...curve.reverse()], mix(stone, c.disk, 0.44),
      { to: mix(shadow,stone,0.45), grain: 4 });
    a.shape([[x-25,5], [x-22,35], [x-21,107], [x-25,107]], shadow, { to: c.ink });
    a.rect(x-2, 5.5, x+2, 8, mix(stone,c.disk,0.6));
    for (let i = 0; i < 10; i++) {
      const u = x + 25 + rng.uniform(-3.5, 2), v = rng.uniform(10,78);
      a.rect(u,v,u+rng.uniform(1,2.5),v+1.4,mix(stone,shadow,rng.uniform(0.2,0.9)));
    }
  }
  a.rect(-134, -1, 134, 4.3, c.ink, { to: shadow, name: "track" });
  a.rect(-134, 2, 134, 3.1, stone);
  for (let x = -126; x < 128; x += 6) a.rect(x, -3.8, x+0.46, -0.7, c.ink);
  a.rect(-134, -4.1, 134, -3.68, c.ink);
}

function train(p, spec, deck, c, paint) {
  const { side, count } = spec.resolved;
  const mirror = side === "left";
  const scale = Math.min(1.24, 180/(32 + count*31));
  const front = (count === 1 ? 200 : 215) + stream(spec.seed, "engine").randint(-7,8);
  const origin = [mirror ? 256-front : front, deck-1];
  const train = new Part(p, "train", origin);
  const a = new Part(p, "locomotive", origin, scale, mirror, train.name);
  const light = c.night ? "ffd380" : "ffedbd", ink = "111f35";
  const rim = mix(paint,light,0.34), dark = mix(paint,ink,0.46);
  const r = stream(spec.seed, "steam");
  const plume = new Part(p, "steam", a.pt(-9,-20), scale, mirror, "locomotive");
  plume.shape([[-1,-1],[-1,-2.7],[-4,-4.8],[-3.1,-6.6],[0.56,-4.5],[1,-1]],
    c.night ? "77a5c0" : "fff4d8", {smooth:true, grain:3});
  let y = -2;
  for (let j = 0; j < 18; j++) {
    const u = -j*4 + r.uniform(-1.5,1), t = Math.min(1, j/17);
    y -= 1.8 - t*1.8;
    const w = 1.4 + Math.sin(t * Math.PI) * 3.6 + t * 1.7;
    plume.oval(u, y+r.uniform(-1.1,1.1), w*(1.6+t), w*r.uniform(0.73,1.24),
      mix(c.night ? "77a5c0" : "fff4d8", c.cloud, t*0.85), { grain: 3 });
  }
  function wheel(part,x,r) {
    part.oval(x,-r,r,r,ink);
    part.oval(x,-r,r*0.71,r*0.71,dark);
    part.oval(x,-r,0.67,0.67,light);
  }
  for (let i = 1; i <= count; i++) {
    const b = new Part(p, "carriage_"+i, a.pt(-34-(i-1)*31,0), scale, mirror, train.name);
    b.rect(-31,-4,2,-2.3,ink);
    for (const x of [-25,-21,-8,-4]) wheel(b,x,2.1);
    b.rect(-29,-14.5,0,-3.7,paint,{ to: dark, grain: 3, name: "body" });
    b.rect(-29,-13.6,0,-7.6,light);
    b.rect(-29,-6.6,0,-6.05,rim);
    b.shape([[-30,-14],[-28,-16],[-1,-16],[1,-14]],ink);
    for (let j=0; j<6; j++) {
      const u = -27+j*4.28;
      b.rect(u,-12.9,u+3.2,-8.5,ink, { to: c.night ? "ef9f5a" : "5f95a7" });
      b.rect(u+0.23,-12.6,u+0.8,-8.9,c.night ? light : "76a1a4");
    }
    b.rect(-2,-13.3,-0.7,-5,dark);
  }
  a.rect(-35,-6,0,-3.7,ink);
  for (const x of [-26,-19,-12]) wheel(a,x,3.52);
  a.stroke(-26,-3.4,-12,-3.4,0.92,light);
  wheel(a,-4,2);
  a.rect(-30,-16,-19,-6,paint,{ to: dark, name: "cab" });
  a.rect(-32,-17.6,-17,-16,ink);
  a.rect(-28.6,-15,-21,-10,light);
  a.rect(-27.8,-14.4,-24.9,-10.7,ink);
  a.rect(-24.4,-14.4,-21.6,-10.7,ink);
  a.rect(-11,-20,-7,-13,ink);
  a.rect(-12,-21,-6,-19,ink);
  a.oval(-15.3,-13,2,2.8,dark);
  a.rect(-20,-14,-3,-6,rim,{ to: dark, name: "boiler" });
  for (const x of [-17,-12,-7]) a.rect(x,-14,x+0.7,-6,paint);
  a.oval(-3,-10,1.4,4,ink);
  a.rect(-31,-7,0,-6,paint);
  a.rect(-32,-17.8,-17,-17.15,rim);
  a.oval(-1.45,-11,1.1,1.1,"fffab2");
  a.shape([[-3,-5],[0,-1],[-4,-1]],dark);
}

function framing(p, deck, c, seed) {
  const r = stream(seed,"pines");
  for (const d of [0,1]) {
    const a = new Part(p,"forest_"+d,[d*256,deck],1,!!d);
    const forest = mix(c.ink, "06454a", 0.55);
    a.shape([[-2,-9],[15,-4],[31,24],[53,37],[76,77],[97,103],[-3,111]], forest,
      { to: c.ink, grain: 5 });
    for (let j=0; j<18; j++) {
      const x = r.uniform(0,73);
      fir(a,x,x*1.14+2,r.uniform(10,28),mix(c.ink,forest,r.random()));
    }
    a.shape([[-4,26],[31,56],[64,75],[120,105],[-4,110]],c.ink);
    for (const x of [5,15,26,33,48,56,70,85]) {
      fir(a,x,44+x*0.63,r.uniform(38,83)-x*0.29 - d*8,c.ink,mix(forest,c.haze,0.35));
    }
  }
}

export function alpine(p, spec, color) {
  const r = stream(spec.seed,"alpine");
  const deck = r.randint(149,158);
  const summitX = r.randint(84,156), summitY = r.randint(32,49)+(spec.resolved.title ? 27 : 0);
  const mirror = summitX < 128;
  const c = atmosphere(p,spec,deck, mirror ? 194 : 62,summitY+19,21);
  peak(p,"ridge_west",r.randint(7,39),summitY+23,0.87,mirror,c,true);
  peak(p,"ridge_east",r.randint(207,241),summitY+17,0.85,mirror,c,true);
  peak(p,"summit",summitX,summitY,(deck-summitY)/103,mirror,c,false);
  valley(p,spec,deck,c);
  bridge(p,deck,c,spec.seed);
  train(p,spec,deck,c,color ?? "d53129");
  framing(p,deck,c,spec.seed);
}
