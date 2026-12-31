import { setting } from "./settings.mjs";
import { stream } from "./random.mjs";
import { round } from "./draw.mjs";

export const COLORS = {
  red: "cc4132", blue: "22629a", yellow: "f0ac36", green: "178474",
  orange: "e67028", black: "263544", white: "fff5d1", teal: "14878b",
};
const TIMES = {
  sunset: /\b(?:sunset|dusk|evening)\b/g,
  night: /\b(?:night|nighttime|midnight|moonlit|moonlight)\b/g,
  day: /\b(?:day|daytime|noon|midday|sunny)\b/g,
  dawn: /\b(?:sunrise|dawn|morning)\b/g,
};
const NUMBERS = { no: 0, one: 1, two: 2, three: 3, four: 4, five: 5, a: 1, an: 1 };
const TITLE = /\b(?:titled|called|reading|saying|named)\s+["“'‘]([^"”’']+)["”'’]/gi;
const SUBJECT = new RegExp(
  "\\b(?:(" + Object.keys(NUMBERS).join("|") + "|\\d+)\\s+)?"
  + "(?:(" + Object.keys(COLORS).join("|") + ")(?:[- ]striped)?\\s+)?"
  + "(lighthouses?|cottages?|sailboats?|boats?|gulls?|seagulls?|birds?)\\b"
  + "(?:\\s+(?:on|to|at)\\s+(?:the\\s+)?(left|right)\\b)?", "g",
);
const FILLERS = new Set([
  "a", "an", "the", "and", "vintage", "coastal", "poster", "travel", "retro",
  "screen", "print", "by", "at", "in", "over", "with", "sea", "ocean", "sky",
  "above", "overhead", "water", "of", "art", "seaside", "on",
]);

// Keep the title and unparsed text separate from the recognized constraints.
function parse(prompt, seed) {
  const titles = [...prompt.matchAll(TITLE)];
  if (titles.length > 1) throw new Error("Use one quoted title");
  const s = prompt.replace(TITLE, "").toLowerCase();
  const facts = {};
  if (titles.length) facts.title = titles[0][1];
  const times = Object.keys(TIMES).filter(k => s.match(TIMES[k]));
  if (times.length > 1) throw new Error("Choose one time of day");
  if (times.length) facts.time = times[0];

  let body = s;
  for (const pattern of Object.values(TIMES)) body = body.replace(pattern," ");
  const other = setting(body, facts, seed, prompt, NUMBERS, COLORS);
  if (other) return {other};
  const seen = new Set();
  for (const [, count, color, word, side] of s.matchAll(SUBJECT)) {
    const noun = word.replace(/s$/, "");
    const role = ["boat", "sailboat"].includes(noun) ? "boats"
      : ["gull", "seagull", "bird"].includes(noun) ? "gulls" : "landmark";
    if (seen.has(role)) throw new Error("Use one phrase for " + role);
    seen.add(role);
    const n = count == null ? undefined : NUMBERS[count] ?? Number(count);
    const plural = word.endsWith("s");
    if (role === "landmark") {
      if (plural || (n != null && n !== 1)) throw new Error("One lighthouse or cottage is supported");
      facts.landmark = noun;
    } else if (n == null && plural) {
      facts[role + "_plural"] = true;
    } else {
      const limit = role === "boats" ? 3 : 5;
      if (n > limit) throw new Error("Maximum " + limit + " " + role);
      facts[role] = n ?? 1;
    }
    if (color) facts[role + "_color"] = color;
    if (side) facts[role + "_side"] = side;
  }
  if (!seen.size) throw new Error("Name a lighthouse, train, reef, skyline, balloon, still life or rocket. See the prompt guide.");
  if (facts.landmark_side && facts.boats !== 0 && facts.landmark_side === facts.boats_side) {
    throw new Error("This composition needs open water opposite the headland");
  }
  let rest = s.replace(SUBJECT, " ");
  for (const pattern of Object.values(TIMES)) rest = rest.replace(pattern, " ");
  const unparsed = (rest.match(/[\p{L}\p{N}_-]+/gu) || []).filter(word => !FILLERS.has(word));
  return { facts, unparsed };
}

function layout(prompt, seed) {
  if (!Number.isSafeInteger(seed)) throw new Error("Use a whole number for the seed");
  const { facts, unparsed, other } = parse(prompt, seed);
  if (other) return other;
  const r = stream(seed, "composition");
  const flip = { right: "left", left: "right" };
  const defaults = {
    time: "sunset", title: "", landmark: "lighthouse", landmark_color: "red",
    boats: facts.boats_plural ? 2 : 0, gulls: facts.gulls_plural ? 3 : 0,
    boats_color: "white", gulls_color: "black",
    landmark_side: facts.boats_side ? flip[facts.boats_side] : r.choice(["left", "right"]),
  };
  const chosen = { ...defaults, ...facts };
  chosen.boats_side = flip[chosen.landmark_side];
  if (!facts.boats_side) defaults.boats_side = chosen.boats_side;
  for (const key of Object.keys(facts)) delete defaults[key];
  const x = u => chosen.landmark_side === "right" ? u : 256 - u;

  const horizon = r.randint(143, 161);
  const foot = horizon - r.randint(0, 9);
  const top = chosen.title ? r.randint(60, 79) : r.randint(37, 68);
  const scale = chosen.landmark === "cottage" ? r.uniform(1.55, 1.94) : (foot - top) / 90;
  const landX = r.randint(178, 194);
  const head = r.randint(124, 145);
  const diskX = r.randint(53, 88);
  const night = chosen.time === "night";
  const diskY = horizon - r.randint(34, 56) - (night ? 13 : 0);
  const radius = night ? r.randint(13, 17) : r.randint(18, 24);

  // Match Python's eager evaluation of the possible positions to keep each
  // subsequent random choice (including the flock) on the same draw.
  const rig = stream(seed, "hulls");
  const positions = [[], [r.randint(54, 92)], [58, 105], [38, 82, 111]][chosen.boats];
  const boats = positions.map((u, i) => {
    const offset = [r.randint(46, 57), r.randint(21, 29), r.randint(8, 16)][i];
    const mast = i === 0 ? offset + rig.randint(5, 12) : offset * rig.uniform(0.69, 0.86);
    return [x(u), horizon + offset, round(mast / 51, 2)];
  });
  const birdX = chosen.gulls_side ? (chosen.gulls_side === "left" ? 64 : 192) : x(114);

  return {
    prompt, seed, explicit: facts, unparsed, defaults, resolved: chosen,
    rules: {
      landmark: "Stand on the raised shore. A lighthouse includes a keeper’s house.",
      boats: "Anchor the hulls on open water opposite the headland. More distant boats appear smaller.",
      lighting: "Place the disk over the open water and center its reflection below it.",
      style: "Use a paper border, distant islands, clouds and foreground plants. Set any title in uppercase.",
    },
    geometry: {
      horizon, shore_tip: x(head), landmark_base: [x(landX), foot],
      landmark_scale: round(scale, 3), light_disk: [x(diskX), diskY, radius],
      boats, flock: [birdX, r.randint(67, 83)],
    },
  };
}

// Keep the default coastal JSON identical to the published Python examples.
// An explicit control can override the prompt without changing the seed.
const styleWords = {
  ink:"ink", engraving:"ink", etched:"ink", neon:"neon",
  "cut paper":"paper", "cut-paper":"paper", papercut:"paper",
};
export function plan(prompt, seed=2, selected="auto") {
  const styles=new Set();
  const tokens=new RegExp(TITLE.source+"|\\b(?:"+Object.keys(styleWords).join("|")+")\\b","gi");
  const text=prompt.replace(tokens,(word,title)=>{
    if (title) return word;
    styles.add(styleWords[word.toLowerCase()]);
    return " ";
  });
  if (selected==="auto" && styles.size>1) throw Error("Choose one illustration style");
  const style=selected==="auto"?[...styles][0]:selected;
  const spec=layout(text,seed);
  spec.prompt=prompt;
  if (style) {
    if (styles.size===1) spec.explicit.style=[...styles][0];
    if (selected!=="auto") spec.controls={style};
    spec.resolved.style=style;
  }
  return spec;
}
