// A caption construction ranker. No model server, source captions, or images.
// Keep the speaker's text separate from every inference and style convention.
import { connect } from "./composition.mjs";
import { stream } from "./generator/random.mjs";

const literal = /\b(left of|right of|to the (?:left|right) of|in front of|next to|on top of|across from|underneath|near|beside|behind|above|below|under|against|through|along|on|over|in|inside|across|by|around|between|with|and|without|at)\b/i;
const negation = /\b(no|not|never|exclude|excluding|without|avoid|only|nothing|except)\b/i;
const stop = /\b(and|or|that|from|of|is|are|as|but|for|while|to)\b|[,;:]/i;
const words = s => s.toLowerCase().match(/[a-z]+/g) ?? [];
const compare = (a,b) => a < b ? -1 : a > b ? 1 : 0;
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const get = (table, key) => Object.hasOwn(table,key) ? table[key] : undefined;

function forms(head) {
  const out = [head];
  if (head.endsWith("ies")) out.push(head.slice(0,-3)+"y");
  if (/(ches|shes|xes|ses|zes)$/.test(head)) out.push(head.slice(0,-2));
  if (head.endsWith("s") && !head.endsWith("ss")) out.push(head.slice(0,-1));
  return out;
}

function grams(word) {
  const result = new Set();
  for (const part of word.split(" ")) {
    const padded = " " + part + " ";
    for (let n = 3; n <= 5; n++) {
      for (let i = 0; i+n <= padded.length; i++) result.add(padded.slice(i,i+n));
    }
  }
  return result;
}

// Approximate spelling matches are shown as suggestions only. A visually
// similar word is insufficient evidence for assigning a spatial relationship.
function spellings(word, memory) {
  if (word.length < 4) return [];
  const query = grams(word), counts = new Map();
  const dictionary = Object.keys(memory.relations).map(head => {
    const features = grams(head);
    for (const g of features) counts.set(g, (counts.get(g) ?? 0) + 1);
    return {head,features};
  });
  const weight = g => (1 + Math.log((dictionary.length+1)/(1+(counts.get(g)??0))))**2;
  let norm = 0;
  for (const g of query) norm += weight(g);
  return dictionary.map(({head, features}) => {
    let dot = 0, length = 0;
    for (const g of features) {
      const w = weight(g);
      length += w;
      if (query.has(g)) dot += w;
    }
    return {head, similarity: +(dot/Math.sqrt(length*norm)).toFixed(3)};
  }).filter(r => r.similarity >= .35)
    .sort((a,b) => b.similarity-a.similarity || compare(a.head,b.head)).slice(0,3);
}

export function lookup(phrase, memory) {
  const tokens = words(phrase);
  for (const n of [2,1]) {
    if (tokens.length < n) continue;
    for (const key of forms(tokens.slice(-n).join(" "))) {
      if (get(memory.relations,key)) return {head:key, source:"direct"};
    }
  }
  const last = tokens.at(-1) ?? "";
  for (const key of forms(last)) {
    const head = get(memory.aliases,key);
    if (head) return {head, source:"WordNet", via:key};
  }
  return {head:null, source:"unknown", suggestions:spellings(last,memory)};
}

// Positive pointwise mutual information discounts ubiquitous backgrounds.
// Shrink rare coincidences toward zero, keeping local frequency dominant.
export function rank(head, memory) {
  if (!head) return [];
  const total = get(memory.subjects,head);
  return (get(memory.relations,head) ?? []).map(([relation,object,count,global,action,phrase]) => {
    const ppmi = Math.max(0,Math.log2((count*memory.events)/(global*total)));
    const score = Math.log(count) + .02 * ppmi * count/(count+8);
    return {relation, object, count, global, action, phrase, ppmi:+ppmi.toFixed(3), score:+score.toFixed(4)};
  }).sort((a,b) => b.score-a.score || compare(a.relation,b.relation) || compare(a.object,b.object));
}

function selection(rows, seed) {
  const weights = rows.map(r => Math.exp(1.4*(r.score-rows[0].score)));
  let sample = stream(seed,"relation").random()*weights.reduce((a,b) => a+b,0);
  return rows.find((_,i) => (sample -= weights[i]) <= 0) ?? rows[0];
}

function describe(row, memory) {
  const {phrase, object, action, relation} = row;
  const [article,...tail] = phrase.split(" ");
  const first = get(memory.attributes,object)?.[0];
  // Only expand a bare object. Avoid changing people or introducing "empty"
  // under a subject. Report the modifier's independent support separately.
  const allow = /^(wooden|metal|brick|glass|stone|concrete|steel|plastic|sandy|snowy|grassy|rocky|tiled|cloudy|clear|narrow|busy)$/;
  const add = first && allow.test(first[0]) && first[1] >= 25 && tail.join(" ") === object;
  const modifier = add ? {value:first[0], count:first[1]} : null;
  const target = add ? [article === "an" ? "a" : article,first[0],object].join(" ") : phrase;
  return {...row, modifier, continuation:[action,relation,target].filter(Boolean).join(" ")};
}

function framing(text, seed) {
  const defaults = {};
  if (!/\b(shot|side|view|angle|frame|close|wide|portrait|macro|overhead|panorama|perspective|composition|crop)\b/i.test(text))
    defaults.framing = stream(seed,"framing").choice([
      "Leave space around the main silhouette", "Use an off-center composition",
      "Keep the main subject in sharp focus", "Frame the scene at eye level"
    ]);
  if (!/\b(black|white|monochrome|light\w*|lit|glow\w*|shade|shadow\w*|sun\w*|dawn|day\w*|dusk|afternoon|moon\w*|night\w*|morning|evening|dark|noon|neon|silhouette)\b/i.test(text))
    defaults.lighting = stream(seed,"lighting").choice([
      "Soft directional light with gentle shadows", "Low side light that picks out surface texture",
      "Diffuse light with a subtle rim along the edges", "Broad pools of light and cool shadows"
    ]);
  return defaults;
}

export function compose(input, seed, memory, choice) {
  if (!Number.isSafeInteger(seed)) throw Error("Use an integer seed.");
  const explicit = input.trim();
  const heads = Object.keys(memory.subjects).filter(h => memory.subjects[h] >= 120 && memory.relations[h].length >= 4);
  const subject = explicit || cap(stream(seed,"subject").choice(heads));
  // Keep a supplied medium and time outside the slot that can be filled.
  const phrase = subject.replace(/[.!?]+$/, "");
  const prefix = phrase.match(/^(?:(?:a|an|the) )?(?:photo|photograph|painting|watercolor|sketch|illustration|drawing|portrait|poster) of /i)?.[0] ?? "";
  const suffix = phrase.match(/ (?:at (?:sunrise|sunset|night|noon|dusk|dawn|midnight)|in the (?:morning|evening|afternoon))$/i)?.[0] ?? "";
  const clean = phrase.slice(prefix.length,phrase.length-suffix.length);
  const pair = connect(clean, memory);
  const match = literal.exec(clean);
  const right = match && clean.slice(match.index+match[0].length).trim();
  const pending = match && !right;
  const locked = clean.includes("___") || (match && !pending) || negation.test(clean) || stop.test(clean) || /["“”]/.test(clean);
  const left = pair?.subject ?? (match ? clean.slice(0,match.index).trim() : clean);
  const lookupResult = lookup(left,memory);
  const candidates = locked ? [] : rank(lookupResult.head,memory);
  const alternatives = pair?.alternatives ?? candidates.filter(row => !pending || row.relation === match[0].toLowerCase())
    .slice(0,5).map(row => describe(pending ? {...row, action:""} : row,memory));
  let inferred = null;
  if (alternatives.length) {
    inferred = choice == null ? selection(alternatives,seed) : alternatives[choice];
    if (!inferred) throw Error("Select an available continuation.");
  }
  const relation = pair ? {
    source:"pair", subject:left, relation:inferred.relation, object:pair.object,
  } : match && !pending ? {
    source:"input", subject:left, relation:match[0], object:right,
  } : inferred ? {
    source:pending ? "input+memory" : "memory", subject:left, relation:inferred.relation, object:inferred.object, action:inferred.action,
  } : null;
  const defaults = framing(subject,seed);
  const base = pair ? inferred.continuation : inferred ? clean + " " + (pending
    ? inferred.continuation.slice(inferred.relation.length+1) : inferred.continuation) : clean;
  const prompt = [prefix+base+suffix,...Object.values(defaults)].filter(Boolean).join(". ") + ".";
  return {input:explicit, seed, subject, prefix, suffix, lookup:lookupResult, relation, inferred, defaults, alternatives, prompt};
}
