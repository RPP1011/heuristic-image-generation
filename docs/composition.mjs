// Infer only the missing relation between two complete noun phrases. The
// spelling of both phrases stays outside the learned head-normalization step.
const determiners = new Set("a an the some this that these those my your our his her its their".split(" "));
const counts = new Set(("one two three four five six seven eight nine ten eleven twelve thirteen "
  + "fourteen fifteen sixteen seventeen eighteen nineteen twenty several many few").split(" "));
// A closed adjective grammar prevents throwing away an action or a modifier
// clause when identifying the noun. It supplies no relation evidence.
const modifiers = new Set((
  "red orange yellow green blue purple pink white gray grey black brown silver golden gold "
  + "teal turquoise navy violet beige tan cyan magenta cream scarlet maroon copper bronze "
  + "wooden metal metallic brick glass stone concrete steel plastic ceramic porcelain leather "
  + "sandy snowy grassy rocky striped spotted painted colorful tiled cloudy clear dark bright "
  + "narrow busy crowded small large tall old modern vintage rustic wet "
  + "young little tiny big long short wide giant huge round square fluffy furry shiny "
  + "pale light vibrant multicolored speckled soft"
).split(" "));

function modifier(word) {
  return word.split("-and-").every(part => part.split("-").every(w => modifiers.has(w)));
}

const irregular = new Map(Object.entries({
  men: "man", women: "woman", children: "child", people: "person",
  mice: "mouse", geese: "goose", leaves: "leaf", shelves: "shelf", knives: "knife",
}));

function forms(word) {
  const keys = [word];
  if (irregular.has(word)) keys.push(irregular.get(word));
  if (word.endsWith("ies")) keys.push(word.slice(0, -3) + "y");
  if (/(ches|shes|xes|ses|zes|oes)$/.test(word)) keys.push(word.slice(0, -2));
  if (word.endsWith("s") && !word.endsWith("ss")) keys.push(word.slice(0, -1));
  return keys;
}

// Include object-only words such as harbor. Never interpret a compound noun
// as its last word when that compound lacks evidence for the requested pair.
function readPhrase(phrase, nouns, aliases) {
  const parts = phrase.toLowerCase().split(/\s+/);
  if (determiners.has(parts[0])) parts.shift();
  if (counts.has(parts[0]) || /^[1-9]\d*$/.test(parts[0])) parts.shift();
  if (!parts.length) return null;
  const endings = forms(parts.pop());
  if (parts.length) {
    const compound = endings.map(word => parts.at(-1) + " " + word).find(key => nouns.has(key));
    if (compound) return parts.slice(0, -1).every(modifier) ? [{ key: compound, alias: 0 }] : null;
  }
  if (!parts.every(modifier)) return null;
  const keys = [];
  const direct = endings.find(word => nouns.has(word));
  if (direct) keys.push({ key: direct, alias: 0 });
  const alias = endings.find(word => Object.hasOwn(aliases, word));
  if (alias) keys.push({ key: aliases[alias], alias: 1 });
  return keys.length ? keys : null;
}

// A reverse observation supports a candidate only with a known inverse.
// For instance, "through" has no safe inverse here. No action is copied.
const inverse = new Map(Object.entries({
  "next to": "next to", near: "near", beside: "beside", by: "by", "across from": "across from",
  "in front of": "behind", behind: "in front of",
  on: "under", "on top of": "under", above: "below", over: "under",
  under: "above", underneath: "above", in: "containing", inside: "containing",
}));

export function connect(input, memory) {
  const parts = input.trim().split(/\s+and\s+|___/i);
  if (parts.length !== 2) return null;
  const [subject, object] = parts.map(s => s.trim());
  if (![subject, object].every(s => /^[a-z\d\s-]+$/i.test(s))) return null;

  const { relations, aliases = {} } = memory;
  const nouns = new Set(Object.keys(relations));
  for (const rows of Object.values(relations)) {
    for (const row of rows) nouns.add(row[1]);
  }
  const left = readPhrase(subject, nouns, aliases);
  const right = readPhrase(object, nouns, aliases);
  if (!left || !right) return null;

  const candidates = [];
  for (const a of left) for (const b of right) {
    if (a.key === b.key) continue;
    for (const reverse of [false, true]) {
      const [from, to] = reverse ? [b.key, a.key] : [a.key, b.key];
      if (!Object.hasOwn(relations, from)) continue;
      for (const [observed, noun, count] of relations[from]) {
        if (noun !== to) continue;
        const relation = reverse ? inverse.get(observed) : observed;
        if (!relation) continue;
        candidates.push({
          relation, count, score: Math.log(count),
          continuation: [subject, relation, object].join(" "),
          head: a.key, target: b.key, aliases: a.alias + b.alias,
          direction: reverse ? "reverse" : "direct", observed,
        });
      }
    }
  }
  if (!candidates.length) return null;
  // Prefer the least generalized pair. One picture can support several
  // constructions, so keep the strongest observation instead of adding counts.
  candidates.sort((a, b) => a.aliases - b.aliases || b.count - a.count
    || (a.direction === "reverse") - (b.direction === "reverse"));
  const unique = new Map();
  for (const row of candidates) {
    if (row.aliases > candidates[0].aliases) break;
    if (!unique.has(row.relation)) unique.set(row.relation, row);
  }
  return { subject, object, alternatives: [...unique.values()].slice(0, 5) };
}
