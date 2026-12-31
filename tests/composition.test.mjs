import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { connect } from "../docs/composition.mjs";
import { compose } from "../docs/prompts.mjs";

const memory = JSON.parse(readFileSync(new URL("../docs/prompt-memory.json", import.meta.url)));

// These are deliberately chosen examples for inspecting behavior, not a
// representative sample or a test on reserved captions.
const examples = [
  ["a blue vase ___ a wooden table", "on", 215],
  ["two cats and a sofa", "on", 21],
  ["a sofa ___ two cats", "under", 21],
  ["a brick building and a yellow bus", "behind", 75],
  ["three red apples and a glass bowl", "in", 21],
  ["a glass bowl and three red apples", "containing", 21],
  ["two green poodles and a sofa", "on", 14],
  ["a silver coffee cup and the table", "on", 13],
  ["a purple eagle and a snowy tree", "in", 43],
  ["a steam engine and a bridge", null],
  ["a train and a bridge", "over", 33],
  ["two striped zebras and a field", "in", 357],
  ["a sailboat and a lake", "on", 5],
  ["a boat and a harbor", "in", 53],
  ["three pink flowers and a blue vase", "in", 271],
  ["two teddy bears and a chair", "on", 25],
  ["a black-and-white cat and an old sofa", "on", 21],
  ["a sandwich and a plate", "on", 272],
  ["two green buses and a road", "on", 155],
  ["a white ambulance and a road", "on", 97],
  ["a girl and a tennis racket", null],
  ["a white dog and a tennis ball", null],
  ["two horses and a barn", "in", 7],
  ["a bird and a branch", "on", 147],
  ["a hot dog and a couch", null],
  ["a toaster and a zebra", null],
  ["a blue spotted vase and a glass table", "on", 215],
];

test("the strongest proposal fills the gap and every choice traces to the training memory", () => {
  for (const [input, relation, count] of examples) {
    const pair = connect(input, memory);
    if (!relation) {
      assert.equal(pair, null, input);
      continue;
    }
    const [left, right] = input.split(/ and | ___ /);
    assert.equal(pair.subject, left);
    assert.equal(pair.object, right);
    const options = pair.alternatives;
    assert.equal(options[0].relation, relation, input);
    assert.equal(options[0].count, count, input);
    assert.equal(new Set(options.map(r => r.relation)).size, options.length);
    for (const [i, row] of options.entries()) {
      if (i) assert.ok(row.count <= options[i - 1].count);
      assert.equal(row.continuation, [left, row.relation, right].join(" "));
      const [from, to] = row.direction === "direct" ? [row.head, row.target] : [row.target, row.head];
      assert.ok(memory.relations[from].some(([r, noun, n]) =>
        r === row.observed && noun === to && n === row.count), input);
    }
  }
});

test("the text can change independently of a noun's relation count", () => {
  const { alternatives: [first] } = connect("The  3 Yellow Buses AND a snowy road", memory);
  assert.equal(first.continuation, "The  3 Yellow Buses on a snowy road");
  assert.equal(first.count, 155);
  const pair = connect("two children___a bench", memory);
  assert.equal(pair.alternatives[0].head, "child");
  assert.equal(pair.alternatives[0].continuation, "two children on a bench");
});

test("both sides can transfer via WordNet, and direct pairs have priority", () => {
  const { alternatives: [p] } = connect("A poodle and a highchair", memory);
  assert.equal(p.continuation, "A poodle on a highchair");
  assert.deepEqual([p.head, p.target, p.aliases], ["dog", "chair", 2]);
  const { alternatives: [h] } = connect("two horses and a barn", memory);
  assert.equal(h.target, "barn");
  assert.equal(h.aliases, 0);
});

test("inverse relations are explicit and two observations are never double counted", () => {
  const custom = {
    relations: {
      lantern: [["in front of", "arch", 17], ["through", "arch", 50], ["near", "arch", 12]],
      arch: [["near", "lantern", 9]],
    },
  };
  const { alternatives } = connect("an arch ___ a bronze lantern", custom);
  assert.deepEqual(alternatives.map(r => [r.relation, r.count, r.direction, r.observed]), [
    ["behind", 17, "reverse", "in front of"], ["near", 12, "reverse", "near"],
  ]);
});

test("no interpolation for instructions, ambiguous clauses or unsupported pairs", () => {
  for (const input of [
    "", "two cats", "a sofa ___", "___ a cat", "a cat and a sofa and a chair",
    "a cat ___ a sofa ___ a bed", "a cat or a sofa", "a table without a vase",
    "no cat and a sofa", "a cat and no sofa", "a cat ___ not a sofa",
    "a cat and 0 sofas", "a cat and an empty sofa", "a cat and a sofa only",
    "a cat under a table and a sofa", "a cat ___ a sofa on the left",
    "a cat is sitting and a sofa", "a sleeping cat and the sofa",
    "a cat running ___ a sofa", "a sofa and the cat standing",
    "a cat and a 'sofa'", "“a cat” ___ the sofa", "a vase named Blue and a table",
    "a red and blue vase and a table", "a caat and a sofa",
    "a hot dog and a sofa", "an unfamiliar object and a sofa",
  ]) assert.equal(connect(input, memory), null, input);
});

test("compose uses the chosen gap fill and blocks new objects when the gap has no evidence", () => {
  for (const [input, relation] of examples) {
    const result = compose(input, 2, memory);
    if (relation) {
      assert.equal(result.relation.source, "pair", input);
      assert.ok(result.prompt.startsWith(result.inferred.continuation + "."));
      assert.equal(compose(input, 2, memory, 0).relation.relation, relation);
    } else {
      assert.equal(result.inferred, null);
      assert.ok(result.prompt.startsWith(input + "."));
    }
  }
  const unsupported = "a toaster ___ a zebra";
  assert.ok(compose(unsupported, 2, memory).prompt.startsWith(unsupported + "."));
});
