import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { roundTrip } from "../docs/codec.mjs";

const load = name => readFileSync(new URL(name, import.meta.url));
const bytes = load("../docs/book.npy");
const book = new Float32Array(bytes.buffer, bytes.byteOffset + 10 + bytes.readUInt16LE(8), 4096);

test("packaged codebook is identical to Python's", () => {
  assert.deepEqual(bytes, load("../latent_programs/run/book.npy"));
});

test("4 × 4 packing reproduces Python's token grid and decoded image", async () => {
  const field = new Float32Array(8 * 8 * 3);
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      for (let c = 0; c < 3; c++) field[(y * 8 + x) * 3 + c] = (y * 19 + x * 37 + c * 52 + y * x * 3) % 256;
    }
  }
  const progress = [];
  const tokens = await roundTrip(field, 8, book, f => progress.push(f));
  assert.equal(progress.at(-1), 1);
  assert.ok(progress.every(f => f >= 0.6 && f <= 1));
  // codec.encode(field[None], book)[0] and codec.render(...)[0].round().astype("u1").
  assert.deepEqual(tokens, [
    [[11, 17, 20, 156, 10], [16, 12, 15, 25, 10]],
    [[19, 17, 16, 39, 9], [15, 18, 16, 12, 10]],
  ]);
  const rows = [
    "22536c396b8354869e6b9cb5ab8aa39b7a9377566e5e3d55",
    "2e5f784779916495ae79aac3a887a08a698263425b63425a",
    "3a6b8455879f71a3bb87b8d19f7e9774536b5b3b53906f88",
    "44768e6193ab7daec792c4dc91708864435b6d4c65c8a7c0",
    "a2918998877f8b7b7383736b304938738c7b9bb3a388a191",
    "c4b4acc4b4abb4a49c9e8e855069588ea69698b0a077907f",
    "95857d86756d79696174635b839c8b9db6a68da695607968",
    "bdada4b2a29a9f8f868a7a7298b1a19ab3a27a92824a6252",
  ];
  assert.deepEqual(Buffer.from(new Uint8ClampedArray(field)), Buffer.from(rows.join(""), "hex"));
});

test("flat blocks resolve pattern ties to zero and round RGB5 to even", async () => {
  const field = new Float32Array(16 * 3).fill(127.5);
  const tokens = await roundTrip(field, 4, book);
  assert.deepEqual(tokens, [[[16, 16, 16, 0, 0]]]);
  assert.ok(new Uint8ClampedArray(field).every(x => x === 132));
});

test("rejects incomplete blocks and unexpected pattern counts", async () => {
  await assert.rejects(roundTrip(new Float32Array(5 * 5 * 3), 5, book), /divisible/);
  await assert.rejects(roundTrip(new Float32Array(4 * 4 * 3), 4, book.slice(16)), /256/);
});
