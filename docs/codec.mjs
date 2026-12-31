// Optional 4 × 4 codec from latent_programs/codec.py. Each block is replaced
// in place only after its RGB5 levels, pattern and gain have been selected.
const GAIN = [0, 1, 2, 3, 5, 7, 10, 14, 19, 25, 32, 42, 54, 69, 88, 113];
const f32 = Math.fround;
const clamp = n => Math.max(0, Math.min(n, 255));
const color = n => f32(n * f32(255 / 31));

function quantize(sum) {
  const value = f32(clamp(sum / 16) * f32(31 / 255));
  const floor = Math.floor(value);
  return value - floor === 0.5 && floor % 2 === 0 ? floor : Math.round(value);
}

// Use the same pairwise summation as NumPy's contiguous float32 mean.
function average(a) {
  const pair = i => f32(f32(a[i] + a[i + 8]) + f32(a[i + 1] + a[i + 9]));
  return f32(f32(pair(0) + pair(2)) + f32(pair(4) + pair(6))) / 16;
}

export async function roundTrip(field, size, book, progress) {
  if (!Number.isInteger(size) || size < 4 || size % 4 || field.length !== size * size * 3) {
    throw new Error("The codec needs a square RGB image with sides divisible by four");
  }
  if (book.length !== 256 * 16) throw new Error("Expected 256 patterns of 16 values");
  const offsets = Array.from({ length: 16 }, (_, i) => ((i >> 2) * size + i % 4) * 3);
  const detail = new Float32Array(16);
  const tokens = [];
  let last = performance.now();
  for (let y = 0; y < size; y += 4) {
    const row = [];
    for (let x = 0; x < size; x += 4) {
      const start = (y * size + x) * 3;
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < 16; k++) {
        const i = start + offsets[k];
        r = f32(r + field[i]);
        g = f32(g + field[i + 1]);
        b = f32(b + field[i + 2]);
        detail[k] = f32(f32(field[i] + field[i + 1]) + field[i + 2]) / 3;
      }
      const mean = average(detail);
      for (let k = 0; k < 16; k++) detail[k] -= mean;

      let id = 0, best = -Infinity;
      for (let j = 0; j < 256; j++) {
        let score = 0;
        for (let k = 0; k < 16; k++) score = f32(score + detail[k] * book[j * 16 + k]);
        if (score > best) {
          best = score;
          id = j;
        }
      }
      let gain = 0;
      while (gain < GAIN.length - 1 && best / 16 >= (GAIN[gain] + GAIN[gain + 1]) / 2) gain++;
      const token = [quantize(r), quantize(g), quantize(b), id, gain];
      row.push(token);

      const red = color(token[0]), green = color(token[1]), blue = color(token[2]);
      for (let k = 0; k < 16; k++) {
        const i = start + offsets[k];
        const ac = f32(book[id * 16 + k] * GAIN[gain]);
        field[i] = clamp(red + ac);
        field[i + 1] = clamp(green + ac);
        field[i + 2] = clamp(blue + ac);
      }
    }
    tokens.push(row);
    if (progress && (performance.now() - last > 40 || y + 4 === size)) {
      await progress(0.6 + 0.4 * (y + 4) / size);
      last = performance.now();
    }
  }
  return tokens;
}
