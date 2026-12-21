export function decode(row) {
  if (!/^[0-9][0-9a-g]{64}$/.test(row)) throw new Error("Invalid digit row");
  return { label: Number(row[0]), pixels: Array.from(row.slice(1), v => parseInt(v, 17) / 16) };
}

function dense(input, matrix, bias) {
  const output = bias.slice();
  for (let i = 0; i < input.length; i++) {
    if (input[i] === 0) continue;
    const weights = matrix[i];
    for (let j = 0; j < output.length; j++) output[j] += input[i] * weights[j];
  }
  return output;
}

export function predict(pixels, model) {
  if (pixels.length !== 64 || pixels.some(p => !Number.isFinite(p) || p < 0 || p > 1)) {
    throw new RangeError("Expected 64 pixel values between zero and one.");
  }
  const hidden = dense(pixels, model.w1, model.b1).map(v => Math.max(0, v));
  const logits = dense(hidden, model.w2, model.b2);
  const max = Math.max(...logits);
  const exp = logits.map(v => Math.exp(v - max));
  const total = exp.reduce((a, b) => a + b);
  return exp.map((v, digit) => ({ digit, score: v / total })).sort((a, b) => b.score - a.score);
}

// Sample the bounding box of the ink rather than the full canvas. The UCI
// digits fill the height and usually span around five of the eight columns.
export function normalize(alpha, size) {
  if (size < 1 || !Number.isInteger(size) || alpha.length !== size * size) {
    throw new RangeError("Expected a square alpha mask.");
  }
  let left = size, top = size, right = -1, bottom = -1;
  for (let i = 0; i < alpha.length; i++) {
    if (alpha[i] < 64) continue;
    const x = i % size, y = Math.floor(i / size);
    left = Math.min(left, x);
    right = Math.max(right, x);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  }
  const width = right - left + 1;
  const height = bottom - top + 1;
  if (height < size * 0.13 || width < 1) return null;
  const targetWidth = Math.min(6, Math.max(1.8, width / height * 8));
  const pixels = new Array(64).fill(0);
  // Supersample with 8 x 8 subpixels per cell to preserve antialiased strokes.
  for (let iy = 0; iy < 64; iy++) {
    const y = top + Math.floor((iy + 0.5) / 64 * height);
    for (let ix = 0; ix < 64; ix++) {
      const u = ((ix + 0.5) / 8 - 4) / targetWidth + 0.5;
      if (u < 0 || u >= 1) continue;
      const x = left + Math.floor(u * width);
      const cell = Math.floor(iy / 8) * 8 + Math.floor(ix / 8);
      pixels[cell] += alpha[y * size + x] / (255 * 64);
    }
  }
  return pixels.map(p => Math.round(Math.min(1, p * 1.12) * 16) / 16);
}

export function evaluate(rows, model) {
  const confusion = Array.from({ length: 10 }, () => Array(10).fill(0));
  const samples = rows.map((row, id) => {
    const { label, pixels } = decode(row);
    const guesses = predict(pixels, model);
    const guess = guesses[0].digit;
    confusion[label][guess]++;
    return { id, label, guess, pixels, guesses };
  });
  const errors = samples.filter(d => d.label !== d.guess);
  return { samples, errors, confusion, accuracy: 1 - errors.length / samples.length };
}
