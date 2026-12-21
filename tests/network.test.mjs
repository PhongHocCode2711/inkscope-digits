import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { decode, evaluate, normalize, predict } from "../docs/network.js";

const load = name => JSON.parse(readFileSync(new URL("../docs/" + name + ".json", import.meta.url)));
const model = load("model");
const data = load("digits");

test("all 1,797 browser predictions reproduce the exported Python confusion matrix", () => {
  const results = evaluate(data, model);
  const { network } = load("metrics");
  assert.equal(results.samples.length, 1797);
  assert.equal(results.samples.length - results.errors.length, network.correct);
  assert.deepEqual(results.confusion, network.confusion);
  assert.ok(Math.abs(network.accuracy - results.accuracy) < 1e-6);
  for (const { guesses } of results.samples) {
    assert.ok(Math.abs(guesses.reduce((n, item) => n + item.score, 0) - 1) < 1e-10);
    assert.ok(guesses.every((g, i) => g.score >= 0 && (!i || guesses[i - 1].score >= g.score)));
  }
});

test("base-17 digits round-trip the two extremes and zero", () => {
  const row = decode("0g80" + "0".repeat(61));
  assert.equal(row.label, 0);
  assert.deepEqual(row.pixels.slice(0, 3), [1, 0.5, 0]);
  assert.throws(() => decode("9" + "h".repeat(64)));
  assert.throws(() => decode("9"));
});

test("input validation rejects non-finite values and wrong sizes", () => {
  for (const v of [Infinity, NaN, 2, -1]) assert.throws(() => predict(Array(64).fill(v), model), RangeError);
  assert.throws(() => predict([0], model), RangeError);
  assert.throws(() => normalize([12], 2), RangeError);
});

test("softmax remains finite for large logits", () => {
  const scores = predict(Array(64).fill(0), { ...model, b2: [9000, ...Array(9).fill(-9999)] });
  assert.deepEqual(scores[0], { digit: 0, score: 1 });
});

test("translation and uniform scaling do not change a simple normalized stroke", () => {
  const stroke = (start, scale) => {
    const mask = new Uint8Array(10000);
    for (let y = 0; y < 24 * scale; y++)
      for (let x = 0; x < 4 * scale; x++) mask[start + y * 100 + x] = 255;
    return normalize(mask, 100);
  };
  const a = stroke(0, 1);
  assert.deepEqual(a, stroke(3030, 2));
  assert.ok(a.includes(0) && a.some(x => x > 0.75));
});

test("blank input and isolated taps produce no prediction", () => {
  const mask = new Uint8Array(10000);
  assert.equal(normalize(mask, 100), null);
  mask[0] = 255;
  assert.equal(normalize(mask, 100), null);
});
