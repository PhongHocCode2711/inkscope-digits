import { evaluate, normalize, predict } from "./network.js";

const $ = selector => document.querySelector(selector);
const pad = $("#pad");
const ctx = pad.getContext("2d", { willReadFrequently: true });
const size = pad.width;
const pct = x => (x * 100).toFixed(2) + "%";
const modelScore = x => x < 0.0001 ? "<0.01%" : x > 0.9999 ? ">99.99%" : pct(x);
const samples = new Map([
  [0, "M188 49 C115 31 65 233 129 253 C202 280 244 58 188 49 Z"],
  [2, "M89 98 C118 16 240 28 198 119 C179 158 106 217 78 247 C128 240 172 246 224 241"],
  [3, "M93 78 Q129 37 181 52 Q253 78 141 143 C242 132 226 235 155 250 Q104 259 78 225"],
  [6, "M192 40 C134 65 64 176 105 236 C151 294 235 222 203 166 C180 126 128 149 91 189"],
  [7, "M76 58 Q150 46 222 53 Q160 150 123 258 M110 157 L199 146"]
]);
let selected = null;
let strokes = [];
let pointer = null;
let model;
let pending = 0;

function el(name, text, className) {
  const node = document.createElement(name);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function heatmap(canvas, pixels) {
  const c = canvas.getContext("2d");
  c.clearRect(0, 0, 256, 256);
  for (let i = 0; i < 64; i++) {
    const p = pixels?.[i] ?? 0;
    c.fillStyle = "rgb(" + [239 - 174 * p, 237 - 197 * p, 250 - 59 * p].join(",") + ")";
    c.beginPath();
    c.roundRect(i % 8 * 32 + 2, Math.floor(i / 8) * 32 + 2, 28, 28, 5);
    c.fill();
  }
}

function classify() {
  pending = 0;
  const alpha = ctx.getImageData(0, 0, size, size).data;
  const mask = new Uint8Array(size * size);
  for (let i = 0; i < mask.length; i++) mask[i] = alpha[4 * i + 3];
  const pixels = normalize(mask, size);
  const top = pixels ? predict(pixels, model).slice(0, 3) : [];
  heatmap($("#grid"), pixels);
  $("#best").textContent = top[0]?.digit ?? "–";
  $("#verdict").textContent = !pixels ? "Waiting for ink" : top[0].score < 0.65 ? "Uncertain result" : "Predicted digit";
  $("#bars").replaceChildren();
  for (let i = 0; i < 3; i++) {
    const guess = top[i];
    const row = el("div", undefined, "bar");
    const track = el("div", undefined, "track");
    const fill = el("span", undefined, "fill");
    fill.style.width = pct(guess?.score ?? 0);
    track.append(fill);
    const score = guess ? modelScore(guess.score) : "–";
    row.append(el("b", guess?.digit ?? "–"), track, el("span", score));
    $("#bars").append(row);
  }
}

function paint() {
  ctx.clearRect(0, 0, size, size);
  ctx.strokeStyle = "#d2ff63";
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.lineWidth = 34;
  if (selected !== null) {
    ctx.save();
    ctx.translate(size / 2, size / 2);
    ctx.scale(0.99, 0.99);
    ctx.translate(-150, -150);
    ctx.stroke(new Path2D(samples.get(selected)));
    ctx.restore();
  } else {
    for (const points of strokes) {
      ctx.beginPath();
      ctx.moveTo(...points[0]);
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.stroke();
    }
  }
  for (const button of $("#examples").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(Number(button.value) === selected));
  }
  $("#undo").disabled = !strokes.length;
  $("#clear").disabled = !strokes.length && selected === null;
  $("#hint").textContent = selected !== null ? "Draw here to replace the example" : strokes.length ? "" : "Draw one digit here";
  if (!pending) pending = requestAnimationFrame(classify);
}

function choose(digit) {
  pointer = null;
  selected = digit;
  strokes = [];
  paint();
}

function point(event) {
  const rect = pad.getBoundingClientRect();
  return [(event.clientX - rect.left) * size / rect.width, (event.clientY - rect.top) * size / rect.height];
}

function bindDrawing() {
  for (const [digit, d] of samples) {
    const btn = el("button");
    btn.type = "button";
    btn.value = digit;
    btn.setAttribute("aria-label", "Try digit " + digit);
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 300 300");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(svg.namespaceURI, "path");
    for (const [attr, value] of Object.entries({
      d, stroke: "currentColor", fill: "none", "stroke-width": 26, "stroke-linecap": "round", "stroke-linejoin": "round"
    })) path.setAttribute(attr, value);
    svg.append(path);
    btn.append(svg);
    btn.addEventListener("click", () => choose(digit));
    $("#examples").append(btn);
  }
  $("#clear").addEventListener("click", () => choose(null));
  $("#undo").addEventListener("click", () => {
    pointer = null;
    strokes.pop();
    paint();
  });
  pad.addEventListener("pointerdown", event => {
    if (event.button !== 0 || pointer !== null) return;
    if (strokes.length >= 40) {
      $("#hint").textContent = "Undo a stroke or clear the pad to continue";
      return;
    }
    pointer = event.pointerId;
    pad.setPointerCapture(pointer);
    selected = null;
    strokes.push([point(event)]);
    paint();
  });
  pad.addEventListener("pointermove", event => {
    if (event.pointerId !== pointer) return;
    const stroke = strokes.at(-1);
    if (stroke.length >= 2048) return;
    stroke.push(point(event));
    paint();
  });
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
    pad.addEventListener(name, event => {
      if (event.pointerId !== pointer) return;
      if (name === "pointerup") strokes.at(-1).push(point(event));
      pointer = null;
      paint();
    });
  }
  choose(2);
}

function showResults(results, metrics) {
  const { samples, confusion, errors, accuracy } = results;
  const network = metrics.network;
  if (JSON.stringify(confusion) !== JSON.stringify(network.confusion)) {
    throw new Error("Test data and model versions differ");
  }
  $("#explanation").textContent = "The network recognized " + network.correct.toLocaleString("en-US")
    + " of " + samples.length.toLocaleString("en-US") + " test images from 13 unseen writers. Inspect any result below.";
  $("#stats").hidden = $("#explorer").hidden = false;
  $("#accuracy").textContent = pct(accuracy);
  $("#baseline").textContent = pct(metrics.nearestCentroid.accuracy);
  $("#f1").textContent = network.macroF1.toFixed(4);
  $("#error-count").textContent = errors.length;

  const matrix = $("#matrix");
  let cases, index;
  function show(i) {
    index = (i + cases.length) % cases.length;
    const example = cases[index];
    heatmap($("#sample"), example.pixels);
    $("#cursor").textContent = (index + 1) + " / " + cases.length;
    $("#previous").disabled = $("#next").disabled = cases.length === 1;
    const label = el("p", "Actual digit ");
    label.append(el("strong", example.label));
    const guess = el("p", "Prediction ");
    guess.append(el("strong", example.guess));
    $("#actual").replaceChildren(label, guess, el("p", "Model score " + modelScore(example.guesses[0].score)),
      el("p", "Test image #" + (example.id + 1)));
  }
  function filter(button, row, col) {
    matrix.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
    button?.setAttribute("aria-pressed", "true");
    $("#reset-filter").hidden = !button;
    $("#case-title").textContent = button ? "Actual " + row + " → predicted " + col : "All mistakes";
    cases = button ? samples.filter(s => s.label === row && s.guess === col) : errors;
    show(0);
  }
  matrix.append(el("span", "↘"));
  for (let d = 0; d < 10; d++) matrix.append(el("span", d));
  confusion.forEach((counts, row) => {
    matrix.append(el("span", row));
    counts.forEach((count, col) => {
      const btn = el("button", count || "·", row === col ? "hit" : "miss");
      btn.disabled = !count;
      btn.setAttribute("aria-pressed", "false");
      btn.title = "Actual " + row + ", predicted " + col + " (" + count + ")";
      btn.setAttribute("aria-label", btn.title);
      btn.addEventListener("click", () => filter(btn, row, col));
      matrix.append(btn);
    });
  });
  $("#previous").addEventListener("click", () => show(index - 1));
  $("#next").addEventListener("click", () => show(index + 1));
  $("#reset-filter").addEventListener("click", () => filter(null));
  filter(null);
}

async function read(name) {
  const response = await fetch(name + ".json");
  if (!response.ok) throw new Error("Missing " + name);
  return response.json();
}

async function start() {
  model = await read("model");
  bindDrawing();
  const [digits, metrics] = await Promise.all([read("digits"), read("metrics")]);
  showResults(evaluate(digits, model), metrics);
  if (location.hash === "#evaluation") $("#evaluation").scrollIntoView();
}
start().catch(error => {
  console.error(error);
  $("#failure").hidden = false;
  $("#failure").textContent = "Could not load the lab. Serve the docs folder over HTTP or refresh the page.";
  $("#explanation").textContent = "Evaluation unavailable.";
  if (!model) $("#verdict").textContent = "Unavailable";
});
