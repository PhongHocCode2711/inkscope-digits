import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { createServer } from "node:http";
import assert from "node:assert/strict";

const { chromium } = createRequire(import.meta.url)("playwright");
const live = process.argv.includes("--live");
const files = new Set(["index.html", "app.js", "styles.css", "mark.svg", "network.js", "digits.json", "metrics.json", "model.json"]);
const types = { html: "text/html", js: "text/javascript", css: "text/css", svg: "image/svg+xml", json: "application/json" };
const server = createServer(async (req, res) => {
  const file = req.url.slice(1).split("?")[0] || "index.html";
  if (!files.has(file)) return res.writeHead(404).end();
  try {
    const body = await readFile(new URL("../docs/" + file, import.meta.url));
    res.writeHead(200, { "Content-Type": types[file.split(".").pop()] + "; charset=utf-8" });
    res.end(body);
  } catch {
    res.writeHead(500).end();
  }
});

const browser = await chromium.launch(process.env.CHROME ? { channel: "chrome" } : {});
try {
  if (!live) await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const url = live ? "https://phonghoccode2711.github.io/inkscope-digits/" : "http://127.0.0.1:" + server.address().port + "/";
  for (const width of [1280, 390, 320]) {
    const page = await browser.newPage({ viewport: { width, height: width === 1280 ? 810 : 844 } });
    const errors = [];
    page.setDefaultTimeout(9000);
    page.on("pageerror", error => errors.push(error.message));
    page.on("response", res => { if (res.status() >= 400) errors.push(res.url()); });
    await page.goto(url);
    await run(page, width);
    assert.deepEqual(errors, []);
    await checkWidth(page);
    await page.close();
    console.log("PASS inkscope-digits", width, live ? "live" : "local");
  }
} finally {
  await browser.close();
  if (server.listening) server.close();
}

async function checkWidth(page) {
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Horizontal overflow");
}

async function capture(page, name) {
  const { width } = page.viewportSize();
  if (!process.argv.includes("--screenshots") || width === 320) return;
  const path = fileURLToPath(new URL("../screenshots/" + name + (width === 390 ? "-mobile" : "") + ".png", import.meta.url));
  await page.mouse.move(0, 0);
  if (name === "matrix") await page.locator("#evaluation").screenshot({ path, animations: "disabled" });
  else await page.screenshot({ path, animations: "disabled" });
}

async function run(page) {
  const text = sel => page.locator(sel).innerText();
  await page.waitForSelector("#explorer:not([hidden])");
  await page.waitForFunction(() => document.querySelector("#best").textContent === "2");
  await checkWidth(page);
  await capture(page, "drawing");
  assert.equal(await text("#accuracy"), "96.05%");
  assert.equal(await text("#error-count"), "71");
  for (const n of [0, 2, 3, 6, 7]) {
    await page.click('#examples [value="' + n + '"]');
    await page.waitForFunction(digit => document.querySelector("#best").textContent === digit, String(n));
  }
  await page.click("#clear");
  await page.waitForFunction(() => document.querySelector("#best").textContent === "–");
  const rect = await page.locator("#pad").boundingBox();
  const move = (x, y) => page.mouse.move(rect.x + x * rect.width, rect.y + y * rect.height, { steps: 8 });
  await move(0.36, 0.30);
  await page.mouse.down();
  await move(0.63, 0.30);
  await move(0.42, 0.70);
  await page.mouse.up();
  await page.waitForFunction(() => document.querySelector("#best").textContent !== "–");
  assert.equal(await text("#best"), "7");
  await page.click("#undo");
  await page.waitForFunction(() => document.querySelector("#best").textContent === "–");
  await page.click('nav a[href="#evaluation"]');
  await page.getByRole("button", { name: "Actual 8, predicted 1 (11)", exact: true }).click();
  assert.equal(await text("#cursor"), "1 / 11");
  await page.click("#previous");
  assert.equal(await text("#cursor"), "11 / 11");
  await page.click("#next");
  assert.equal(await text("#cursor"), "1 / 11");
  await page.locator("#evaluation").evaluate(e => e.scrollIntoView());
  await capture(page, "matrix");
  await page.click("#reset-filter");
  assert.equal(await text("#cursor"), "1 / 71");
  await page.click("summary");
  await checkWidth(page);
}
