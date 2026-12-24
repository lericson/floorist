// node test/e2e.mjs [wasm|webgpu]: open the demo in headless Firefox (puppeteer-core over
// WebDriver BiDi), wait for the model, drive the robot, predict walls and
// save a screenshot. Needs web/demo/model (python -m floorist.onnx_export web/demo/model)
// and Firefox; FIREFOX=/path/to/firefox overrides the default location.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const types = {'.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
               '.wasm': 'application/wasm', '.json': 'application/json',
               '.svg': 'image/svg+xml', '.mp3': 'audio/mpeg', '.onnx': 'application/octet-stream'};
const server = http.createServer((req, res) => {
  if (process.env.LOG_REQUESTS) console.log(`[server] ${req.method} ${req.url}`);
  const file = path.join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(file.endsWith('/') ? 200 : 404);
    return res.end(file.endsWith('/') ? fs.readFileSync(path.join(root, 'index.html')) : '');
  }
  res.writeHead(200, {'Content-Type': types[path.extname(file)] ?? 'application/octet-stream',
                      'Content-Length': fs.statSync(file).size});
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
// URL=https://... tests a deployed copy instead of this checkout.
const url = process.env.URL ?? `http://127.0.0.1:${server.address().port}/index.html`;

const browser = await puppeteer.launch({
  browser: 'firefox', headless: true, protocol: 'webDriverBiDi',
  executablePath: process.env.FIREFOX ?? '/Applications/Firefox.app/Contents/MacOS/firefox',
  protocolTimeout: 600000,
});
const errors = [];
try {
  const page = await browser.newPage();
  page.on('console', (msg) => {
    // onnxruntime logs its warnings as errors.
    if (msg.type() === 'error' && !msg.text().includes('W:onnxruntime')) errors.push(msg.text());
    if (msg.type() !== 'log' || process.env.VERBOSE) console.log(`[page ${msg.type()}] ${msg.text()}`);
  });
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.setViewport({width: 1100, height: 700});
  // node test/e2e.mjs [wasm|webgpu]; QUERY=worker=0 adds parameters.
  const query = new URLSearchParams(process.env.QUERY ?? '');
  if (process.argv[2]) query.set('ep', process.argv[2]);
  await page.goto(url + (query.size ? `?${query}` : ''));
  const status = () => page.$eval('.status', (e) => e.textContent);
  // Poll from here: a long waitForFunction is one protocol call over BiDi.
  async function waitStatus(re, timeout) {
    const t0 = Date.now();
    let last;
    while (Date.now() - t0 < timeout) {
      const s = await status();
      if (s !== last) console.log(`  ${((Date.now() - t0)/1000).toFixed(1)} s: ${last = s}`);
      if (re.test(s)) return s;
      await new Promise((r) => setTimeout(r, 1000));
    }
    throw new Error(`timed out waiting for ${re}`);
  }
  let t0 = Date.now();
  // Nothing is downloaded until the first prediction asks for the model.
  await waitStatus(/Press Enter/, 60000);
  await page.focus('canvas');
  for (const key of ['ArrowRight', 'ArrowRight', 'ArrowUp', 'ArrowUp', 'ArrowLeft'])
    await page.keyboard.press(key);
  const walls = () => page.evaluate(() => window.flooristWeb.numWalls());
  t0 = Date.now();
  await page.keyboard.press('Enter');
  // The first Enter loads the model, then predicts; walls must appear while
  // the prediction is still running.
  if (/Could not/.test(await waitStatus(/Predicting: [1-9]\d* tokens|Could not/,
                                        Number(process.env.LOAD_TIMEOUT ?? 600)*1000 + 900000)))
    throw new Error(await status());
  const midWalls = await walls();
  await page.screenshot({path: path.join(root, 'test', 'e2e-streaming.png')});
  await waitStatus(/Predicted \d+ walls/, 900000);
  const endWalls = await walls();
  console.log(`walls drawn mid-prediction: ${midWalls}, at the end: ${endWalls}`);
  if (!(0 < midWalls && midWalls < endWalls)) throw new Error('walls were not drawn while predicting');
  await page.screenshot({path: path.join(root, 'test', 'e2e.png')});
  console.log('screenshots: test/e2e-streaming.png, test/e2e.png');

  // MEMORY=N: N more rounds of moving and predicting, printing the browser's
  // resident memory after each (to look for leaks).
  for (let round = 0; round < Number(process.env.MEMORY ?? 0); round++) {
    for (const key of ['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp']) await page.keyboard.press(key);
    await page.keyboard.press('Enter');
    await new Promise((r) => setTimeout(r, 500));
    while (await page.evaluate(() => window.flooristWeb.predicting())) await new Promise((r) => setTimeout(r, 500));
    const {execSync} = await import('node:child_process');
    const rss = execSync(`ps -o rss= -p $(pgrep -d, -f 'puppeteer_dev_firefox_profile' || echo 1)`).toString()
      .trim().split(/\s+/).map(Number).reduce((a, b) => a + b, 0);
    console.log(`round ${round + 1}: ${await status()}  Firefox RSS ${(rss/1024).toFixed(0)} MB`);
  }
} finally {
  await browser.close();
  server.close();
}
if (errors.length) {
  console.log(`${errors.length} page errors`);
  process.exit(1);
}
