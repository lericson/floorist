// node test/e2e.mjs [wasm|webgpu]: open the demo in headless Firefox (puppeteer-core over
// WebDriver BiDi), wait for the model, drive the robot, predict walls and
// save a screenshot. Needs demo/model (python -m floorist.onnx_export demo/model)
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
const url = `http://127.0.0.1:${server.address().port}/index.html`;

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
  await page.goto(url + (process.argv[2] ? `?ep=${process.argv[2]}` : ''));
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
  if (/Could not/.test(await waitStatus(/Model loaded|Could not/, 600000)))
    throw new Error(await status());
  await page.focus('canvas');
  for (const key of ['ArrowRight', 'ArrowRight', 'ArrowUp', 'ArrowUp', 'ArrowLeft'])
    await page.keyboard.press(key);
  t0 = Date.now();
  await page.keyboard.press('Enter');
  await waitStatus(/Predicted \d+ walls/, 900000);
  await page.screenshot({path: path.join(root, 'test', 'e2e.png')});
  console.log('screenshot: test/e2e.png');
} finally {
  await browser.close();
  server.close();
}
if (errors.length) {
  console.log(`${errors.length} page errors`);
  process.exit(1);
}
