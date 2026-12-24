// node tools/record.mjs OUT_DIR: record the demo predicting walls, for the
// project page. Serves this checkout (model from web/demo/model), drives the robot
// a few steps in headless Firefox, presses Enter and saves canvas frames to
// OUT_DIR/frame_NNNN.png while the walls stream in. Turn them into a video with
//   ffmpeg -framerate 10 -i OUT_DIR/frame_%04d.png -vf "scale=600:-2" -pix_fmt yuv420p demo.mp4
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const [outDir] = process.argv.slice(2);
if (!outDir) throw new Error('usage: node tools/record.mjs OUT_DIR');
fs.mkdirSync(outDir, {recursive: true});

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const types = {'.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
               '.wasm': 'application/wasm', '.json': 'application/json',
               '.svg': 'image/svg+xml', '.mp3': 'audio/mpeg', '.onnx': 'application/octet-stream'};
const server = http.createServer((req, res) => {
  const file = path.join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404);
    return res.end('');
  }
  res.writeHead(200, {'Content-Type': types[path.extname(file)] ?? 'application/octet-stream'});
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

const browser = await puppeteer.launch({
  browser: 'firefox', headless: true, protocol: 'webDriverBiDi',
  executablePath: process.env.FIREFOX ?? '/Applications/Firefox.app/Contents/MacOS/firefox',
  protocolTimeout: 600000,
});
try {
  const page = await browser.newPage();
  await page.setViewport({width: 1100, height: 700});
  await page.goto(`http://127.0.0.1:${server.address().port}/index.html${process.env.QUERY ? '?' + process.env.QUERY : ''}`);
  const status = () => page.$eval('.status', (e) => e.textContent);
  const canvas = await page.waitForSelector('canvas');
  while (!/Press Enter/.test(await status())) await new Promise((r) => setTimeout(r, 200));
  // Load the model first, so the recording shows only the prediction.
  await page.focus('canvas');
  await page.keyboard.press('Enter');
  while (!/Predicted|Could not|failed/.test(await status())) await new Promise((r) => setTimeout(r, 500));
  let n = 0;
  const frame = async () => canvas.screenshot({path: path.join(outDir, `frame_${String(n++).padStart(4, '0')}.png`)});
  // Drive the robot a little, recording, then predict and record until done.
  const keys = (process.env.KEYS ?? 'ArrowUp ArrowUp ArrowUp ArrowRight ArrowRight ArrowRight ArrowDown').split(' ');
  for (const key of keys) {
    await page.keyboard.press(key);
    await frame();
  }
  await page.keyboard.press('Enter');
  while (!/^Predicted/.test(await status())) {
    await frame();
    await new Promise((r) => setTimeout(r, 100));
  }
  for (let i = 0; i < 15; i++) await frame();   // hold the end
  console.log(`${n} frames in ${outDir}; last status: ${await status()}`);
} finally {
  await browser.close();
  server.close();
}
