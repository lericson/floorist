import {loadConfig, loadWalls, lengthenSegments, isExternalWindow,
        getMidpoint, getRayLineIntersection, getFirstRayLineIntersection,
        getBbox, modelBase, fetchBytes, params, mapLink} from './lib.js';
import {visibleSegments} from './js/visible.js';
import {toWebSegments} from './js/model.js';

(async () =>
{

let screenSide = 600;

const app = new PIXI.Application();

await app.init({
    width: screenSide,
    height: screenSide,
    backgroundColor: 0xff00CC
});

document.body.appendChild(app.canvas);

const config = await loadConfig();
const {H, W, H_per_s, W_per_s, lidar, floorplans} = config;

// onnxruntime-web from vendor/onnxruntime-web/ if tools/fetch_ort.sh put it
// there, else from jsdelivr.
const ORT_VERSION = '1.31.1';
async function onnxruntimeBase() {
    const local = new URL('vendor/onnxruntime-web/', location.href).href;
    try {
        const resp = await fetch(local + 'VERSION', {cache: 'no-cache'});
        if (resp.ok && (await resp.text()).trim() === ORT_VERSION) return local;
    } catch (e) {}
    return `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
}

// The model runs behind js/runner.js's message interface; the page fetches its
// files, to show progress, and hands them over.
const status = document.querySelector('.status');
function setStatus(text) { if (status) status.textContent = text; }
const pending = new Map();  // id -> {resolve, reject, onWall, onProgress}
let nextId = 0;
function onReply(data) {
    const job = pending.get(data.id);
    if (!job) return;
    if (data.type === 'wall') job.onWall?.(data.segment);
    else if (data.type === 'progress') job.onProgress?.(data.tokens);
    else if (data.type === 'stage') setStatus(`Starting onnxruntime: ${data.text}…`);
    else if (data.type === 'error') { pending.delete(data.id); job.reject(new Error(data.message)); }
    else { pending.delete(data.id); job.resolve(data); }
}
// The model runs in a Web Worker (js/worker.js), so the page stays responsive
// while it decodes. If the worker fails to load the model within a minute, or
// with ?worker=0, it runs on the page, yielding to the browser every 50 ms so
// walls still appear as they are sampled.
let send, worker = null;
function runInWorker() {
    worker = new Worker(new URL('./js/worker.js', import.meta.url), {type: 'module'});
    worker.onmessage = ({data}) => onReply(data);
    // A worker that fails to start fails every request.
    worker.onerror = (e) => {
        e.preventDefault?.();
        const error = new Error(`model worker: ${e.message ?? 'failed to start'}`);
        for (const job of pending.values()) job.reject(error);
        pending.clear();
    };
    send = (message) => worker.postMessage(message);
}
async function runOnPage() {
    worker?.terminate();
    worker = null;
    for (const job of pending.values()) job.reject(new Error('moved to the page'));
    pending.clear();
    const {createRunner} = await import('./js/runner.js');
    const handle = createRunner(onReply, {yieldMs: 50});
    send = (message) => handle(message);
}
function call(message, handlers = {}) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
        pending.set(id, {resolve, reject, ...handlers});
        send({...message, id});
    });
}
const timeout = (ms) => new Promise((_, reject) => setTimeout(() => reject(new Error(`timed out after ${ms/1000} s`)), ms));

// The model (about 80 MB) is only downloaded when the first prediction asks
// for it, not when the page opens. A failed load is retried on the next try.
let modelReady = null;
function loadModel() {
    modelReady ??= loadModelNow().catch((e) => { modelReady = null; throw e; });
    return modelReady;
}
async function loadModelNow() {
    try {
        const sizes = {};
        const progress = () => {
            const loaded = Object.values(sizes).reduce((a, [l]) => a + l, 0);
            const total = Object.values(sizes).reduce((a, [, t]) => a + t, 0);
            setStatus(`Loading model: ${(loaded/1e6).toFixed(0)}` + (total ? ` of ${(total/1e6).toFixed(0)} MB` : ' MB'));
        };
        const names = ['encoder.onnx', 'decoder.onnx'];
        const bytes = await Promise.all(names.map((name) =>
            fetchBytes(modelBase + name, (l, t) => { sizes[name] = [l, t]; progress(); })));
        setStatus('Starting onnxruntime…');
        const files = Object.fromEntries(names.map((name, k) => [name, bytes[k]]));
        const load = {type: 'load', ortBase: await onnxruntimeBase(), webgpu: params.get('ep') === 'webgpu', config, files};
        let ep, where = 'in a worker';
        if (params.get('worker') !== '0') {
            runInWorker();
            try {
                ({ep} = await Promise.race([call(load), timeout(60000)]));
            } catch (e) {
                console.warn('could not load the model in a worker, loading it on the page:', e);
            }
        }
        if (!ep) {
            await runOnPage();
            where = 'on the page';
            ({ep} = await call(load));
        }
        setStatus(`Model loaded (${ep}, ${where}).`);
    } catch (e) {
        setStatus(`Could not load the model: ${e.message ?? e}`);
        throw e;
    }
}
setStatus('Press Enter to predict walls. The first prediction downloads the model (about 80 MB).');
const stepSize = 3*H_per_s/H;

const trueWalls = await loadWalls();
// Force walls to overlap by lengthening
lengthenSegments(trueWalls, 2.0);

// Figure out external windows
trueWalls.forEach((segment) => {
    if (segment.kind == 'window') {
        if (isExternalWindow(trueWalls, segment)) {
            segment.kind = 'extwindow';
        }
    }
});

// Add axis-aligned bounding box walls
const aabb = getBbox(trueWalls)
trueWalls.push({start: aabb.min, end: {x: aabb.max.x, y: aabb.min.y}, kind: 'bbox'});
trueWalls.push({start: aabb.min, end: {x: aabb.min.x, y: aabb.max.y}, kind: 'bbox'});
trueWalls.push({start: aabb.max, end: {x: aabb.max.x, y: aabb.min.y}, kind: 'bbox'});
trueWalls.push({start: aabb.max, end: {x: aabb.min.x, y: aabb.max.y}, kind: 'bbox'});

const startPosition = getMidpoint(...trueWalls);

const UNKNOWN  = 0;
const OCCUPIED = 1;
const FREE     = 2;
const WINDOW   = 3;

const colors = {black: 0x000000, blue: 0x0000FF, cyan: 0x00FFFF, darkgray: 0xA9A9A9, gray: 0x808080, green: 0x008000, lime: 0x00FF00, magenta: 0xFF00FF, orange: 0xFFA500, purple: 0x800080, red: 0xFF0000, slategray: 0x708090, white: 0xFFFFFF};

const labelColors = [colors.gray, colors.black, colors.white, colors.cyan];

PIXI.sound.add('bonk', {
    url: 'bonk.mp3',
    preload: true,
    singleInstance: true,
});

const stageSide = 1000;
app.stage.position.set(screenSide / 2, screenSide / 2);
app.stage.scale.set(screenSide / stageSide, screenSide / stageSide);

const screenToWorld = new PIXI.Container();
screenToWorld.scale.set(stageSide / W_per_s, stageSide / H_per_s);
app.stage.addChild(screenToWorld);

const hud = new PIXI.Container();
PIXI.Graphics.prototype.arrow = function(x, y, {stemLength, stemThick, hatLength, hatThick}) {
    this.moveTo(x, y);
    this.lineTo(x, y + stemThick/2);
    this.lineTo(x + stemLength, y + stemThick/2);
    this.lineTo(x + stemLength, y + hatThick/2);
    this.lineTo(x + stemLength + hatLength, y);
    this.lineTo(x + stemLength, y - hatThick/2);
    this.lineTo(x + stemLength, y - stemThick/2);
    this.lineTo(x, y - stemThick/2);
    this.closePath();
};

const arrow = {stemLength: 500, stemThick: 150, hatLength: 300, hatThick: 500, xOffset: 150};

const arrowGraphics = new PIXI.Graphics();
arrowGraphics.arrow(arrow.xOffset, 0, arrow);
arrowGraphics.fill({color: colors.darkgray});
arrowGraphics.stroke({color: 0, width: 30});

const arrowInstances = [{rotation: 0*Math.PI/2, key: 'ArrowRight'},
                        {rotation: 1*Math.PI/2, key: 'ArrowDown'},
                        {rotation: 2*Math.PI/2, key: 'ArrowLeft'},
                        {rotation: 3*Math.PI/2, key: 'ArrowUp'}];
const arrowContainer = new PIXI.Container();

for (const {rotation, key} of arrowInstances) {
    const g = arrowGraphics.clone();
    g.eventMode = 'static';
    g.cursor = 'pointer';
    g.rotation = rotation;
    g.on('pointerdown', () => { app.canvas.dispatchEvent(new KeyboardEvent('keydown', {key: key})); });
    arrowContainer.addChild(g);
}

arrowContainer.scale.set(0.15);
const arrowLength = (arrow.stemLength + arrow.hatLength + arrow.xOffset)*0.15;
arrowContainer.x = stageSide/2 - (10 + arrowLength);
arrowContainer.y = stageSide/2 - (10 + arrowLength);
hud.addChild(arrowContainer);

const generateButton = new PIXI.Container();
const generateGraphics = new PIXI.Graphics();
const generateText = new PIXI.Text({text: 'Predict Walls', style: {fontSize: 54}});
const pad = 20;
generateGraphics.rect(-pad, -pad, generateText.width+2*pad, generateText.height+2*pad);
generateGraphics.fill({color: colors.darkgray});
generateGraphics.stroke({color:0,width:10});
generateButton.addChild(generateGraphics);
generateButton.addChild(generateText);
generateButton.scale.set(0.5);
generateButton.x = -stageSide/2 + 20 ;
generateButton.y =  stageSide/2 - generateButton.height;
generateButton.eventMode = 'static';
generateButton.cursor = 'pointer';
generateButton.on('pointerdown', () => { app.canvas.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter'})); });
hud.addChild(generateButton);

app.stage.addChild(hud);

const map = new PIXI.Container();
map.position.set(-startPosition.x, -startPosition.y);
screenToWorld.addChild(map);

const robot = new PIXI.Container();
robot.position = startPosition;
robot.stepSize = stepSize;
map.addChild(robot);

const grid = [];

const occGrid = new PIXI.Container();
occGrid.position.set(-W_per_s / 2, -H_per_s / 2);
occGrid.scale.set(    W_per_s / W,  H_per_s / H);
robot.addChild(occGrid);

for (let i = 0; i < H; i++) {
    for (let j = 0; j < W; j++) {
        let tile = new PIXI.Graphics();
        tile.label = undefined;
        tile.x = j;
        tile.y = i;
        setTileLabel(tile, UNKNOWN);
        occGrid.addChild(tile);
        grid.push(tile);
    }
}

let robotSprite = new PIXI.Graphics();
robotSprite.circle(0, 0, 250); // A simple circle
robotSprite.fill(0xee66ee); // Red color for the robot
robot.addChild(robotSprite);

let scans = [];

const wallColors = {'wall': colors.red,
                    'window': colors.blue,
                    'extwindow': colors.magenta,
                    'liminal': colors.lime,
                    'bbox': colors.purple,
                    // Walls visible in the occupancy grid (the model's input) and its predictions.
                    'recovered': colors.slategray,
                    'predicted': colors.orange};

function redrawWalls() {
    const g = drawWalls.graphic;
    g.clear();
    if (drawWalls.enabled) {
        trueWalls.forEach((wall) => {
            g.moveTo(wall.start.x, wall.start.y);
            g.lineTo(wall.end.x,   wall.end.y);
            g.stroke({color: wallColors[wall.kind], ...drawWalls.strokeStyle});
        });
    }
}

let drawTraj = {enabled: true, strokeStyle: {width: 100, join: 'round', color: 0xcc44cc}};
drawTraj.graphics = new PIXI.Graphics();
map.addChild(drawTraj.graphics);

let drawCompl = {enabled: true,
                 walls: {strokeStyle: {width: 50, join: 'round'}},
                 circle: {radius: 200, fillStyle: {color: colors.green}}};
drawCompl.graphics = new PIXI.Graphics();
map.addChild(drawCompl.graphics);

let drawScan = {enabled: true, mode: 'disk', strokeStyle: {width: 30, color: 0x4444cc}, fillStyle: {color: 0x4444cc, alpha: 0.3}};
drawScan.graphics = new PIXI.Graphics();
map.addChild(drawScan.graphics);

let drawPoints = {enabled: false, radius: 20, strokeStyle: {width: 30, color: 0x4444cc}};
drawPoints.graphics = new PIXI.Graphics();
map.addChild(drawPoints.graphics);

// Only enable wall drawing for debugging.
let drawWalls = {enabled: false, strokeStyle: {width: 50}};
drawWalls.graphic = new PIXI.Graphics();
map.addChild(drawWalls.graphic);
redrawWalls();

// Global counter of number of changed tile labels
var numChangedTiles = 0;

function getSelectedWalls() {
    const useTrueWalls = document.querySelector('input[name=use_true_walls]:checked')?.value === 'yes';
    return useTrueWalls ? trueWalls : predictedWalls;
}

function castRays(position) {

    const occlusions = getSelectedWalls().filter(({kind}) => (kind != 'window'));

    const scan = {
        position: {...position},
        rays: Array.from({length: lidar.numRays}, (_, i) => {
            const rayAngle = lidar.angleStart + i * (lidar.angleEnd - lidar.angleStart) / lidar.numRays;
            const ray = {x: position.x, dX: Math.cos(rayAngle),
                         y: position.y, dY: Math.sin(rayAngle)};

            let xs = occlusions.map(s => ({r: getRayLineIntersection(ray, s), ...s})).filter(({r}) => (1e-5 < r));
            let x = xs.reduce((prev, curr) => (curr.r < prev?.r) ? curr : prev, {r: lidar.range});
            const isHit = x.r < lidar.range;
            const isWindow = x.kind == 'extwindow';
            const label = isHit ? (isWindow ? WINDOW : OCCUPIED) : FREE;
            const point = {x: ray.x + x.r * ray.dX,
                           y: ray.y + x.r * ray.dY};

            return {point, label};
        }),
    };

    scans.push(scan);

    grid.forEach((tile) => setTileLabel(tile, UNKNOWN));

    scans.forEach(({position, rays}) => rays.forEach((ray) => {
        ray.numChangedTiles = 0;
        if (ray.point) {
            numChangedTiles = 0;
            markTilesByPathTrace({start: position, end: ray.point}, FREE);
            ray.numChangedTiles += numChangedTiles;
        }
    }));

    scans.forEach(({rays}) => rays.forEach((ray) => {
        const {point, label} = ray;
        if (label != FREE) {
            numChangedTiles = 0;
            markTileByMapPoint(point, label);
            ray.numChangedTiles += numChangedTiles;
        }
    }));

    if (drawTraj.enabled) {
        const g = drawTraj.graphics;
        g.clear();
        scans.forEach(({position}, i) => {
            g[(i == 0) ? 'moveTo' : 'lineTo'](position.x, position.y);
        });
        g.stroke(drawTraj.strokeStyle);
    }

    if (drawScan.enabled) {
        const g = drawScan.graphics;
        g.clear();
        if (drawScan.mode == 'disk') {
            scan.rays.forEach(({point}, i) => {
                g[(i == 0) ? 'moveTo' : 'lineTo'](point.x, point.y);
            });
        } else if (drawScan.mode == 'rays') {
            scan.rays.forEach(({point}) => {
                g.moveTo(position.x, position.y);
                g.lineTo(point.x, point.y);
            });
        }
        g.fill(drawScan.fillStyle);
        g.stroke(drawScan.strokeStyle);
    }

    if (drawPoints.enabled) {
        const g = drawPoints.graphics;
        g.clear();
        scans.forEach(({rays}) => rays.forEach(({point}) => {
            g.circle(point.x, point.y, drawPoints.radius);
        }));
        //g.fill(drawPoints.fillStyle);
        g.stroke(drawPoints.strokeStyle);
    }

    scan.rays = scan.rays.filter(({numChangedTiles}) => 0 < numChangedTiles);
}

function transformMapToTile(point) {
    const {x, y} = occGrid.toLocal(map.toGlobal(point));
    return {i: y, j: x};
}

function markTileByMapPoint(point, label) {
    const tilePoint = transformMapToTile(point);
    return markTile(tilePoint.i, tilePoint.j, label);
}

function markTile(i_, j_, label) {
    const i = Math.floor(i_);
    const j = Math.floor(j_);
    if (0 <= i && i < H && 0 <= j && j < W) {
        const tile = grid[W*i + j];
        return setTileLabel(tile, label);
    }
    return undefined;
}

function setTileLabel(tile, label) {
    if (tile.label != label) {
        const oldLabel = tile.label;
        tile.label = label;
        tile.clear();
        tile.rect(0, 0, 1, 1);
        tile.fill(labelColors[label]);
        numChangedTiles++;
        return oldLabel;
    }
    return label;
}

function markTilesByPathTrace({start, end}, label) {

    const p0 = transformMapToTile(start);
    const p1 = transformMapToTile(end);

    const r0 = p0.i, r1 = p1.i;
    const c0 = p0.j, c1 = p1.j;

    const eps = 1e-9;
    const dr = r1 - r0;
    const dc = c1 - c0;

    const step_r = (0 < dr) ? 1 + eps : -eps;
    const step_c = (0 < dc) ? 1 + eps : -eps;

    let r = r0, c = c0;

    markTile(r0, c0, label);

    while (true) {

        let rl = Math.floor(r) + step_r;
        let cl = Math.floor(c) + step_c;

        /**
         * find where line from p0 to p1 intersects line (rl, cl) for a
         * constant rl. first line is defined x = p0 + t·v with v = p1 - p0 and
         * scalar 0 <= t <= 1. find cl for intersection,
         *   p0 + t·v = (rl, cl) - p0
         *        t·v = (rl - r0, cl - c0)
         *       t = (rl - r0) / dr
         *       t = (cl - c0) / dc
         * now equate two expr for t, solve for cl
         *  (rl - r0) / dr = (cl - c0) / dc
         *  dc / dr * (rl - r0) + c0 = cl
         */
        let rhorz = rl;
        let thorz = (rl - r0) / dr;
        let chorz = dc * thorz + c0;

        // similar argument but let cl be constant and solve for rl.
        let cvert = cl;
        let tvert = (cl - c0) / dc;
        let rvert = dr * tvert + r0;

        if (0.0 <= thorz && thorz <= 1.0 && thorz < tvert) {
            r = rhorz;
            c = chorz;
        } else if (0.0 <= tvert && tvert <= 1.0) {
            r = rvert;
            c = cvert;
        } else {
            break
        }

        markTile(r, c, label);

    }

    markTile(r1, c1, label);

}

// Tile labels to floorist.lisa.occupancy_grid.OccupancyGrid codes.
const labelCodes = [0, 2, 1, 6];

function gridmapCodes() {
    const g = new Uint8Array(H*W);
    for (let k = 0; k < H*W; k++)
        g[k] = labelCodes[grid[k].label];
    return g;
}

// Predict walls around the robot, drawing each as soon as it is sampled.
async function doCompletion() {

    if (!drawCompl.enabled)
        return;

    if (predicting) {
        setStatus('Already predicting; wait for it to finish.');
        return;
    }

    const {x, y} = robot.position;
    const g = drawCompl.graphics;
    const draw = (walls) => {
        lengthenSegments(walls, 2.0);
        for (const wall of walls) {
            wall.start.x += x; wall.start.y += y;
            wall.end.x += x; wall.end.y += y;
            g.moveTo(wall.start.x, wall.start.y);
            g.lineTo(wall.end.x, wall.end.y);
            g.stroke({color: wallColors[wall.kind], ...drawCompl.walls.strokeStyle});
        }
        predictedWalls.push(...walls);
    };

    predicting = true;
    const inputs = controls.querySelectorAll('input');
    for (const input of inputs)
        input.setAttribute('disabled', '');

    try {
        g.clear();
        g.circle(x, y, drawCompl.circle.radius);
        g.fill(drawCompl.circle.fillStyle);
        predictedWalls = [];

        await loadModel();
        const gridmap = gridmapCodes();
        const visible = visibleSegments(gridmap, config.model);
        const maxVisible = config.model.max_num_context_segments;
        // The model takes at most maxVisible visible walls; they are sorted
        // nearest first, so the farthest are left out.
        const note = (maxVisible < visible.length) ? ` (using the nearest ${maxVisible} of ${visible.length} visible walls)` : '';
        draw(toWebSegments(visible, 'recovered'));

        const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
        const options = {topP: clip(Number(controls.elements.top_p.value), 0.0, 1.0),
                         temp: clip(Number(controls.elements.temp.value), 1e-4, 100.0)};
        const t0 = performance.now();
        const rate = (n) => `${(n/((performance.now() - t0)/1000)).toFixed(1)} tokens/s`;
        setStatus('Predicting…' + note);
        const {walls, tokens} = await call(
            {type: 'predict', gridmap, visible, options},
            {onWall: (segment) => draw(toWebSegments([segment], 'predicted')),
             onProgress: (n) => setStatus(`Predicting: ${n} tokens, ${rate(n)}` + note)});
        setStatus(`Predicted ${walls} walls (${tokens} tokens, ${rate(tokens)}).` + note);
    } catch (e) {
        setStatus(`Prediction failed: ${e.message ?? e}`);
        throw e;
    } finally {
        predicting = false;
        for (const input of inputs)
            input.removeAttribute('disabled');
    }

}

let predicting = false;
var predictedWalls = [];

document.addEventListener('fullscreenchange', () => {
    let s;
    if (document.fullscreenElement) {
        s = Math.min(window.innerWidth, window.innerHeight);
    } else {
        s = screenSide;
    }
    app.stage.position.set(s / 2, s / 2);
    app.stage.scale.set(s / stageSide, s / stageSide);
    app.renderer.resize(s, s);
});

app.canvas.addEventListener('keydown', (e) => {
    let dX = 0, dY = 0;

    let {x, y} = robot.position;

    const parts = {C: e.ctrlKey, M: e.metaKey, A: e.altKey, S: e.shiftKey};
    parts[e.key] = true;
    const keyName = Object.entries(parts).filter(([k, v]) => v).map(([k, v]) => k).join('-');
    switch (keyName) {
        case "k": case "ArrowUp":    dY = -1; break;
        case "j": case "ArrowDown":  dY = +1; break;
        case "h": case "ArrowLeft":  dX = -1; break;
        case "l": case "ArrowRight": dX = +1; break;
        case "Enter": doCompletion(); break;
        case "r": scans.length = 0; break;
        case "f": app.canvas.requestFullscreen(); break;
        default: return;
    }

    e.preventDefault();

    if (dX != 0 || dY != 0) {
        const ray = {x, dX: dX,
                     y, dY: dY};

        const range = getFirstRayLineIntersection(ray, getSelectedWalls());
        if (range < robot.stepSize) {
            if (!PIXI.sound.isPlaying('bonk'))
                PIXI.sound.play('bonk');
            console.warn('bonk');
            return;
        }

        x += dX*robot.stepSize;
        y += dY*robot.stepSize;
        robot.position.x =  x;
        robot.position.y =  y;
        map.position.x   = -x;
        map.position.y   = -y;
    }

    castRays({x: x, y: y});

});

castRays({x: robot.position.x, y: robot.position.y});

const controls = document.querySelector('.controls');

controls.addEventListener('submit', (ev) => {
    doCompletion();
    ev.preventDefault();
    app.canvas.focus();
});

controls.addEventListener('change', (ev) => {
    controls.querySelectorAll('output[for]').forEach((outputElement) => {
        const forElement = controls.querySelector(`[name="${outputElement.htmlFor.value}"]`);
        outputElement.textContent = forElement?.value;
    });
});

controls.dispatchEvent(new Event('change'));

// After using a control, give the keys back to the robot.
for (const form of document.querySelectorAll('form'))
    form.addEventListener('change', () => app.canvas.focus());

// Map links keep the other parameters (?model=, ?ep=).
for (const a of document.querySelectorAll('a[data-map]'))
    a.href = mapLink(a.dataset.map);

app.canvas.setAttribute('tabindex', '0');
app.canvas.setAttribute('role', 'application');
app.canvas.setAttribute('aria-label', 'Robot in a floor plan. Arrow keys move the robot, Enter predicts walls.');
app.canvas.focus();
app.canvas.addEventListener('click', () => app.canvas.focus());

document.addEventListener('keydown', (ev) => {
    if (ev.target === document.body) {
        const newEv = new KeyboardEvent(ev.type, ev);
        app.canvas.dispatchEvent(newEv);
        if (newEv.defaultPrevented) {
            app.canvas.focus();
            ev.preventDefault();
        }
    }
});

window.flooristWeb = {app, grid, lidar, numWalls: () => predictedWalls.length, predicting: () => predicting};

})();
