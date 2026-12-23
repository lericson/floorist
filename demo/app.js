import {loadConfig, loadWalls, lengthenSegments, isExternalWindow,
        getMidpoint, getRayLineIntersection, getFirstRayLineIntersection,
        getBbox, norm2, normSqr2, modelBase, fetchBytes, params} from './lib.js';
import {visibleSegments} from './js/visible.js';
import {FlooristModel, toWebSegments} from './js/model.js';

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
function loadScript(src) {
    return new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = src;
        script.onload = resolve;
        script.onerror = () => reject(new Error(`could not load ${src}`));
        document.head.appendChild(script);
    });
}

// The model loads in the background; predictions wait for it.
const status = document.querySelector('.status');
function setStatus(text) { if (status) status.textContent = text; }
const modelReady = (async () => {
    const sizes = {};
    const progress = () => {
        const loaded = Object.values(sizes).reduce((a, [l]) => a + l, 0);
        const total = Object.values(sizes).reduce((a, [, t]) => a + t, 0);
        setStatus(`Loading model: ${(loaded/1e6).toFixed(0)}` + (total ? ` of ${(total/1e6).toFixed(0)} MB` : ' MB'));
    };
    const source = async (name) => {
        const bytes = await fetchBytes(modelBase + name, (l, t) => { sizes[name] = [l, t]; progress(); });
        // Creating the session also fetches onnxruntime's WebAssembly binary the first time.
        setStatus(`Starting onnxruntime (${name})…`);
        return bytes;
    };
    // ?ep=webgpu tries WebGPU. WebAssembly is the default: in headless Firefox
    // it was 6x faster per token and loaded in seconds rather than minutes.
    const webgpu = params.get('ep') === 'webgpu';
    const providers = webgpu ? [['webgpu'], ['wasm']] : [['wasm']];
    setStatus('Loading onnxruntime…');
    const ortBase = await onnxruntimeBase();
    await loadScript(ortBase + (webgpu ? 'ort.all.min.js' : 'ort.wasm.min.js'));
    ort.env.wasm.wasmPaths = ortBase;
    let lastError;
    for (const executionProviders of providers) {
        try {
            const t0 = performance.now();
            const model = await FlooristModel.load(ort, config, source, {executionProviders});
            console.log(`model loaded with ${executionProviders} in ${((performance.now() - t0)/1000).toFixed(1)} s`);
            setStatus(`Model loaded (${executionProviders[0]}). Press Enter to predict walls.`);
            return model;
        } catch (e) {
            console.warn('could not load the model with', executionProviders, e);
            lastError = e;
        }
    }
    setStatus(`Could not load the model: ${lastError}`);
    throw lastError;
})();
const stepSize = 3*H_per_s/H;

const trueWalls = await loadWalls();
lengthenSegments(trueWalls, 2.0);

// Force walls to overlap by lengthening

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
console.log({startPosition});

const UNKNOWN  = 0;
const OCCUPIED = 1;
const FREE     = 2;
const WINDOW   = 3;

const colors = {aliceblue: 0xF0F8FF, antiquewhite: 0xFAEBD7, aqua: 0x00FFFF, aquamarine: 0x7FFFD4, azure: 0xF0FFFF, beige: 0xF5F5DC, bisque: 0xFFE4C4, black: 0x000000, blanchedalmond: 0xFFEBCD, blue: 0x0000FF, blueviolet: 0x8A2BE2, brown: 0xA52A2A, burlywood: 0xDEB887, cadetblue: 0x5F9EA0, chartreuse: 0x7FFF00, chocolate: 0xD2691E, coral: 0xFF7F50, cornflowerblue: 0x6495ED, cornsilk: 0xFFF8DC, crimson: 0xDC143C, cyan: 0x00FFFF, darkblue: 0x00008B, darkcyan: 0x008B8B, darkgoldenrod: 0xB8860B, darkgray: 0xA9A9A9, darkgreen: 0x006400, darkgrey: 0xA9A9A9, darkkhaki: 0xBDB76B, darkmagenta: 0x8B008B, darkolivegreen: 0x556B2F, darkorange: 0xFF8C00, darkorchid: 0x9932CC, darkred: 0x8B0000, darksalmon: 0xE9967A, darkseagreen: 0x8FBC8F, darkslateblue: 0x483D8B, darkslategray: 0x2F4F4F, darkslategrey: 0x2F4F4F, darkturquoise: 0x00CED1, darkviolet: 0x9400D3, deeppink: 0xFF1493, deepskyblue: 0x00BFFF, dimgray: 0x696969, dimgrey: 0x696969, dodgerblue: 0x1E90FF, firebrick: 0xB22222, floralwhite: 0xFFFAF0, forestgreen: 0x228B22, fuchsia: 0xFF00FF, gainsboro: 0xDCDCDC, ghostwhite: 0xF8F8FF, gold: 0xFFD700, goldenrod: 0xDAA520, gray: 0x808080, green: 0x008000, greenyellow: 0xADFF2F, grey: 0x808080, honeydew: 0xF0FFF0, hotpink: 0xFF69B4, indianred: 0xCD5C5C, indigo: 0x4B0082, ivory: 0xFFFFF0, khaki: 0xF0E68C, lavender: 0xE6E6FA, lavenderblush: 0xFFF0F5, lawngreen: 0x7CFC00, lemonchiffon: 0xFFFACD, lightblue: 0xADD8E6, lightcoral: 0xF08080, lightcyan: 0xE0FFFF, lightgoldenrodyellow: 0xFAFAD2, lightgray: 0xD3D3D3, lightgreen: 0x90EE90, lightgrey: 0xD3D3D3, lightpink: 0xFFB6C1, lightsalmon: 0xFFA07A, lightseagreen: 0x20B2AA, lightskyblue: 0x87CEFA, lightslategray: 0x778899, lightslategrey: 0x778899, lightsteelblue: 0xB0C4DE, lightyellow: 0xFFFFE0, lime: 0x00FF00, limegreen: 0x32CD32, linen: 0xFAF0E6, magenta: 0xFF00FF, maroon: 0x800000, mediumaquamarine: 0x66CDAA, mediumblue: 0x0000CD, mediumorchid: 0xBA55D3, mediumpurple: 0x9370DB, mediumseagreen: 0x3CB371, mediumslateblue: 0x7B68EE, mediumspringgreen: 0x00FA9A, mediumturquoise: 0x48D1CC, mediumvioletred: 0xC71585, midnightblue: 0x191970, mintcream: 0xF5FFFA, mistyrose: 0xFFE4E1, moccasin: 0xFFE4B5, navajowhite: 0xFFDEAD, navy: 0x000080, oldlace: 0xFDF5E6, olive: 0x808000, olivedrab: 0x6B8E23, orange: 0xFFA500, orangered: 0xFF4500, orchid: 0xDA70D6, palegoldenrod: 0xEEE8AA, palegreen: 0x98FB98, paleturquoise: 0xAFEEEE, palevioletred: 0xDB7093, papayawhip: 0xFFEFD5, peachpuff: 0xFFDAB9, peru: 0xCD853F, pink: 0xFFC0CB, plum: 0xDDA0DD, powderblue: 0xB0E0E6, purple: 0x800080, rebeccapurple: 0x663399, red: 0xFF0000, rosybrown: 0xBC8F8F, royalblue: 0x4169E1, saddlebrown: 0x8B4513, salmon: 0xFA8072, sandybrown: 0xF4A460, seagreen: 0x2E8B57, seashell: 0xFFF5EE, sienna: 0xA0522D, silver: 0xC0C0C0, skyblue: 0x87CEEB, slateblue: 0x6A5ACD, slategray: 0x708090, slategrey: 0x708090, snow: 0xFFFAFA, springgreen: 0x00FF7F, steelblue: 0x4682B4, tan: 0xD2B48C, teal: 0x008080, thistle: 0xD8BFD8, tomato: 0xFF6347, turquoise: 0x40E0D0, violet: 0xEE82EE, wheat: 0xF5DEB3, white: 0xFFFFFF, whitesmoke: 0xF5F5F5, yellow: 0xFFFF00, yellowgreen: 0x9ACD32};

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
//const leftArrow = new PIXI.Text({text: 'Up', style: {fontSize: 80}});
//leftArrow.scale.set(0.5);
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

//hud.x = stageSide/2 - (10 + arrowLength);
//hud.y = stageSide/2 - (10 + arrowLength);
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
                    'recovered': colors.orange,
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

const maxScanRenderDistanceSqr = Math.pow(norm2({x: W_per_s, y: H_per_s}) + lidar.range, 2);

function getSelectedWalls() {
    const useTrueWalls = document.querySelector('input[name=use_true_walls]:checked')?.value === 'yes';
    return useTrueWalls ? trueWalls : predictedWalls;
}

function castRays(position) {

    scans.forEach((scan) => { scan.dSqr = normSqr2(scan.position, position); });

    let nearestScan = scans.reduce((prev, scan) => {
        return scan.dSqr < prev.dSqr ? scan : prev;
    }, {dSqr: Infinity});

    const occlusions = getSelectedWalls().filter(({kind}) => (kind != 'window'));

    console.log(`${occlusions.length} occlusions`);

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

    //const nearestScans = scans.filter(({dSqr}) => dSqr < maxScanRenderDistanceSqr);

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
            //console.log(rhorz, chorz, thorz, dr);
            //console.log(rvert, cvert, tvert);
            break
        }

        markTile(r, c, label);

    }

    markTile(r1, c1, label);

}

function tilesToString() {
    //const glyphs = ' ▘▝▀▖▌▛▗▚▐▄▙▟█';
    let result = 'TILE MAP\n';
    for (let i = 0; i < H; i++) {
        for (let j = 0; j < W; j++) {
            const tile = grid[W*i + j];
            result += '*@ W'[tile.label]; // + ' ';
        }
        result += '\n';
    }
    return result;
}

function postJson(path, obj, options) {
    options = (options === undefined) ? {} : options;
    return fetch(path, {
        method: 'POST',
        body: JSON.stringify(obj),
        ...options,
        headers: {'Content-Type': 'application/json', ...options.headers},
    });
}

function getFormActionURL(form) {
    let baseURL = form.action || window.location.pathname;
    let queryString = [];

    if (form.method.toLowerCase() === 'get') {
        for (const element of form.elements) {
            if (element.name && element.value) {
                queryString.push(`${encodeURIComponent(element.name)}=${encodeURIComponent(element.value)}`);
            }
        }
    }

    if (queryString.length > 0) {
        baseURL += '?' + queryString.join('&');
    }

    return baseURL;
}

// Tile labels to floorist.lisa.occupancy_grid.OccupancyGrid codes, as
// web.py's symbols do for tilesToString().
const labelCodes = [0, 2, 1, 6];

function gridmapCodes() {
    const g = new Uint8Array(H*W);
    for (let k = 0; k < H*W; k++)
        g[k] = labelCodes[grid[k].label];
    return g;
}

// What web.py's /generate.json returned, computed here.
async function predictWalls(model) {
    const gridmap = gridmapCodes();
    const visible = visibleSegments(gridmap, model.cfg);
    const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
    const topP = clip(Number(controls.elements.top_p.value), 0.0, 1.0);
    const temp = clip(Number(controls.elements.temp.value), 1e-4, 100.0);
    let steps = 0;
    const t0 = performance.now();
    const rate = () => `${(steps/((performance.now() - t0)/1000)).toFixed(1)} tokens/s`;
    const walls = await model.predict(gridmap, visible, {
        topP, temp, onStep: () => { if (++steps % 20 == 0) setStatus(`Predicting: ${steps} tokens, ${rate()}`); }});
    setStatus(`Predicted ${walls.length} walls (${steps} tokens, ${rate()}).`);
    return {recovered: toWebSegments(visible, 'recovered'),
            walls: toWebSegments(walls, 'predicted')};
}

var completionSem = 1;
var predictedWalls = [];

async function doCompletion() {

    if (!drawCompl.enabled)
        return

    if (completionSem < 1) {
        alert('You have already sent a completion request, please wait for it to finish before you send another.');
        return;
    }

    const x = robot.position.x;
    const y = robot.position.y;

    completionSem--;
    const inputs = controls.querySelectorAll('input');
    for (const input of inputs)
        input.setAttribute('disabled', '');

    try {

        const g = drawCompl.graphics;

        g.clear();
        g.circle(x, y, drawCompl.circle.radius);
        g.fill(drawCompl.circle.fillStyle);

        const model = await modelReady;
        console.time('generate');
        const data = await predictWalls(model);
        console.timeEnd('generate');

        let receivedWalls = [...data.walls, ...data.recovered];

        console.log(`Received ${receivedWalls.length} walls`);

        lengthenSegments(receivedWalls, 2.0);
        receivedWalls.forEach((wall) => {
            wall.start.x += x; wall.start.y += y;
            wall.end.x += x; wall.end.y += y;
        });

        //predictedWalls = [...predictedWalls, ...receivedWalls];
        predictedWalls = receivedWalls;

        predictedWalls.forEach((wall) => {
            g.moveTo(wall.start.x, wall.start.y);
            g.lineTo(wall.end.x,   wall.end.y);
            g.stroke({color: wallColors[wall.kind], ...drawCompl.walls.strokeStyle});
        });

    } finally {
        completionSem++;
        for (const input of inputs)
            input.removeAttribute('disabled');
    }

}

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
        //case "m": walls.push({start: {x: x - 10, y}, end: {x: x + 10, y}, kind: 'wall'}); break;
        case "r": scans.length = 0; break;
        case "f": app.canvas.requestFullscreen(); break;
        default: console.log('ignored keystroke', keyName, e); return;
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

app.canvas.setAttribute('tabindex', '0');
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

window.flooristWeb = {app, grid, lidar}

})();
