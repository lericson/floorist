// Where the ONNX model and its config.json are: ?model=URL, else ./model/.
// The published model is at https://huggingface.co/lericson/floorist/resolve/main/onnx/
export const params = new URLSearchParams(location.search);
export const modelBase = (() => {
    const base = params.get('model') ?? window.FLOORIST_MODEL_BASE ?? './model/';
    return base.endsWith('/') ? base : base + '/';
})();

// This page with ?map=FILE, keeping the other parameters.
export function mapLink(file) {
    const p = new URLSearchParams(location.search);
    p.set('map', file);
    return '?' + p.toString();
}

export async function loadConfig() {
    const resp = await fetch(modelBase + 'config.json');
    if (!resp.ok)
        throw new Error(`Failed loading ${modelBase}config.json: ${resp.status} ${resp.statusText}`);
    return resp.json();
}

// Fetch url as bytes, calling onProgress(loaded, total) as it arrives.
export async function fetchBytes(url, onProgress) {
    const resp = await fetch(url);
    if (!resp.ok)
        throw new Error(`Failed loading ${url}: ${resp.status} ${resp.statusText}`);
    const total = Number(resp.headers.get('Content-Length')) || 0;
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
        const {done, value} = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        onProgress?.(loaded, total);
    }
    const bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }
    return bytes;
}

export async function loadWalls() {

    // ?map=FILE.svg, or the old form ?FILE.svg
    const search = location.search.slice(1);
    const map = params.get('map') ?? ((search && !search.includes('=')) ? search : '50057022.svg');
    const resp = await fetch(map);

    if (!resp.ok) {
        alert('Failed loading requested SVG, using a test environment');
        const walls = [{start: {x: -1000.0, y: 1000.0}, end: {x: 1000.0, y: 1000.0}, kind: 'wall'},
                       {start: {x: -1000.0, y: 1000.0}, end: {x: -1000.0, y: -3000.0}, kind: 'wall'},
                       {start: {x: -1000.0, y: -3000.0}, end: {x: -1000.0, y: -4000.0}, kind: 'extwindow'},
                       {start: {x: -1000.0, y: -4000.0}, end: {x: -1000.0, y: -7500.0}, kind: 'wall'},
                       {start: {x: -1000.0, y: -7500.0}, end: {x: 1000.0, y: -7500.0}, kind: 'wall'}];
        return walls;
    }

    const floorplanXML = await resp.text();
    const domParser = new DOMParser();
    const svgDoc = domParser.parseFromString(floorplanXML, 'image/svg+xml')

    function linesToSegments(lines) {
        return Array.prototype.map.call(lines, ({className, x1, y1, x2, y2}) => {
            return {start: {x: 1000*x1.baseVal.value, y: 1000*y1.baseVal.value},
                    end:   {x: 1000*x2.baseVal.value, y: 1000*y2.baseVal.value},
                    kind:  className.baseVal}
        });
    }

    const walls = linesToSegments(svgDoc.querySelectorAll('line.wall, line.liminal, line.window'));

    return walls;
}

export function lengthenSegments(segments, length) {
    segments.forEach((segment) => {
        const {dX, dY, s} = getDirectionAndLength(segment);
        segment.start.x -= length/2*dX;
        segment.start.y -= length/2*dY;
        segment.end.x   += length/2*dX;
        segment.end.y   += length/2*dY;
    });
}

export function isExternalWindow(walls, segment) {
    const midpoint = getMidpoint(segment);
    const normal   = getNormal(segment);
    const ray      = {...midpoint, ...normal};
    const crosses = walls.map((s) => getRayLineIntersection(ray, s)).filter((r) => 1e-2 < Math.abs(r));
    const halfPlanes = new Set(crosses.map((r) => Math.sign(r)));
    return (halfPlanes.size < 2);
}

export function getDirectionAndLength({start, end}) {
    const dX = end.x - start.x;
    const dY = end.y - start.y;
    const s  = Math.sqrt(dX*dX + dY*dY);
    return {dX: dX/s, dY: dY/s, s}
}

export function getNormal(segment) {
    const {dX, dY} = getDirectionAndLength(segment);
    return {dX: -dY, dY: dX};
}

export function getMidpoint(...segments) {
    const {x, y} = segments.reduce(({x, y}, {start, end}) => ({x: x + start.x + end.x, y: y + start.y + end.y}), {x: 0, y: 0});
    return {x: x / (2*segments.length),
            y: y / (2*segments.length)};
}

export function getFirstRayLineIntersection(ray, segments) {
    const ranges = segments.map(segment => getRayLineIntersection(ray, segment));
    return ranges.reduce(((prev, curr) => (1e-5 < curr && curr <= prev) ? curr : prev), Infinity);
}

export function getRayLineIntersection(ray, {start, end}) {

    const tx = - ray.x;
    const ty = - ray.y;
    const dx = ray.dX;
    const dy = ray.dY;
    const lx0 = start.x + tx;
    const ly0 = start.y + ty;
    const lx1 = end.x + tx;
    const ly1 = end.y + ty;

    // Determine signed intersection distance along ray [0,0,dx,dy]

    // Rotate so that the ray is [0,0,|dx,dy|,0]
    const Rxx =  dx;
    const Rxy =  dy;
    const Ryx = -dy;
    const Ryy =  dx;

    const lx0_ = lx0*Rxx + ly0*Rxy;
    const ly0_ = lx0*Ryx + ly0*Ryy;
    const lx1_ = lx1*Rxx + ly1*Rxy;
    const ly1_ = lx1*Ryx + ly1*Ryy;

    // Determine if line crosses upper/lower half plane. Weak inequality
    // guarantees non-zero vy later.
    if (0 <= ly0_ * ly1_) {
        return null;
    }

    // Ignore hits parallel to the ray.
    if (Math.abs(ly0_ - ly1_) < 1e-10) {
        return null;
    }

    const vx = lx1_ - lx0_;
    const vy = ly1_ - ly0_;
    const xInt = lx1_ - ly1_*vx/vy;

    return xInt;
}

export function getBbox(segments) {
    return segments.reduce((aabb, {start, end}) => ({min: {x: Math.min(aabb.min.x, start.x, end.x),
                                                           y: Math.min(aabb.min.y, start.y, end.y)},
                                                     max: {x: Math.max(aabb.max.x, start.x, end.x),
                                                           y: Math.max(aabb.max.y, start.y, end.y)}}),
                           {min: {x:  Infinity, y:  Infinity},
                            max: {x: -Infinity, y: -Infinity}});
}

export function normSqr2(u, v) {
    if (v === undefined) {
        v = {x: 0, y: 0};
    }
    return Math.pow(u.x - v.x, 2) + Math.pow(u.y - v.y, 2);
}

export function norm2(u, v) {
    return Math.sqrt(normSqr2(u, v));
}
