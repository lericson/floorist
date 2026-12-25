// Floorist in onnxruntime (web or node): context tokens, the cached decoding
// loop of floorist/model/sample.py, and decoding tokens to wall segments.
// The graphs come from `python -m floorist.onnx_export`.

// Each vertex's rank along a square spiral out from the grid centre, by
// row-major index: ring max(|u|, |v|) first, then the counter-clockwise angle
// from +u, as flooral.tokenize.spiral_rank.
const spiralRanks = new Map();
export function spiralRank(Q) {
  if (spiralRanks.has(Q)) return spiralRanks.get(Q);
  const c = (Q - 1)/2, verts = [];
  for (let a = 0; a < Q; a++) for (let b = 0; b < Q; b++) {
    const u = a - c, v = b - c;
    let angle = Math.atan2(v, u);
    if (angle < 0) angle += 2*Math.PI;
    verts.push({index: a*Q + b, ring: Math.max(Math.abs(u), Math.abs(v)), angle});
  }
  verts.sort((p, q) => p.ring - q.ring || p.angle - q.angle);
  const rank = new Int32Array(Q*Q);
  verts.forEach((p, r) => { rank[p.index] = r; });
  spiralRanks.set(Q, rank);
  return rank;
}

// Segments in metres -> the encoder's context_tokens (START, vertices, STOP,
// then STOP padding), as VertexSequenceEncoder does in float32.
export function contextTokens(segments, cfg) {
  const {Q, S, max_num_tokens: T, max_num_context_segments: maxSegs,
         tok_start, tok_stop, num_code_tokens} = cfg;
  const half = Math.fround(S/2), perMetre = Math.fround(Q/S);
  const index = (x) => Math.trunc(Math.fround(Math.fround(Math.fround(x) + half)*perMetre));
  const tokens = new BigInt64Array(T).fill(BigInt(tok_stop));
  tokens[0] = BigInt(tok_start);
  // Flooral's vertex key: the rank along a square spiral out from the centre
  // (flooral/tokenize.py spiral_rank); endpoints by key, and with
  // canonical_order segments by their keys.
  const rank = spiralRank(Q);
  const key = ([x, y]) => rank[index(x)*Q + index(y)];
  let segs = segments.slice(0, maxSegs).map((seg) => {
    const verts = seg.map(([x, y]) => index(x)*Q + index(y));
    const keys = seg.map(key);
    return (cfg.canonical_endpoints || cfg.canonical_order) && keys[1] < keys[0]
      ? {verts: [verts[1], verts[0]], keys: [keys[1], keys[0]]} : {verts, keys};
  });
  if (cfg.canonical_order) segs.sort((a, b) => a.keys[0] - b.keys[0] || a.keys[1] - b.keys[1]);
  let k = 1;
  for (const {verts} of segs) for (const v of verts) tokens[k++] = BigInt(v + num_code_tokens);
  return tokens;
}

// Vertex tokens -> segments [[x0, y0], [x1, y1]] in metres (VertexSequenceDecoder).
export function decodeTokens(tokens, cfg) {
  const {Q, S, num_code_tokens, tok_start, tok_stop} = cfg;
  let toks = tokens[0] === tok_start ? tokens.slice(1) : tokens.slice();
  const stop = toks.indexOf(tok_stop);
  if (stop >= 0) toks = toks.slice(0, stop);
  toks = toks.slice(0, toks.length - toks.length % 2);
  const cell = Math.fround(S/Q), half = Math.fround(S/2);
  const coord = (i) => Math.fround(Math.fround(Math.fround(i + 0.5)*cell) - half);
  const segs = [];
  for (let k = 0; k < toks.length; k += 2) {
    const v = [toks[k] - num_code_tokens, toks[k + 1] - num_code_tokens];
    segs.push(v.map((u) => [coord(Math.floor(u/Q)), coord(u % Q)]));
  }
  return segs;
}

// As web.py's segments_list: millimetres, y flipped, for the drawing code.
export function toWebSegments(segments, kind) {
  return segments.map(([[x0, y0], [x1, y1]]) => ({
    start: {x: 1000*x0, y: -1000*y0}, end: {x: 1000*x1, y: -1000*y1}, kind}));
}

// top_p_logits of floorist/model/sample.py for one row, in place: in the order of
// decreasing logits (ties by index), erase every logit whose preceding
// probability mass exceeds p.
//
// Only the candidates within delta of the largest logit are sorted; the rest
// come after all of them in the full order, so if the cut falls among the
// candidates, they decide it. Otherwise delta doubles. The probabilities and
// their running sum are computed exactly as over the fully sorted row, so the
// kept set is the same (topPReference in test/topp.test.mjs checks this).
export function topP(logits, p) {
  const n = logits.length;
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > max) max = logits[i];
  let z = 0;
  for (let i = 0; i < n; i++) z += Math.exp(logits[i] - max);
  for (let delta = 8; ; delta *= 2) {
    const floor = delta < 1e6 ? max - delta : -Infinity;
    const cand = [];
    for (let i = 0; i < n; i++) if (logits[i] >= floor) cand.push(i);
    cand.sort((a, b) => logits[b] - logits[a]);
    let cum = 0, cut = -1;
    for (let k = 0; k < cand.length; k++) {
      if (p < cum) { cut = k; break; }
      cum += Math.exp(logits[cand[k]] - max)/z;
    }
    if (cut < 0 && p < cum) cut = cand.length;   // the first non-candidate is erased
    if (cut < 0 && cand.length < n && floor !== -Infinity) continue;
    if (cut < 0) return logits;                   // nothing is erased
    const keep = new Uint8Array(n);
    for (let k = 0; k < cut; k++) keep[cand[k]] = 1;
    for (let i = 0; i < n; i++) if (!keep[i]) logits[i] = -Infinity;
    return logits;
  }
}

// A tiny seedable PRNG (mulberry32) for reproducible sampling.
export function mulberry32(seed) {
  return () => {
    seed |= 0; seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0)/4294967296;
  };
}

export class FlooristModel {
  constructor(ort, encoder, decoder, cfg) {
    Object.assign(this, {ort, encoder, decoder, cfg});
  }

  // Load encoder.onnx and decoder.onnx. *source* maps a file name to its
  // bytes (Uint8Array) or path; sessionOptions are passed to onnxruntime.
  // On WebGPU the cross-attention keys and values and the self-attention
  // cache stay on the GPU between steps; only the logits come back.
  static async load(ort, cfg, source, sessionOptions = {}) {
    cfg = cfg.model ?? cfg;
    const gpu = (sessionOptions.executionProviders ?? []).some((ep) => (ep.name ?? ep) === 'webgpu');
    const stay = (names) => gpu ? {preferredOutputLocation: Object.fromEntries(names.map((n) => [n, 'gpu-buffer']))} : {};
    const layers = Array.from({length: cfg.num_layers}, (_, l) => l);
    const encoder = await ort.InferenceSession.create(await source('encoder.onnx'), {
      ...sessionOptions, ...stay(layers.flatMap((l) => [`cross_k_${l}`, `cross_v_${l}`]))});
    const decoder = await ort.InferenceSession.create(await source('decoder.onnx'), {
      ...sessionOptions, ...stay(layers.flatMap((l) => [`present_k_${l}`, `present_v_${l}`]))});
    return new FlooristModel(ort, encoder, decoder, cfg);
  }

  // Cross-attention keys and values for one occupancy grid and its visible segments.
  async encode(gridmap, segments) {
    const {ort, cfg} = this;
    const feeds = {
      gridmap: new ort.Tensor('uint8', Uint8Array.from(gridmap), [1, cfg.Q, cfg.Q]),
      context_tokens: new ort.Tensor('int64', contextTokens(segments, cfg), [1, cfg.max_num_tokens]),
    };
    return await this.encoder.run(feeds);
  }

  // Sample a target token sequence (START, vertex tokens..., STOP) as
  // floorist.model.sample.sample does. greedy takes the most likely token
  // instead (for testing). onStep(tokens) is called after each token.
  async sample(cross, {topP: p = 0.8, temp = null, minNumSegments = 1, maxNumSegments = null,
                       greedy = false, random = Math.random, onStep = null, yieldMs = 0} = {}) {
    const {ort, cfg} = this;
    const L = cfg.num_layers;
    const {tok_start: START, tok_stop: STOP} = cfg;
    maxNumSegments ??= cfg.max_num_segments;
    const empty = new ort.Tensor('float32', new Float32Array(0), [1, cross.cross_k_0.dims[1], 0, cross.cross_k_0.dims[3]]);
    let past = {};
    for (let l = 0; l < L; l++) past[`past_k_${l}`] = past[`past_v_${l}`] = empty;
    const tokens = [START];
    let lastYield = performance.now();
    for (;;) {
      const t = tokens.length - 1, numSegs = Math.floor(t/2);
      if (maxNumSegments <= numSegs) break;
      const feeds = {token: new ort.Tensor('int64', BigInt64Array.of(BigInt(tokens[t])), [1, 1]),
                     position: new ort.Tensor('int64', BigInt64Array.of(BigInt(t)), [1]),
                     ...past};
      for (let l = 0; l < L; l++) {
        feeds[`cross_k_${l}`] = cross[`cross_k_${l}`];
        feeds[`cross_v_${l}`] = cross[`cross_v_${l}`];
      }
      // Models with mask_memory (flooral) mask the padded context positions.
      if (cross.memory_bias) feeds.memory_bias = cross.memory_bias;
      const out = await this.decoder.run(feeds);
      for (const old of Object.values(past)) if (old !== empty) old.dispose?.();
      past = {};
      for (let l = 0; l < L; l++) {
        past[`past_k_${l}`] = out[`present_k_${l}`];
        past[`past_v_${l}`] = out[`present_v_${l}`];
      }
      const logits = Float32Array.from(out.logits.data);
      out.logits.dispose?.();
      const next = this.nextToken(logits, {t, numSegs, p, temp, minNumSegments, greedy, random});
      tokens.push(next);
      onStep?.(tokens);
      if (next === STOP) break;
      // On a page's main thread, let the browser repaint every yieldMs.
      if (yieldMs && yieldMs < performance.now() - lastYield) {
        await new Promise((r) => setTimeout(r, 0));
        lastYield = performance.now();
      }
    }
    for (const old of Object.values(past)) if (old !== empty) old.dispose?.();
    if (tokens[tokens.length - 1] !== STOP) tokens.push(STOP);
    return tokens;
  }

  nextToken(logits, {t, numSegs, p, temp, minNumSegments, greedy, random}) {
    const {tok_start: START, tok_stop: STOP} = this.cfg;
    // Doubles throughout, summed in index order, as before (same samples for a seed).
    const x = Float64Array.from(logits);
    const n = x.length;
    if (temp !== null && temp !== 1.0) for (let i = 0; i < n; i++) x[i] /= temp;
    if (p !== null && p !== 1.0) topP(x, p);
    let max = -Infinity;
    for (let i = 0; i < n; i++) if (x[i] > max) max = x[i];
    const probs = new Float64Array(n);
    let z = 0;
    for (let i = 0; i < n; i++) z += (probs[i] = Math.exp(x[i] - max));
    for (let i = 0; i < n; i++) probs[i] /= z;
    probs[START] = 0;
    if (t % 2 !== 0 || numSegs < minNumSegments) probs[STOP] = 0;
    let mass = 0;
    for (let i = 0; i < n; i++) mass += probs[i];
    if (!(mass >= 1e-9)) return STOP;
    if (greedy) {
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
      return best;
    }
    let u = random()*mass;
    for (let i = 0; i < probs.length; i++) {
      u -= probs[i];
      if (u < 0 && probs[i] > 0) return i;
    }
    for (let i = probs.length - 1; i >= 0; i--) if (probs[i] > 0) return i;
    return STOP;
  }

  // Predicted walls for a gridmap: segments in metres. onSegment(segment) is
  // called for each wall as soon as both of its endpoints are sampled.
  async predict(gridmap, visible, {onSegment = null, onStep = null, ...options} = {}) {
    const {tok_start: START, tok_stop: STOP} = this.cfg;
    const cross = await this.encode(gridmap, visible);
    const step = (tokens) => {
      const n = tokens.length - 1;
      if (onSegment && n % 2 === 0 && tokens[n] !== STOP)
        onSegment(decodeTokens([START, tokens[n - 1], tokens[n]], this.cfg)[0]);
      onStep?.(tokens);
    };
    try {
      return decodeTokens(await this.sample(cross, {...options, onStep: step}), this.cfg);
    } finally {
      for (const tensor of Object.values(cross)) tensor.dispose?.();
    }
  }
}
