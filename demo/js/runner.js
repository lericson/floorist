// The model behind a message interface, run in a Web Worker (js/worker.js) or,
// as a fallback, on the page. Each wall is posted as soon as both of
// its endpoints are sampled.
//
// Requests:  {type: 'load', id, ortBase, webgpu, config, files: {name: Uint8Array}}
//            {type: 'predict', id, gridmap, visible, options}
// Replies:   {type: 'stage', id, text}, {type: 'loaded', id, ep},
//            {type: 'wall', id, segment}, {type: 'progress', id, tokens},
//            {type: 'done', id, walls, tokens}, {type: 'error', id, message}
import {FlooristModel} from './model.js';

export function createRunner(post, {yieldMs = 0} = {}) {
    let model = null;

    async function load({id, ortBase, webgpu, config, files}) {
        post({type: 'stage', id, text: 'importing onnxruntime'});
        const ort = await import(ortBase + (webgpu ? 'ort.all.min.mjs' : 'ort.wasm.min.mjs'));
        ort.env.wasm.wasmPaths = ortBase;
        // Threads need a cross-origin isolated page.
        if (!globalThis.crossOriginIsolated) ort.env.wasm.numThreads = 1;
        // ?ep=webgpu tries WebGPU first. WebAssembly is the default: in headless
        // Firefox it was 6x faster per token and loaded in seconds, not minutes.
        const providers = webgpu ? [['webgpu'], ['wasm']] : [['wasm']];
        let lastError;
        for (const executionProviders of providers) {
            try {
                model = await FlooristModel.load(ort, config, async (name) => {
                    post({type: 'stage', id, text: `creating the ${name} session`});
                    return files[name];
                }, {executionProviders});
                return executionProviders[0];
            } catch (e) {
                lastError = e;
            }
        }
        throw lastError;
    }

    async function predict({id, gridmap, visible, options}) {
        let tokens = 0;
        const walls = await model.predict(gridmap, visible, {
            ...options,
            onSegment: (segment) => post({type: 'wall', id, segment}),
            onStep: () => { if (++tokens % 10 === 0) post({type: 'progress', id, tokens}); },
            // On the page, let it repaint while decoding.
            yieldMs,
        });
        return {walls: walls.length, tokens};
    }

    return async function handle(data) {
        try {
            if (data.type === 'load')
                post({type: 'loaded', id: data.id, ep: await load(data)});
            else if (data.type === 'predict')
                post({type: 'done', id: data.id, ...await predict(data)});
        } catch (e) {
            post({type: 'error', id: data.id, message: String(e?.message ?? e)});
        }
    };
}
