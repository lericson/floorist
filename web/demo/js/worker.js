// Runs the model (js/runner.js) in a Web Worker, so the page stays responsive
// while it decodes.
import {createRunner} from './runner.js';

const handle = createRunner((message) => postMessage(message));
onmessage = ({data}) => handle(data);
