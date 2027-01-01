// Runs a browser engine worker script (Hams's engine/worker.js, tinydam's worker, or a helper thread) inside a Node
// worker_thread: the globals a dedicated worker has (self, postMessage, onmessage, Worker, Blob URLs), so the Node
// harness drives the very files the page uses. workerData: { src: script text, sim: hold performance.now at 0 }.
"use strict";
const { parentPort, workerData, Worker: NodeWorker } = require("node:worker_threads");
const vm = require("node:vm");

if (workerData.sim) {
  // the decoding clock held at 0: the live schedule does not depend on this machine's speed
  Object.defineProperty(globalThis, "performance", { value: { now: () => 0 }, configurable: true });
}
globalThis.self = globalThis;
globalThis.crossOriginIsolated = true;
globalThis.postMessage = (m) => parentPort.postMessage(m);

// Blob URLs of scripts (worker.js makes one of helper.js) and Workers started from them
const blobs = new Map();
let nextBlob = 0;
URL.createObjectURL = (b) => {
  const key = "blob:shim/" + nextBlob++;
  blobs.set(key, b);
  return key;
};
URL.revokeObjectURL = () => {};
class ShimWorker {
  constructor(url) {
    this.onmessage = null;
    this.onerror = null;
    this.onmessageerror = null;
    this.ready = blobs.get(url).text().then((src) => {
      this.w = new NodeWorker(__filename, { workerData: { src, sim: workerData.sim } });
      this.w.on("message", (d) => this.onmessage && this.onmessage({ data: d }));
      this.w.on("error", (e) => this.onerror && this.onerror({ error: e, message: String(e), preventDefault() {} }));
      for (const m of this.queue) this.w.postMessage(m);
      this.queue = null;
    });
    this.queue = [];
  }
  postMessage(m) {
    if (this.queue) this.queue.push(m);
    else this.w.postMessage(m);
  }
  terminate() {
    this.ready.then(() => this.w.terminate());
  }
}
globalThis.Worker = ShimWorker;

vm.runInThisContext(workerData.src, { filename: "worker-script.js" });
parentPort.on("message", (d) => {
  if (d && d.type === "__mem") {
    // harness probe: the engine's memory size (worker scripts keep it in MEM)
    let bytes = 0;
    try { bytes = vm.runInThisContext("MEM ? MEM.buffer.byteLength : 0"); } catch (e) { bytes = -1; }
    parentPort.postMessage({ type: "__mem", bytes });
    return;
  }
  globalThis.onmessage({ data: d });
});
