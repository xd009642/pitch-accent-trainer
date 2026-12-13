// Load the official web demo's Emscripten module locally. No browser or server.
const {readFileSync} = require("node:fs");
const {createHash} = require("node:crypto");
const {createInterface} = require("node:readline");
const {resolve} = require("node:path");
const dir = resolve(process.argv[2]);
const model = "mecari_prons_pitch";

function asset(name, expected) {
  const bytes = readFileSync(resolve(dir, name));
  if (createHash("sha256").update(bytes).digest("hex") !== expected) {
    throw Error("Expected the models-20261212 release of " + name);
  }
  return bytes;
}

function loadBytes(wasm, bytes, consume) {
  const ptr = wasm.AllocBuffer(bytes.length);
  try {
    wasm.HEAPU8.set(bytes, ptr);
    check(consume(ptr, bytes.length));
  } finally {
    wasm.FreeBuffer(ptr);
  }
}

function check(status) {
  const {ok, message} = status;
  status.delete();
  if (!ok) throw Error(message);
}

function loadModels(wasm, engine) {
  const compressed = asset(model + ".bin.xz",
    "43c1a804539430e2551fcabe7b6f5ee8f5de0052d3d44602797afbee0a3f27f3");
  const decoder = new wasm.StreamingXzDecompressor();
  const size = 256 * 1024;
  for (let i = 0; i < compressed.length; i += size) {
    loadBytes(wasm, compressed.subarray(i, i + size), (p, n) => decoder.feedChunkPtr(p, n));
  }
  check(engine.loadModelFromDecompressor(model, decoder));
  decoder.delete();
}

function analyze(wasm, engine, text) {
  const result = engine.analyze(model, text);
  if (!result.ok) {
    const status = result.status;
    const message = status.message;
    status.delete();
    result.delete();
    throw Error(message);
  }
  const analysis = result.value;
  const tokens = analysis.tokens;
  const parts = [];
  try {
    if (!analysis.hasPitchAccent) throw Error("Expected a pitch-enabled model");
    for (let i = 0; i < tokens.size(); ++i) {
      const token = tokens.get(i);
      const vector = token.pronParts;
      const spoken = [];
      for (let j = 0; j < vector.size(); ++j) {
        const part = vector.get(j);
        if (!wasm.MecariWebDemoEngine.isSpecialPronunciation(part.pronunciation)) {
          spoken.push(part);
        }
      }
      // A date or number can span several phrases inside a single token.
      // Use kana captions there instead of repeating the entire number.
      const split = spoken.some((part, j) => j > 0 && part.phraseStart);
      spoken.forEach((part, j) => {
        part.surface = split ? part.pronunciation : (j === 0 ? token.surface : "");
        parts.push(part);
      });
      vector.delete();
      token.delete();
    }
    return parts;
  } finally {
    tokens.delete();
    analysis.delete();
    result.delete();
  }
}

async function main() {
  // The runtime is executable code from the model directory. Pin the pair
  // before loading either half of the web demo.
  asset("mecari_wasm_wrapper.js",
    "08ae7a69a1759a5acfbc4c7202e64680ce11288acdc7897f9dea1bfa59487862");
  const wasmBinary = asset("mecari_wasm_wrapper.wasm",
    "01600bdda648eafe1f16278e66c45543cf64994bfbe36a787ffc2dd3aad32b78");
  const load = require(resolve(dir, "mecari_wasm_wrapper.js"));
  const wasm = await load({wasmBinary});
  const engine = new wasm.MecariWebDemoEngine();
  loadModels(wasm, engine);
  analyze(wasm, engine, "準備です。");
  for await (const line of createInterface({input: process.stdin})) {
    const texts = JSON.parse(line);
    const ms = [];
    const parts = texts.map(text => {
      const begin = performance.now();
      const result = analyze(wasm, engine, text);
      ms.push(performance.now() - begin);
      return result;
    });
    const maxRssKiB = process.resourceUsage().maxRSS;
    console.log(JSON.stringify({parts, ms, maxRssKiB}));
  }
  engine.delete();
}
main().catch(error => { console.error(error); process.exitCode = 1; });
