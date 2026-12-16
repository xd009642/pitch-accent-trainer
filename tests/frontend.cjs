// Run by HttpTests with responses from the in-memory PracticeHandler.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");
const { JSDOM, VirtualConsole } = require("jsdom");

const { config, previews, silence, failure, success, analyses } = JSON.parse(readFileSync(0, "utf8"));
const read = name => readFileSync(join(__dirname, "../pitch_accent/static", name), "utf8");
const consoleEvents = new VirtualConsole();
consoleEvents.on("jsdomError", error => {
  // jsdom has no audio output. Selecting a drill pauses the previous pitch cue.
  if (!error.message.includes("HTMLMediaElement.prototype.pause")) throw error;
});
const { window } = new JSDOM(read("index.html"), {
  pretendToBeVisual: true,
  url: "http://127.0.0.1:8765/", runScripts: "outside-only", virtualConsole: consoleEvents,
});
const { document } = window;
const get = id => document.getElementById(id);
const pattern = () => Array.from(document.querySelectorAll("#preview-curves .level"),
  label => label.textContent).join("");

const requests = [];
let reply = failure;
window.URL = URL;
window.Blob = Blob;
window.fetch = async (path, options) => {
  const { pathname, searchParams } = new URL(path, window.location);
  const word = searchParams.get("prompt");
  // Use prompts with reviewed preview fixtures even without a local deck.
  if (pathname === "/api/practice") return Response.json({
    ...config.body, archive: true, sentence_pool: config.body.drills,
  });
  if (pathname === "/api/preview") return Response.json(previews[word].body);
  assert.equal(pathname, "/api/analyze");
  assert.equal(options.method, "POST");
  assert.equal(word, get("prompt").value);
  requests.push({ word, headers: options.headers, praat: searchParams.get("praat") });
  return Response.json(reply.body, { status: reply.status });
};

// jsdom has no microphone, audio worklet or modal dialog. Drive the actual
// sample-based countdown and WAV encoder through the worklet message port.
let capture;
const tracks = [];
window.navigator.mediaDevices = {
  async getUserMedia() {
    const track = { stop() { this.stopped = true; } };
    tracks.push(track);
    return { getTracks: () => [track], getAudioTracks: () => [track] };
  },
};
window.AudioContext = class {
  sampleRate = 16000;
  audioWorklet = { addModule() {} };
  resume() {}
  close() {}
  createMediaStreamSource() { return { connect: node => node }; }
};
window.AudioWorkletNode = class {
  constructor() { capture = this; }
  connect() {}
  disconnect() {}
  port = {
    close() {},
    postMessage: () => queueMicrotask(() => this.port.onmessage({ data: null })),
  };
};
const dialog = get("countdown");
dialog.showModal = () => { dialog.open = true; };
dialog.close = () => { dialog.open = false; };

async function until(condition) {
  for (let i = 0; i < 100; i++) {
    if (condition()) return;
    await delay(10);
  }
  assert.fail("Timed out waiting for " + condition + ". " + get("status").textContent);
}

async function exercise() {
  for (const script of document.scripts) window.eval(read(script.getAttribute("src")));
  await until(() => pattern().length);
  const drills = config.body.drills;
  const buttons = document.querySelectorAll("#drills button");
  assert.equal(buttons.length, drills.length);
  for (const [index, drill] of drills.entries()) {
    buttons[index].click();
    await until(() => pattern() === drill.target);
    assert.equal(get("prompt").value, drill.word);
    assert.equal(buttons[index].getAttribute("aria-pressed"), "true");
  }

  get("mode").click();
  assert.ok(document.documentElement.hasAttribute("data-alt"));
  const file = get("file");
  const audio = new Blob([Buffer.from(silence, "base64")], { type: "audio/wav" });
  Object.defineProperty(file, "files", { value: [audio] });
  file.dispatchEvent(new window.Event("change"));
  assert.ok(get("prompt").disabled);
  await until(() => !file.disabled);
  assert.equal(get("status").textContent, failure.body.error);
  assert.equal(get("preview").closest("[hidden]"), null);
  assert.equal(pattern(), drills.at(-1).target);
  assert.ok(get("result").hidden);
  assert.ok(!get("retry").disabled);
  assert.equal(requests[0].headers["X-Practice-Native-Speaker"], undefined);
  assert.equal(requests[0].praat, "false");
  assert.equal(get("praat-option").hidden, !config.body.praat_available);
  if (config.body.praat_available) get("praat").click();
  URL.revokeObjectURL(get("player").src);

  // A new prompt (including a kana-only correction) must collapse the previous
  // guess. Even on a mismatch the supplied reading stays visible.
  for (const [index, result] of analyses.entries()) {
    if (index === 1) get("recognize").click();
    window.render(result);
    const free = index === 1;
    const details = get("recognized").closest("details");
    assert.ok(details);
    assert.ok(!details.hidden);
    assert.equal(details.open, free);
    assert.equal(get("aligned-reading").hidden, free);
    if (!free) assert.ok(get("aligned-reading").textContent.includes("あめが"));
    assert.ok(get("recognized").textContent.includes(result.recognized));
    assert.ok(details.contains(get("correct")));
    assert.ok(details.contains(get("use-transcript")));
    if (free && result.target) {
      // Playback must reuse the chosen pronunciation without pre-filling
      // the next recording or preventing an explicit reading correction.
      assert.equal(get("reading").value, "");
      assert.equal(window.guideParams().get("reading"), result.reading);
      get("reading").value = "なな";
      assert.equal(window.guideParams().get("reading"), "なな");
    }
  }
  // Two phrases in different registers have the same relative fall. A
  // sentence-final rise must survive even when its mora median is low.
  const sentence = {
    ...success.body, accent: null, target: "HLHL", pitch_reference_hz: 150,
    phrases: [{offset: 0, count: 2, text: "あめ", pattern: "HL"},
      {offset: 2, count: 2, text: "あめ", pattern: "HL"}],
    mora: [220, 180, 110, 90].map((hz, i) => ({
      kana: "あめあめ"[i], start: i, end: i + 1, hz,
    })),
    f0: [[0.1, 220], [0.8, 220], [1.1, 180], [1.8, 180],
      [2.1, 110], [2.8, 110], [3.1, 90], [3.8, 90], [3.9, 105]],
  };
  window.moraDiagram(sentence);
  const trace = get("diagram").querySelector("[data-pitch-trace]");
  assert.ok(trace);
  const points = [...trace.getAttribute("d").matchAll(/([ML])([\d.]+) ([\d.]+)/g)];
  assert.equal(points.filter(p => p[1] === "M").length, 2);
  assert.ok(Math.abs(Number(points[0][3]) - Number(points[4][3])) < 1);
  assert.ok(Number(points.at(-1)[3]) < Number(points.at(-2)[3]));
  await exerciseAutoplay();
}

async function exerciseAutoplay() {
  const auto = get("autoplay");
  const native = get("native-speaker");
  assert.ok(!native.checked && !native.disabled);
  native.click();
  const schedule = window.setTimeout;
  get("read-seconds").value = "8";
  window.setTimeout = (fn, ms) => schedule(fn, ms === 8000 ? 50 : ms);
  auto.click();
  assert.ok(native.disabled && get("record").disabled);
  assert.ok(get("praat").disabled);
  auto.click();
  await delay(100);
  assert.equal(tracks.length, 0);

  reply = success;
  auto.click();
  const first = get("prompt").value;
  assert.equal(get("autoplay-prompt").textContent, first);
  assert.equal(tracks.length, 0);
  await until(() => dialog.open);
  assert.equal(get("countdown-prompt").textContent, first);
  for (const n of [3, 2, 1]) {
    assert.equal(get("countdown-number").textContent, String(n));
    capture.port.onmessage({ data: new Float32Array(16000) });
  }
  assert.ok(!dialog.open);
  assert.equal(get("record-label").textContent, "Stop recording");
  assert.equal(requests.length, 1);
  get("record").click();
  await until(() => get("prompt").value !== first);
  assert.ok(tracks[0].stopped);
  const saved = requests[1];
  assert.equal(saved.praat, String(config.body.praat_available));
  assert.equal(saved.word, first);
  assert.equal(saved.headers["X-Practice-Native-Speaker"], "true");
  await until(() => dialog.open);
  get("cancel-countdown").click();
  assert.ok(!dialog.open && tracks[1].stopped);
  assert.equal(auto.getAttribute("aria-pressed"), "false");
  assert.equal(requests.length, 2);

  // Cancelling the next sentence should leave the last recording ready for
  // correction, even if the next person has changed the speaker setting.
  native.click();
  get("retry").click();
  await until(() => !get("retry").disabled);
  assert.deepEqual(requests[2], saved);

  auto.click();
  await until(() => dialog.open);
  Object.defineProperty(document, "hidden", { value: true, configurable: true });
  document.dispatchEvent(new window.Event("visibilitychange"));
  assert.ok(!dialog.open && tracks[2].stopped);
  assert.equal(auto.getAttribute("aria-pressed"), "false");
  delete document.hidden;

  const request = window.navigator.mediaDevices.getUserMedia;
  let allow;
  window.navigator.mediaDevices.getUserMedia = () => new Promise(resolve => { allow = resolve; });
  auto.click();
  await until(() => allow);
  auto.click();
  allow(await request());
  await until(() => !get("record").disabled);
  assert.ok(tracks[3].stopped && !dialog.open);

  // A failed take must show the error and wait for the speaker to retry.
  window.navigator.mediaDevices.getUserMedia = request;
  reply = failure;
  auto.click();
  await until(() => dialog.open);
  capture.port.onmessage({ data: new Float32Array(4 * 16000) });
  get("record").click();
  await until(() => !get("retry").disabled);
  assert.equal(get("status").textContent, failure.body.error);
  assert.equal(auto.getAttribute("aria-pressed"), "false");
  assert.equal(requests.at(-1).headers["X-Practice-Native-Speaker"], "false");
  assert.notEqual(requests.at(-1).headers["X-Practice-Take"], saved.headers["X-Practice-Take"]);

  get("archive").click();
  assert.ok(native.disabled);
  get("record").click();
  await until(() => dialog.open);
  capture.port.onmessage({ data: new Float32Array(4 * 16000) });
  get("record").click();
  await until(() => !get("retry").disabled);
  assert.equal(requests.at(-1).headers["X-Practice-Take"], undefined);
  assert.equal(requests.at(-1).headers["X-Practice-Native-Speaker"], undefined);
  URL.revokeObjectURL(get("player").src);
}
exercise().finally(() => window.close());
