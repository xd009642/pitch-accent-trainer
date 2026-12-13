// Run by HttpTests with responses from the in-memory PracticeHandler.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");
const { JSDOM, VirtualConsole } = require("jsdom");

const { config, previews, silence, failure, analyses } = JSON.parse(readFileSync(0, "utf8"));
const read = name => readFileSync(join(__dirname, "../pitch_accent/static", name), "utf8");
const consoleEvents = new VirtualConsole();
consoleEvents.on("jsdomError", error => {
  // jsdom has no audio output. Selecting a drill pauses the previous pitch cue.
  if (!error.message.includes("HTMLMediaElement.prototype.pause")) throw error;
});
const { window } = new JSDOM(read("index.html"), {
  url: "http://127.0.0.1:8765/", runScripts: "outside-only", virtualConsole: consoleEvents,
});
const { document } = window;
const get = id => document.getElementById(id);
const pattern = () => Array.from(document.querySelectorAll("#preview-curves .level"),
  label => label.textContent).join("");

window.URL = URL;
window.fetch = async (path, options) => {
  const { pathname, searchParams } = new URL(path, window.location);
  const word = searchParams.get("prompt");
  if (pathname === "/api/practice") return Response.json(config.body);
  if (pathname === "/api/preview") return Response.json(previews[word].body);
  assert.equal(pathname, "/api/analyze");
  assert.equal(options.method, "POST");
  assert.equal(word, get("prompt").value);
  return Response.json(failure.body, { status: failure.status });
};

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
}
exercise().finally(() => window.close());
