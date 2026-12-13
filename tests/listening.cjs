// Exercise the generated offline page. jsdom has no media playback.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { JSDOM, VirtualConsole } = require("jsdom");
const events = new VirtualConsole();
events.on("jsdomError", error => {
  if (!error.message.includes("HTMLMediaElement.prototype.pause")) throw error;
});
const { window } = new JSDOM(readFileSync(process.argv[2], "utf8"), {
  runScripts: "outside-only", virtualConsole: events,
});
const { document } = window;
const get = id => document.getElementById(id);
window.URL = URL;
window.Blob = Blob;
window.eval(document.querySelector("script").textContent);

async function complete() {
  const count = get("progress").max / 5;
  for (let pass = 0; pass < 5; pass++) {
    for (let i = 0; i < count; i++) {
      assert.equal(get("next").disabled, true);
      assert.equal(get("answer").disabled, true);
      assert.equal(get("back").disabled, i === 0);
      assert.equal(get("dictation").hidden, pass !== 0);
      assert.equal(get("rating").hidden, pass === 0);
      get("audio").dispatchEvent(new window.Event("ended"));
      assert.equal(get("answer").disabled, false);
      if (pass === 0) {
        if (i === 0) {
          get("heard").value = "きょう";
          get("heard").dispatchEvent(new window.Event("input"));
        } else {
          get(i === 1 ? "unclear" : "skip").click();
          if (i === 1) {
            get("back").click();
            assert.equal(get("heard").value, "きょう");
            get("next").click();
            assert.equal(get("unclear").checked, true);
          }
        }
      } else {
        assert.equal(document.querySelector("#choices input:checked"), null);
        document.querySelectorAll("#choices input")[i % 6].click();
        get("note").value = String(pass);
        get("note").dispatchEvent(new window.Event("input"));
      }
      assert.equal(get("next").disabled, false);
      get("next").click();
    }
  }
  assert.equal(get("finish").hidden, false);
  const response = await fetch(get("download").href);
  const data = await response.json();
  assert.deepEqual(data.phases.slice(0, 2), ["heard", "score"]);
  assert.deepEqual(data.phases.slice(2).sort(), ["pitch", "sounds", "timing"]);
  for (const [pass, ids] of data.order.entries()) {
    assert.deepEqual([...ids].sort(), Object.keys(data.ratings).sort());
    ids.forEach((id, i) => {
      const answer = data.ratings[id];
      if (pass === 0) {
        assert.equal(answer.heard, i === 0 ? "きょう" : i === 1 ? "" : null);
      } else {
        const field = data.phases[pass];
        assert.equal(answer[field], i % 6 === 5 ? null : i % 6 + 1);
        assert.equal(answer.comments[field], String(pass));
      }
    });
  }
  process.stdout.write(JSON.stringify(data));
}
complete().catch(error => { console.error(error); process.exitCode = 1; });
