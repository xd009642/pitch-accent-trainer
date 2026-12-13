// Feed microphone blocks to the practice recorder and let Python decode the WAV.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
require("../pitch_accent/static/recording.js");

const rate = Number(process.argv[2]);
const size = Number(process.argv[3]);
const bytes = readFileSync(0);
const samples = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
const recording = new PracticeRecording(rate);
assert.equal(recording.countdown, 3);
for (let start = 0; start < samples.length; start += size) {
  const end = Math.min(start + size, samples.length);
  recording.push(samples.subarray(start, end));
  assert.equal(recording.countdown, end < rate ? 3 : end < 2 * rate ? 2 : end < 3 * rate ? 1 : 0);
  assert.equal(recording.full, end >= 17.5 * rate);
}
recording.wav().arrayBuffer().then(buffer => process.stdout.write(Buffer.from(buffer)));
