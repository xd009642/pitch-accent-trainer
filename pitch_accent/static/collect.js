"use strict";

const takesUrl = "/api/takes";
const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map(el => [el.id, el]));
const bars = Array.from({length: 48}, () => ui.wave.appendChild(document.createElement("i")));
const rounds = Array.from({length: 3}, () =>
  ui.progress.appendChild(document.createElement("span")).appendChild(document.createElement("i")));
let current, state, context, input, worklet, playback, take;

function controls(mode, message, warning = false) {
  state = mode;
  ui.message.textContent = message;
  ui.message.classList.toggle("warning", warning);
  const review = mode === "review";
  const recording = mode === "recording";
  ui.record.hidden = !["ready", "recording", "review"].includes(mode);
  ui.record.textContent = recording ? "Stop" : review ? "Retake" : "Record";
  ui.record.className = review ? "button secondary" : "primary";
  ui.record.setAttribute("aria-pressed", String(recording));
  ui.listen.hidden = !review || take.length === 0;
  ui.save.hidden = !review || take.length < context.sampleRate / 4 || !take.some(x => Math.round(x * 32768));
  ui.next.hidden = mode !== "pause";
  ui.retry.hidden = mode !== "error";
  ui.keys.hidden = ui.record.hidden;
  ui.keys.textContent = review
    ? "Space to listen  ·  R to retake" + (ui.save.hidden ? "" : "  ·  Enter to save")
    : "Space to " + (recording ? "stop" : "record");
  ui.monitor.className = recording ? "active" : review ? "captured" : "";
}

function resetMeter() {
  for (const bar of bars) bar.style.height = "3px";
  ui.time.textContent = "0.0 s";
}

function showPrompt() {
  ui.milestone.hidden = true;
  ui.prompt.hidden = false;
  ui.round.textContent = "Round " + current.round + " of " + rounds.length;
  ui.reading.textContent = current.kana;
  ui.word.textContent = current.prompt;
  ui.meaning.textContent = current.meaning;
  ui.phrase.classList.toggle("sentence", current.prompt.length > 6);
  resetMeter();
  controls("ready", "Press Record and wait for “Speak now”.");
}

function update({total, remaining}) {
  const count = total - remaining.length;
  const perRound = total / rounds.length;
  ui.count.textContent = count + " of " + total + " saved";
  rounds.forEach((bar, i) => {
    const fraction = Math.max(0, Math.min(1, count / perRound - i));
    bar.style.width = (100 * fraction) + "%";
  });
  const previous = current;
  current = remaining[0];
  ui.prompt.hidden = true;
  ui.milestone.hidden = false;
  if (!current) {
    ui.milestone.textContent = "All three rounds saved";
    controls("done", "Thanks! Your recordings are on this computer. You can close the page and stop the server.");
    return;
  }
  ui.position.textContent = "Prompt " + (count % perRound + 1) + " of " + perRound;
  if (previous && previous.round !== current.round) {
    ui.milestone.textContent = "Round " + previous.round + " saved";
    ui.next.textContent = "Start round " + current.round;
    controls("pause", current.round === 3
      ? "If you can, come back later for the last round. We’ll use these fresh takes to check the recognizer."
      : "Take a short break, or keep going when you’re ready.");
    return;
  }
  showPrompt();
}

function stopPlayback() {
  if (playback) {
    playback.onended = null;
    playback.stop();
    playback = null;
  }
  ui.listen.textContent = "Listen";
}

async function listen() {
  if (playback) return stopPlayback();
  await context.resume();
  if (state !== "review" || playback) return;
  const buffer = context.createBuffer(1, take.length, context.sampleRate);
  buffer.copyToChannel(take, 0);
  playback = context.createBufferSource();
  playback.buffer = buffer;
  playback.connect(context.destination);
  playback.onended = stopPlayback;
  playback.start();
  ui.listen.textContent = "Stop audio";
}

function releaseMic() {
  input?.getTracks().forEach(track => track.stop());
  input = null;
  if (worklet) {
    worklet.port.close();
    worklet.disconnect();
    worklet = null;
  }
}

function stopRecording() {
  if (state !== "recording") return;
  controls("stopping", "Finishing recording…");
  worklet.port.postMessage("stop");
}

function review(samples) {
  releaseMic();
  take = samples;
  let peak = 0;
  let active = 0;
  for (let i = 0; i < take.length; i++) {
    peak = Math.max(peak, Math.abs(take[i]));
    if (Math.abs(take[i]) > 0.01) active++;
  }
  let warning;
  if (take.length < context.sampleRate / 4) warning = "Too short. Retake and leave a little silence on each side.";
  else if (peak < 1 / 65536) warning = "No sound. Check your microphone and retake.";
  else if (take.length === context.sampleRate * 15) warning = "Time limit reached. Listen for a cut-off ending.";
  else if (peak >= .999) warning = "Possible clipping. Listen or move back and retake.";
  else if (active < context.sampleRate * .02) warning = "Very little sound. Check your microphone and listen before saving.";
  controls("review", warning || "Save if you said the whole prompt. Your accent doesn’t need to be perfect.", !!warning);
}

async function start() {
  stopPlayback();
  controls("starting", "Waiting for your microphone…");
  try {
    if (!navigator.mediaDevices) throw new Error("Open the local address in a browser with microphone support.");
    if (!context) {
      context = new AudioContext();
      await context.audioWorklet.addModule("/pcm.js");
    }
    await context.resume();
    input = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, autoGainControl: false, echoCancellation: false, noiseSuppression: false,
    }});
    const source = context.createMediaStreamSource(input);
    worklet = new AudioWorkletNode(context, "capture", { channelCount: 1, channelCountMode: "explicit" });
    const data = new Float32Array(context.sampleRate * 15);
    let used = 0;
    resetMeter();
    worklet.port.onmessage = ({data: block}) => {
      if (block === null) return review(data.slice(0, used));
      const part = block.subarray(0, data.length - used);
      data.set(part, used);
      used += part.length;
      let peak = 0;
      for (const sample of part) peak = Math.max(peak, Math.abs(sample));
      const bar = bars.shift();
      bar.style.height = Math.min(43, 3 + Math.sqrt(peak) * 65) + "px";
      bars.push(ui.wave.appendChild(bar));
      ui.time.textContent = (used / context.sampleRate).toFixed(1) + " s";
      if (used === data.length) stopRecording();
    };
    worklet.onprocessorerror = () => {
      releaseMic();
      controls("ready", "The microphone stopped. Please retry.", true);
    };
    input.getAudioTracks()[0].onended = stopRecording;
    source.connect(worklet).connect(context.destination);
    take = null;
    controls("recording", "Speak now. Press Stop when you finish.");
  } catch (error) {
    releaseMic();
    if (!take && context) {
      await context.close();
      context = null;
    }
    controls(take ? "review" : "ready", "Couldn’t start recording. Check microphone access. " + error.message, true);
  }
}

async function request(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

async function save() {
  stopPlayback();
  controls("saving", "Saving on this computer…");
  const pcm = new DataView(new ArrayBuffer(take.length * 2));
  take.forEach((x, i) => pcm.setInt16(i * 2, Math.max(-32768, Math.min(32767, Math.round(x * 32768))), true));
  const params = new URLSearchParams({id: current.id, rate: context.sampleRate});
  try {
    const result = await request(takesUrl + "?" + params, {
      method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: pcm,
    });
    take = null;
    update(result);
  } catch (error) {
    controls("review", "Couldn’t confirm save. " + error.message, true);
  }
}

async function loadPrompts() {
  controls("loading", "Loading your prompts…");
  let progress;
  try {
    progress = await request(takesUrl);
  } catch (error) {
    controls("error", "Can’t load prompts. Check that the local recording server is running, then retry. " + error.message, true);
    return;
  }
  update(progress);
}

ui.retry.onclick = loadPrompts;
ui.record.onclick = () => state === "recording" ? stopRecording() : start();
ui.next.onclick = showPrompt;
ui.listen.onclick = listen;
ui.save.onclick = save;
// Keep native Enter/Space activation when navigating buttons with Tab.
// A pointer click should leave the advertised global shortcuts available.
document.addEventListener("click", event => {
  if (event.detail > 0) event.target.closest("button")?.blur();
});
document.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.target.closest("button")) return;
  const action = event.code === "Space" ? (state === "review" ? ui.listen : ui.record)
    : event.key === "Enter" ? ui.save : event.code === "KeyR" && state === "review" ? ui.record : null;
  if (!action || action.hidden) return;
  event.preventDefault();
  if (!event.repeat) action.click();
});
window.addEventListener("pagehide", releaseMic);
loadPrompts();
