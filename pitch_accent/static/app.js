const ui = Object.fromEntries(
  [...document.querySelectorAll("[id]")].map(element => [element.id, element]),
);
const svgNS = "http://www.w3.org/2000/svg";
const ink = "var(--measured)";
const targetInk = "var(--target)";
const maxBytes = 8 * 1024 * 1024;
let take = null;
let takeMetadata = null;
let takeURL = null;
let recorder = null;
let acquiringMicrophone = false;
let autoplay = null;
let busy = false;
let drills = [];
let inferredPrompt = null;
let previewTimer;
let previewVersion = 0;

function svgNode(parent, tag, attrs, text) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function graph(container, width, height, title, minWidth = width) {
  container.replaceChildren();
  const svg = svgNode(container, "svg", {
    viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title,
  });
  svg.style.minWidth = `${minWidth}px`;
  return svg;
}

function drawLines(svg, values, x, y, attrs, breaks = new Set()) {
  let d = "";
  let connected = false;
  values.forEach((value, index) => {
    if (breaks.has(index)) connected = false;
    if (value === null) {
      connected = false;
    } else {
      d += `${connected ? "L" : "M"}${x(index)} ${y(value)} `;
      connected = true;
    }
  });
  return svgNode(svg, "path", { d, fill: "none", ...attrs });
}

function guideParams() {
  return new URLSearchParams({
    prompt: ui.prompt.value || inferredPrompt?.text || "",
    reading: ui.reading.value || inferredPrompt?.reading || "",
    target: ui.target.value,
  });
}

function drawPreview(plan) {
  const groups = plan.phrases.length ? plan.phrases : [
    { text: ui.prompt.value || plan.mora.join(""), offset: 0, pattern: plan.target },
  ];
  ui["preview-source"].textContent = plan.target_source;
  for (const { text, offset, pattern } of groups) {
    const kana = plan.mora.slice(offset, offset + pattern.length);
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    caption.lang = "ja";
    caption.textContent = text;
    const chart = document.createElement("div");
    chart.className = "chart";
    figure.append(caption, chart);
    ui["preview-curves"].append(figure);

    const width = Math.max(98, kana.length * 44);
    figure.style.flexBasis = `${width}px`;
    const x = i => (i + 0.5) * width / kana.length;
    const y = level => level === "H" ? 22 : 61;
    const label = kana.map((k, i) => `${k} ${pattern[i] === "H" ? "high" : "low"}`).join(", ");
    const svg = graph(chart, width, 106, label);
    svg.style.maxWidth = `${groups.length === 1 ? width * 1.2 : width}px`;
    drawLines(svg, [...pattern], x, y, { stroke: targetInk, "stroke-width": 2.5 });
    kana.forEach((k, i) => {
      const attrs = { x: x(i), "text-anchor": "middle" };
      svgNode(svg, "circle", { cx: x(i), cy: y(pattern[i]), r: 10, fill: targetInk });
      svgNode(svg, "text", { ...attrs, y: y(pattern[i]) + 4, class: "level" }, pattern[i]);
      svgNode(svg, "text", { ...attrs, y: 94, class: "kana", lang: "ja" }, k);
    });
  }
  const checks = groups.map(group => group.open_jtalk);
  let check = "";
  if (checks.includes("reading differs")) check = " Open JTalk suggests a different reading. Check the kana.";
  else if (checks.includes("differs")) check = " Open JTalk suggests different pitch or phrasing.";
  else if (checks.includes("agrees")) check = " Open JTalk agrees with this estimate.";
  ui["preview-note"].textContent = "H is high, L is low. Each dot marks one mora." +
    (groups.length > 1 ? " Start each phrase on its own pitch." : "") +
    (plan.mora.includes("っ") ? " Keep the beat for っ silent." : "") + check;
}

function updatePreview({ composing = false, delay = 0 } = {}) {
  clearTimeout(previewTimer);
  const version = ++previewVersion;
  const params = guideParams();
  const show = [...params.values()].some(value => value.trim());
  ui.preview.hidden = !show;
  ui.empty.hidden = show;
  ui["result-title"].textContent = show && !ui.result.hidden ? "Previous take" : "Your pitch";
  ui["preview-curves"].replaceChildren();
  ui["preview-source"].textContent = "";
  ui["preview-note"].textContent = "";
  if (!show || composing) return;

  // Only a prompt edit invalidates the reference. A take can finish first.
  previewTimer = setTimeout(async () => {
    ui["preview-note"].textContent = "Finding the pitch pattern…";
    try {
      const response = await fetch(`/api/preview?${params}`);
      const plan = await response.json();
      if (version !== previewVersion) return;
      if (!response.ok) throw new Error(plan.error);
      drawPreview(plan);
    } catch (error) {
      if (version === previewVersion) ui["preview-note"].textContent = error.message;
    }
  }, delay);
}

// Use the same semitone scale across phrases, but center each phrase on its
// own register. The timeline below keeps absolute Hz and recording time.
function sentenceTrace(svg, data, x, semitones) {
  const centers = [];
  const samples = [];
  const positions = [];
  const breaks = new Set();
  let frame = 0;
  for (const {offset, count} of data.phrases) {
    const voiced = semitones.slice(offset, offset + count).filter(value => value !== null);
    if (!voiced.length) continue;
    const center = (Math.min(...voiced) + Math.max(...voiced)) / 2;
    breaks.add(samples.length);
    for (let i = offset; i < offset + count; i++) {
      const {start, end, hz} = data.mora[i];
      centers[i] = center;
      if (hz === null || (i && start > data.mora[i - 1].end)) breaks.add(samples.length);
      if (hz === null) continue;
      while (frame < data.f0.length && data.f0[frame][0] < end) {
        const [time, pitch] = data.f0[frame++];
        if (time < start) continue;
        positions.push(x(i - .5 + (time - start) / (end - start)));
        samples.push(pitch === null ? null : 12 * Math.log2(pitch / data.pitch_reference_hz) - center);
      }
    }
  }
  const medians = semitones.map((v, i) => v === null ? null : v - centers[i]);
  const extent = Math.max(2, ...samples.map(Math.abs), ...medians.map(Math.abs));
  const y = value => 62 - 36 * value / extent;
  drawLines(svg, samples, i => positions[i], y,
    { stroke: ink, "stroke-width": 2, "data-pitch-trace": "" }, breaks);
  return medians.map(value => value === null ? null : y(value));
}

function moraDiagram(data) {
  const count = data.mora.length;
  const width = Math.max(350, 40 * count + 36);
  const x = index => 30 + (width - 60) * (index + 0.5) / count;
  const svg = graph(ui.diagram, width, 152,
    data.accent ? "Estimated high and low pitch by mora. Missing points are unmeasured."
      : "Relative pitch by mora. Missing points are unvoiced or uncertain.",
    Math.min(width, 42 * count + 30));
  for (const y of [32, 62, 92]) {
    svgNode(svg, "line", { x1: 12, x2: width - 12, y1: y, y2: y, stroke: "var(--grid)" });
  }
  const pitches = data.mora.map(item => item.hz);
  const semitones = pitches.map(hz => hz === null ? null : 12 * Math.log2(hz / data.pitch_reference_hz));
  const voiced = semitones.filter(value => value !== null);
  const low = Math.min(-2, ...voiced);
  const high = Math.max(2, ...voiced);
  const measuredY = value => 98 - (value - low) * 72 / (high - low);
  const levelY = value => value === "H" ? 34 : 90;
  const breaks = new Set(data.phrases.slice(1).map(p => p.offset));
  for (const i of breaks) {
    svgNode(svg, "line", { x1: x(i - .5), x2: x(i - .5), y1: 14, y2: 137,
      stroke: "var(--edge)", "stroke-dasharray": "3 3" });
  }
  if (data.target) {
    const levels = [...data.target];
    drawLines(svg, levels, x, levelY,
      { stroke: targetInk, "stroke-width": 2.5, "stroke-dasharray": "5 4" }, breaks);
    levels.forEach((level, i) => svgNode(svg, "circle", {
      cx: x(i), cy: levelY(level), r: 8, fill: "var(--surface)", stroke: targetInk, "stroke-width": 2,
    }));
  }
  const contour = data.accent
    ? pitches.map((hz, i) => hz === null ? null : data.accent.levels[i])
    : semitones;
  const contourY = data.accent ? levelY : measuredY;
  const sentence = !data.accent && data.phrases.length;
  const points = sentence ? sentenceTrace(svg, data, x, semitones) : contour.map(contourY);
  if (!sentence) drawLines(svg, contour, x, contourY, { stroke: ink, "stroke-width": 3 }, breaks);
  data.mora.forEach((item, i) => {
    const value = contour[i];
    const particle = data.particle && i === count - 1;
    if (value !== null) {
      const point = svgNode(svg, "circle", {
        cx: x(i), cy: points[i], r: 5.5, fill: particle ? "var(--surface)" : ink,
        stroke: ink, "stroke-width": 2,
      });
      svgNode(point, "title", {}, `${item.kana} · ${item.hz} Hz`);
    } else {
      svgNode(svg, "text", { x: x(i), y: 109, "text-anchor": "middle" }, "–");
    }
    svgNode(svg, "text", { class: "kana", x: x(i), y: 133, "text-anchor": "middle", lang: "ja" },
      item.kana);
  });
}

function timeline(data) {
  const width = 630;
  const left = 52;
  const right = width - 14;
  const top = 14;
  const bottom = 108;
  const x = seconds => left + (right - left) * seconds / data.duration;
  const pitches = data.f0.map(([, hz]) => hz);
  const audible = pitches.filter(hz => hz !== null);
  const low = Math.floor((Math.min(...audible) - 10) / 25) * 25;
  const high = Math.ceil((Math.max(...audible) + 10) / 25) * 25;
  const y = hz => bottom - (bottom - top) * (hz - low) / (high - low);
  const svg = graph(ui.timeline, width, 140,
    "Fundamental frequency in hertz across the recording", 380);
  for (const [i, item] of data.mora.entries()) {
    if (!data.alignment_warning && item.pronunciation?.reason !== "uncertain_timing" && i % 2 === 0) {
      svgNode(svg, "rect", {
        x: x(item.start), y: top, width: x(item.end) - x(item.start),
        height: bottom - top, fill: "var(--canvas)",
      });
    }
  }
  for (const hz of [low, high]) {
    svgNode(svg, "line", { x1: left, x2: right, y1: y(hz), y2: y(hz), stroke: "var(--grid)" });
    svgNode(svg, "text", { x: left - 7, y: y(hz) + 4, "text-anchor": "end" }, `${hz} Hz`);
  }
  drawLines(svg, pitches, index => x(data.f0[index][0]), y, { stroke: ink, "stroke-width": 2 });
  for (let i = 0; i <= 4; i++) {
    const seconds = data.duration * i / 4;
    svgNode(svg, "text", { x: x(seconds), y: 130, "text-anchor": i === 4 ? "end" : "middle" },
      `${seconds.toFixed(2)} s`);
  }
}

let audioContext;
let decodedTake;
let currentClip;

function stopClip() {
  if (!currentClip) return;
  currentClip.source?.stop();
  currentClip.button.removeAttribute("aria-current");
  currentClip = null;
}

async function playClip(button, item) {
  stopClip();
  ui.player.pause();
  ui["guide-audio"].pause();
  const clip = { button };
  currentClip = clip;
  button.setAttribute("aria-current", "true");
  try {
    audioContext ??= new AudioContext();
    await audioContext.resume();
    if (clip !== currentClip) return;
    // A mora can be shorter than the interval between media timeupdate events.
    // Schedule its end on the audio clock, independent of UI refresh timing.
    decodedTake ??= take.arrayBuffer().then(bytes => audioContext.decodeAudioData(bytes));
    const buffer = await decodedTake;
    if (clip !== currentClip) return;
    const source = audioContext.createBufferSource();
    source.buffer = buffer;
    source.connect(audioContext.destination);
    source.onended = () => {
      if (currentClip === clip) {
        button.removeAttribute("aria-current");
        currentClip = null;
      }
    };
    source.start(0, item.start, item.end - item.start);
    clip.source = source;
  } catch (error) {
    if (currentClip !== clip) return;
    decodedTake = null;
    stopClip();
    status(`Could not play this mora. ${error.message}`, true);
  }
}

function renderCoaching(data, usable) {
  ui.phrases.replaceChildren();
  ui.phrases.hidden = !usable || !data.phrases.length;
  for (const phrase of data.phrases) {
    const card = document.createElement("div");
    const label = document.createElement("strong");
    label.lang = "ja";
    label.textContent = phrase.text;
    const pattern = document.createElement("span");
    pattern.textContent = phrase.pattern;
    const moves = data.feedback.filter(pair => pair.index >= phrase.offset &&
      pair.index < phrase.offset + phrase.count);
    const compared = moves.filter(pair => pair.match !== null);
    const detail = document.createElement("small");
    detail.textContent = compared.length ?
      `${compared.filter(pair => pair.match).length}/${compared.length} compatible` : "Target only";
    if (moves.some(pair => pair.reason === "uncertain_drop")) {
      detail.textContent = (compared.length ? detail.textContent + " · " : "") + "Drop timing unclear";
    }
    if (moves.some(pair => pair.reason === "final_rise")) detail.textContent += " · Final rise";
    if (phrase.open_jtalk === "differs") detail.textContent += " · Estimates differ";
    if (phrase.open_jtalk === "reading differs") detail.textContent += " · Check reading";
    card.append(label, pattern, detail);
    ui.phrases.append(card);
  }
  ui.pace.hidden = !data.pace;
  ui["pace-values"].replaceChildren();
  if (data.pace) {
    const p = data.pace;
    for (const [value, name] of [[p.articulation, "mora/s speaking"], [p.overall, "mora/s overall"], [p.pauses, "s paused"]]) {
      const cell = document.createElement("div");
      const amount = document.createElement("strong");
      amount.textContent = value.toFixed(2);
      cell.append(amount, document.createTextNode(name));
      ui["pace-values"].append(cell);
    }
    ui["pace-note"].textContent = p.reference ?
      `Read speech in JVS · middle 80% at ${p.reference.join("–")} mora/s while speaking. Pace varies with style.` :
      "Short take · use a sentence of at least 10 spoken mora for a pace comparison.";
  }
  const scoring = usable && data.mora.some(m => m.pronunciation);
  ui["support-title"].hidden = ui["support-note"].hidden = !scoring;
  ui["support-note"].textContent =
    "Tap to replay. Scores show how strongly the audio supports each mora out of 100. Low scores are worth a listen. A dash means the sound may be reduced, devoiced or difficult to score.";
  ui["sound-hint"].textContent = "";
}

function soundDescription(item) {
  const p = item.pronunciation;
  if (!p) return "";
  if (p.reason === "uncertain_timing") return "Uncertain timing. No individual score or replay.";
  if (p.reason === "uncertain_length") return "The model suggested っ, but the vowel stayed voiced. Length ungraded.";
  if (p.reason === "reduction") return `Possible contraction · heard as part of ${p.variant}. No individual score.`;
  if (p.reason === "possible_devoicing") return "This vowel may be devoiced in natural speech. No score.";
  let text = `${item.kana} · acoustic support ${p.score}/100.`;
  if (p.score < 50) text += p.alternative ? ` Compare it with ${p.alternative}.` : " The model heard little evidence of a separate beat.";
  if (/^[らりるれろ]/u.test(item.kana)) text += " Try a light, brief tongue tap behind the upper teeth. This score covers the whole mora.";
  return text;
}

function render(data) {
  inferredPrompt = !data.prompted && data.target && data.transcript
    ? { text: data.transcript, reading: data.reading } : null;
  ui.result.hidden = false;
  ui["result-title"].textContent = "Your pitch";
  ui.method.textContent = data.accent?.model ? `${data.method} · ${data.accent.model}` : data.method;
  if (data.pitch_tracker === "sequence+praat") ui.method.textContent += " · Praat recovery";
  const voiced = data.mora.filter(mora => mora.hz !== null).length;
  const drop = data.drop;
  let summary = `${voiced} of ${data.mora.length} mora with measurable pitch.`;
  if (data.accent) {
    const [first, second] = data.accent.candidates;
    summary += ` Estimated pattern: ${data.accent.levels}.`;
    if (second !== undefined) {
      summary += " Flat or final accent. Add が after the word to hear the difference.";
    } else if (first === 0) {
      summary += " Flat pattern.";
    } else {
      summary += ` Drop after ${data.mora[first - 1].kana} (mora ${first}).`;
    }
  } else if (drop?.state === "fall") {
    const label = data.mora[drop.after - 1].kana;
    summary += ` Audible drop after ${label} (mora ${drop.after}).`;
  } else if (drop?.state === "no_internal_fall") {
    summary += " No clear drop within the recording.";
  } else if (drop?.state === "multiple") {
    summary += " Multiple drops in this take.";
  }
  const usableTiming = !data.alignment_warning;
  const uncertain = data.mora.filter(item => item.pronunciation?.reason === "uncertain_timing");
  if (data.alignment_recovered) summary += " Tentative estimate. Timing was stable across repeat checks, but the sounds were less clear.";
  if (uncertain.length) summary += " Uncertain timing for " + uncertain.map(m => m.kana).join("、") + ". Only reliable intervals are scored.";
  ui["aligned-reading"].hidden = !data.prompted;
  ui["aligned-reading"].textContent = (usableTiming ? "Aligned reading · " : "Expected reading · ") + data.reading;
  ui["recognition-details"].hidden = !data.recognized && !data.transcript && !data.phones.length;
  ui["recognition-details"].open = !data.prompted;
  renderCoaching(data, usableTiming);
  ui["use-transcript"].hidden = !data.transcript;
  ui["use-transcript"].onclick = () => {
    choose({word: data.transcript, reading: "", target: "", particle: false});
    ui.prompt.focus();
    status("Check the text and choose Analyze again to update the pitch target.");
  };
  const missing = data.mora.filter(m => m.hz === null && m.pronunciation?.reason !== "uncertain_timing");
  ui["pitch-gaps"].hidden = !usableTiming || !missing.length;
  const gaps = [];
  if (missing.some(m => m.kana === "っ")) gaps.push("The closure っ has no pitch.");
  if (missing.some(m => m.kana !== "っ")) {
    gaps.push("A dash marks too little steady voicing to measure.");
    if (data.mora.some((m, i) => m.hz === null &&
        ((m.kana === "す" && i === data.mora.length - 1) ||
         (m.kana === "し" && ["た", "て"].includes(data.mora[i + 1]?.kana))))) {
      gaps.push("The vowel in final す or in し before た or て can naturally be devoiced.");
    } else {
      gaps.push("This can happen naturally with quiet or devoiced vowels.");
    }
  }
  ui["pitch-gaps"].textContent = gaps.join(" ");
  ui.summary.hidden = !usableTiming;
  ui.summary.textContent = summary;
  ui.legend.hidden = !usableTiming;
  ui.diagram.hidden = !usableTiming;
  ui["mora-clips"].hidden = !usableTiming;
  ui.correct.hidden = !data.recognized;
  ui.correct.onclick = () => {
    ui.reading.value = data.recognized;
    updatePreview();
    ui.overrides.open = true;
    ui.reading.focus();
    status("Check the kana and choose Analyze again to reuse this take.");
  };
  const guesses = [];
  if (data.transcript) guesses.push("Transcript · " + data.transcript);
  if (data.recognized && data.recognized !== data.transcript) guesses.push("Recognized kana · " + data.recognized);
  if (data.phones.length) guesses.push("Recognized phones · " + data.phones.map(phone => phone.ipa).join(" "));
  ui.recognized.hidden = !guesses.length;
  ui.recognized.textContent = guesses.join(" · ");
  if (data.target && data.target_options.length) {
    const location = data.prompted ? ui["aligned-reading"] : ui.recognized;
    location.textContent += ` · Other UniDic patterns · ${data.target_options.join(" or ")}`;
  }
  if (!data.prompted && data.transcript) {
    ui["support-note"].textContent += " The model chose the words. Check the transcript before judging the scores.";
  }
  ui["measured-key"].textContent = data.accent ? "Estimated H/L" :
    data.phrases.length ? "Pitch within each phrase · dots show medians" : "Your contour";
  ui["target-key"].hidden = !data.target;
  ui["target-key"].textContent = data.target_source ?? "Target H/L";
  if (usableTiming) moraDiagram(data);
  timeline(data);
  const firstMismatch = data.feedback.find(entry => entry.match === false);
  const measured = data.feedback.filter(entry => entry.match !== null);
  if (data.alignment_warning) {
    ui.feedback.textContent = data.alignment_warning;
  } else if (data.coaching_note) {
    ui.feedback.textContent = data.coaching_note;
  } else if (firstMismatch) {
    const { from, to, expected } = firstMismatch;
    const cue = expected === "level" ? "Keep your pitch steady" :
      (expected === "rise" ? "Raise your pitch" : "Lower your pitch");
    ui.feedback.textContent = `${cue} from ${from} to ${to}, then record again.`;
  } else if (data.feedback.some(pair => pair.reason === "uncertain_drop")) {
    ui.feedback.textContent = "Pitch drop detected. Its exact timing is unclear, so those transitions are ungraded.";
  } else if (measured.length) {
    ui.feedback.textContent = !uncertain.length && measured.length === data.feedback.length ?
      "The pitch movements match this target." : "The measurable pitch movements match this target.";
  } else if (data.target_options.length) {
    ui.feedback.textContent = `UniDic lists several targets (${data.target_options.join(" or ")}). Choose one in the target field.`;
  } else if (!data.target && (data.transcript || data.prompt) && ui["mode-info"].dataset.sentences) {
    ui.feedback.textContent = "No matching pitch target. Check the kanji and kana, or enter a pattern.";
  } else {
    ui.feedback.textContent = data.target ? "Try again with a clear, steady voice for pitch feedback." : "";
  }
  ui["mora-clips"].replaceChildren();
  if (!usableTiming) return;
  for (const item of data.mora) {
    const button = document.createElement("button");
    button.type = "button";
    button.lang = "ja";
    button.textContent = item.kana;
    const sound = soundDescription(item);
    if (item.pronunciation) {
      const mark = document.createElement("span");
      const score = item.pronunciation.score;
      mark.textContent = score ?? "–";
      if (score !== null && score < 50) button.classList.add("review-sound");
      button.append(mark);
    }
    const description = `${item.start.toFixed(2)}–${item.end.toFixed(2)} s · ${item.hz ?? "unmeasured"}${item.hz ? " Hz" : ""}`;
    button.title = description + " " + sound;
    const unavailable = item.end <= item.start || item.pronunciation?.reason === "uncertain_timing";
    button.setAttribute("aria-label", unavailable ? `${item.kana}. ${sound}` : `Play ${item.kana}, ${description} ${sound}`);
    button.dataset.unavailable = String(unavailable);
    button.addEventListener("click", () => {
      ui["sound-hint"].textContent = sound;
      playClip(button, item);
    });
    ui["mora-clips"].append(button);
  }
}

function status(message, error = false) {
  ui.status.textContent = message;
  ui.status.classList.toggle("error", error);
}

function updateControls() {
  const canRecord = navigator.mediaDevices?.getUserMedia && window.AudioContext && window.AudioWorkletNode;
  const recording = acquiringMicrophone || !!recorder;
  const locked = busy || recording || !!autoplay;
  ui.record.disabled = !canRecord || busy || acquiringMicrophone || (!!autoplay && !recorder);
  ui.autoplay.disabled = !autoplay && (!canRecord || busy || recording);
  ui.autoplay.textContent = autoplay ? "End autoplay" : "Start autoplay";
  ui.autoplay.setAttribute("aria-pressed", String(!!autoplay));
  ui["autoplay-prompt"].hidden = !autoplay;
  for (const control of [ui.prompt, ui.reading, ui.target, ui.particle, ui.recognize, ui.random, ui.correct, ui["use-transcript"],
    ui.archive, ui.file, ui.sample, ui.guide, ui.praat, ui["read-seconds"],
    ...ui.drills.querySelectorAll("button"), ...ui["mora-clips"].querySelectorAll("button")]) {
    control.disabled = locked || control.dataset.unavailable === "true";
  }
  ui["native-speaker"].disabled = locked || !ui.archive.checked;
  ui.retry.disabled = locked || !take;
}

async function analyzeTake() {
  if (busy || !take || recorder || acquiringMicrophone) return;
  busy = true;
  updateControls();
  stopClip();
  ui.result.hidden = true;
  ui.method.textContent = "";
  status("Analyzing pitch…");
  try {
    const query = new URLSearchParams({
      prompt: ui.prompt.value, reading: ui.reading.value, target: ui.target.value,
      particle: String(ui.particle.checked),
      praat: String(ui.praat.checked),
    });
    const headers = { "Content-Type": "application/octet-stream" };
    if (takeMetadata && ui.archive.checked) {
      headers["X-Practice-Take"] = takeMetadata.id;
      headers["X-Practice-Native-Speaker"] = String(takeMetadata.nativeSpeaker);
    }
    const response = await fetch(`/api/analyze?${query}`, {
      method: "POST",
      headers,
      body: take,
    });
    const data = await response.json();
    const saved = data.saved_take ? "Saved locally · " + data.saved_take.slice(0, 8) : "";
    if (!response.ok) throw new Error([data.error, saved].filter(Boolean).join(" "));
    render(data);
    status(saved);
    return { saved };
  } catch (error) {
    status(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
}

function useTake(blob, metadata = null) {
  if (blob.size > maxBytes) {
    status("Choose a recording smaller than 8 MiB.", true);
    return;
  }
  if (takeURL) URL.revokeObjectURL(takeURL);
  stopClip();
  decodedTake = null;
  take = blob;
  takeMetadata = metadata;
  takeURL = URL.createObjectURL(blob);
  ui.player.src = takeURL;
  ui.player.hidden = false;
  updateControls();
  return analyzeTake();
}

function choose(drill) {
  inferredPrompt = null;
  ui["guide-audio"].pause();
  ui.prompt.value = drill.word;
  ui.reading.value = drill.reading;
  ui.target.value = drill.target;
  ui.particle.checked = drill.particle;
  drills.forEach(({ button, word }) => button.setAttribute("aria-pressed", String(word === drill.word)));
  updatePreview();
}

ui["cancel-countdown"].addEventListener("click", () => recorder.stop());
ui.countdown.addEventListener("cancel", event => {
  event.preventDefault();
  recorder.stop();
});

function endAutoplay() {
  if (!autoplay) return;
  clearTimeout(autoplay.timer);
  if (autoplay.previous) choose(autoplay.previous);
  autoplay = null;
  updateControls();
}

function leavePractice() {
  if (!autoplay) return;
  endAutoplay();
  recorder?.cancel();
  if (!busy) status("Autoplay ended.");
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) leavePractice();
});
window.addEventListener("pagehide", leavePractice);

ui.record.addEventListener("click", () => {
  if (recorder) recorder.stop();
  else startRecording();
});

async function startRecording(session = null) {
  acquiringMicrophone = true;
  stopClip();
  ui.player.pause();
  ui["guide-audio"].pause();
  status("Waiting for your microphone…");
  updateControls();

  let context, stream, worklet;
  function release() {
    window.removeEventListener("pagehide", cancel);
    ui.countdown.close();
    if (worklet) {
      worklet.onprocessorerror = null;
      worklet.port.onmessage = null;
      worklet.port.close();
      worklet.disconnect();
    }
    stream?.getTracks().forEach(track => {
      track.onended = null;
      track.stop();
    });
    context?.close();
    recorder = null;
    ui.record.setAttribute("aria-pressed", "false");
    ui["record-label"].textContent = "Record";
    updateControls();
  }
  function cancel() {
    endAutoplay();
    release();
    status("");
    ui.record.focus({ preventScroll: true });
  }
  function interrupted() {
    endAutoplay();
    release();
    status("The microphone stopped. Please retry.", true);
  }

  try {
    context = new AudioContext();
    await context.resume();
    await context.audioWorklet.addModule("/pcm.js");
    if (session && session !== autoplay) return release();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, autoGainControl: false, echoCancellation: false, noiseSuppression: false },
    });
    // Permission can arrive after the user ended autoplay or switched tabs.
    if (session && session !== autoplay) return release();
    const source = context.createMediaStreamSource(stream);
    worklet = new AudioWorkletNode(context, "capture", { channelCount: 1, channelCountMode: "explicit" });
    const recording = new PracticeRecording(context.sampleRate);
    let stopping = false;
    function stop() {
      if (recording.countdown) return cancel();
      if (stopping) return;
      stopping = true;
      if (session) session.previous = null;
      worklet.port.postMessage("stop");
    }
    function showCue() {
      const seconds = recording.countdown;
      if (seconds) {
        ui["countdown-number"].textContent = seconds;
        if (!ui.countdown.open) {
          status("");
          ui["record-label"].textContent = "Get ready";
          ui["countdown-prompt"].textContent = ui.prompt.value.trim() || ui.reading.value.trim();
          ui.countdown.showModal();
        }
      } else {
        ui.countdown.close();
        ui["record-label"].textContent = "Stop recording";
        status("Speak now.");
        ui.record.focus({ preventScroll: true });
      }
    }
    worklet.port.onmessage = async ({data: block}) => {
      if (block === null) {
        // A correction still belongs to the original speaker after a handover.
        const metadata = ui.archive.checked ? {
          id: crypto.randomUUID().replaceAll("-", ""),
          nativeSpeaker: ui["native-speaker"].checked,
        } : null;
        release();
        const analysis = await useTake(recording.wav(), metadata);
        if (session && session === autoplay) {
          if (analysis && !recording.full) session.advance(analysis.saved);
          else endAutoplay();
        }
        return;
      }
      const seconds = recording.countdown;
      recording.push(block);
      if (seconds !== recording.countdown) showCue();
      if (recording.full) stop();
    };
    worklet.onprocessorerror = interrupted;
    stream.getAudioTracks()[0].onended = interrupted;
    source.connect(worklet).connect(context.destination);
    window.addEventListener("pagehide", cancel);
    recorder = { stop, cancel };
    ui.record.setAttribute("aria-pressed", "true");
    showCue();
  } catch (error) {
    endAutoplay();
    release();
    status(`Microphone unavailable. ${error.message}`, true);
  } finally {
    acquiringMicrophone = false;
    updateControls();
  }
}

ui.guide.addEventListener("click", async () => {
  stopClip();
  const player = ui["guide-audio"];
  if (!player.paused) {
    player.pause();
    return;
  }
  const url = `/api/guide?${guideParams()}`;
  ui.player.pause();
  player.src = url;
  try {
    await player.play();
    status("");
  } catch (error) {
    if (error.name === "AbortError" || player.getAttribute("src") !== url) return;
    let message = "Could not play the pitch tones.";
    try {
      const response = await fetch(url);
      if (!response.ok) message = (await response.json()).error ?? message;
    } catch {
      // Keep the playback error when the local server is unavailable.
    }
    status(message, true);
  }
});

const guideAudio = ui["guide-audio"];
guideAudio.addEventListener("playing", () => ui.guide.setAttribute("aria-pressed", "true"));
for (const event of ["pause", "ended", "error"]) {
  guideAudio.addEventListener(event, () => ui.guide.setAttribute("aria-pressed", "false"));
}
ui.player.addEventListener("play", () => {
  stopClip();
  if (recorder || acquiringMicrophone || autoplay) ui.player.pause();
  else guideAudio.pause();
});

ui.file.addEventListener("change", () => {
  const file = ui.file.files[0];
  if (file) useTake(file);
  ui.file.value = "";
});
ui.practice.addEventListener("submit", event => {
  event.preventDefault();
  analyzeTake();
});
ui.prompt.addEventListener("input", () => {
  inferredPrompt = null;
  ui.reading.value = "";
  ui.target.value = "";
  ui.particle.checked = false;
  drills.forEach(({ button }) => button.setAttribute("aria-pressed", "false"));
});
for (const input of [ui.prompt, ui.reading, ui.target]) {
  input.addEventListener("input", event => {
    guideAudio.pause();
    updatePreview({ composing: event.isComposing, delay: 250 });
  });
  input.addEventListener("compositionend", () => updatePreview({ delay: 250 }));
}
ui.recognize.addEventListener("click", () => {
  choose({ word: "", reading: "", target: "", particle: false });
  ui.prompt.focus();
});

async function initialize() {
  const response = await fetch("/api/practice");
  if (!response.ok) throw new Error("Could not load the practice prompts.");
  const config = await response.json();
  ui["praat-option"].hidden = !config.praat_available;
  ui.praat.checked = config.praat;
  ui["archive-options"].hidden = !config.archive;
  ui["native-speaker"].checked = false;
  ui.archive.checked = false;
  if (config.archive) {
    try { ui.archive.checked = localStorage.getItem("practice.archive") !== "off"; }
    catch { ui.archive.checked = false; }
    ui.archive.addEventListener("change", () => {
      if (!ui.archive.checked) ui["native-speaker"].checked = false;
      updateControls();
      try { localStorage.setItem("practice.archive", ui.archive.checked ? "on" : "off"); }
      catch { status("Saving preference applies to this tab only."); }
    });
  }
  ui.recognize.hidden = !config.recognition;
  ui["mode-info"].textContent = config.recognition ?
    "Leave blank to recognize the kana from audio." : "Enter the word or phrase you plan to say.";
  if (config.sentences) {
    ui["mode-info"].dataset.sentences = "true";
    ui["mode-info"].textContent += " Sentence targets are estimates. Check the kanji for words that sound alike.";
  }
  else if (config.dictionary) ui["mode-info"].textContent += " UniDic supplies targets for common words.";
  drills = config.drills.map((drill, index) => {
    const button = document.createElement("button");
    button.className = "choice";
    const number = document.createElement("span");
    number.className = "data";
    number.setAttribute("aria-hidden", "true");
    number.textContent = String(index + 1).padStart(2, "0");
    button.type = "button";
    const word = document.createElement("strong");
    word.lang = "ja";
    word.textContent = drill.word;
    const meaning = document.createElement("span");
    meaning.className = "meaning";
    meaning.textContent = drill.meaning;
    button.append(number, word, meaning);
    ui.drills.append(button);
    button.addEventListener("click", () => choose(drill));
    return { ...drill, button };
  });
  choose(drills[0]);
  const pool = config.sentence_pool;
  let remaining = [];
  ui.random.hidden = !pool.length;
  ui["autoplay-options"].hidden = !pool.length;
  function randomSentence() {
    if (!remaining.length) remaining = [...pool];
    let index = Math.floor(Math.random() * remaining.length);
    if (remaining.length > 1 && remaining[index].word === ui.prompt.value) {
      index = (index + 1) % remaining.length;
    }
    const [sentence] = remaining.splice(index, 1);
    // Keep the reviewed reading even if the predictor chose another homograph.
    const { word, reading, target } = sentence;
    choose({ word, reading, target: config.sentences ? "" : target, particle: false });
  }
  ui.random.addEventListener("click", randomSentence);
  ui.autoplay.addEventListener("click", () => {
    if (autoplay) {
      recorder?.stop();
      endAutoplay();
      if (!recorder && !busy) status("Autoplay ended.");
      return;
    }
    stopClip();
    ui.player.pause();
    const seconds = Number(ui["read-seconds"].value);
    autoplay = {
      advance(saved = "") {
        // Until Stop commits this prompt, Analyze again belongs to the last take.
        this.previous = take ? {
          word: ui.prompt.value, reading: ui.reading.value,
          target: ui.target.value, particle: ui.particle.checked,
        } : null;
        randomSentence();
        ui["autoplay-prompt"].textContent = ui.prompt.value;
        const cue = `Read silently. Countdown starts in ${seconds} s.`;
        status(saved ? `${saved} · ${cue}` : cue);
        this.timer = setTimeout(() => startRecording(this), seconds * 1000);
      },
    };
    autoplay.advance();
    updateControls();
  });
  ui.sample.hidden = !config.sample;
  ui.sample.addEventListener("click", async () => {
    busy = true;
    updateControls();
    try {
      const response = await fetch("/sample.wav");
      if (!response.ok) throw new Error("Could not open the sample recording.");
      const sample = await response.blob();
      choose({ word: config.samplePrompt, reading: "", target: "", particle: false });
      busy = false;
      await useTake(sample);
    } catch (error) {
      status(error.message, true);
    } finally {
      busy = false;
      updateControls();
    }
  });
  updateControls();
  if (ui.record.disabled) status("Microphone recording is unavailable in this browser. Upload audio instead.");
}

initialize().catch(error => status(error.message, true));
