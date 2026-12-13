// Count actual microphone samples so a slow device start cannot eat the warm-up.
globalThis.PracticeRecording = class {
  constructor(rate) {
    this.rate = rate;
    this.cue = 3 * rate;
    // Keep a little room tone for speakers who anticipate the cue.
    this.lead = Math.round(rate / 4);
    this.position = 0;
    this.samples = new Float32Array(this.lead + Math.round(14.5 * rate));
  }

  get countdown() {
    return Math.max(0, Math.ceil((this.cue - this.position) / this.rate));
  }

  get full() {
    return this.position >= this.cue - this.lead + this.samples.length;
  }

  push(block) {
    const offset = this.position - (this.cue - this.lead);
    this.position += block.length;
    if (offset + block.length <= 0 || offset >= this.samples.length) return;
    const start = Math.max(0, -offset);
    this.samples.set(block.subarray(start, this.samples.length - offset), offset + start);
  }

  wav() {
    if (this.countdown) throw new Error("The microphone is still warming up.");
    const samples = this.samples.subarray(0, this.position - this.cue + this.lead);
    const data = new DataView(new ArrayBuffer(44 + samples.length * 2));
    const tag = (at, value) => {
      for (let i = 0; i < value.length; i++) data.setUint8(at + i, value.charCodeAt(i));
    };
    tag(0, "RIFF");
    data.setUint32(4, data.byteLength - 8, true);
    tag(8, "WAVEfmt ");
    data.setUint32(16, 16, true);
    data.setUint16(20, 1, true); // Linear PCM
    data.setUint16(22, 1, true); // Mono
    data.setUint32(24, this.rate, true);
    data.setUint32(28, this.rate * 2, true);
    data.setUint16(32, 2, true);
    data.setUint16(34, 16, true);
    tag(36, "data");
    data.setUint32(40, data.byteLength - 44, true);
    // Ease in over 5 ms so the cut itself can't introduce a click.
    const fade = Math.round(this.rate * 0.005);
    for (let i = 0; i < samples.length; i++) {
      const pcm = Math.round(samples[i] * Math.min(1, i / fade) * 32768);
      data.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, pcm)), true);
    }
    return new Blob([data], { type: "audio/wav" });
  }
};
