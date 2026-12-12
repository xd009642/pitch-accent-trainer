// Pass mono PCM in small batches without routing microphone sound to speakers.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = new Float32Array(2048);
    this.used = 0;
    this.stopped = false;
    this.port.onmessage = () => {
      this.stopped = true;
      this.port.postMessage(this.samples.slice(0, this.used));
      this.port.postMessage(null);
    };
  }

  process(inputs) {
    if (this.stopped) return false;
    const input = inputs[0][0];
    if (input) {
      if (this.used + input.length > this.samples.length) {
        this.port.postMessage(this.samples.slice(0, this.used));
        this.used = 0;
        if (input.length > this.samples.length) this.samples = new Float32Array(input.length);
      }
      this.samples.set(input, this.used);
      this.used += input.length;
      if (this.used === this.samples.length) {
        this.port.postMessage(this.samples);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
