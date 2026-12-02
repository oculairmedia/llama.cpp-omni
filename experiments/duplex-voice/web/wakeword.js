// openWakeWord in the browser (onnxruntime-web).
//
// Pipeline, matching openWakeWord's reference implementation:
//   16 kHz float audio, 1280-sample frames (80 ms)
//   -> melspectrogram.onnx   (frames -> mel rows, 32 bins; scaled x/10 + 2)
//   -> embedding_model.onnx  (76 mel rows -> one 96-dim embedding, every 8 mel rows)
//   -> <wake>.onnx           (last 16 embeddings -> score 0..1)
//
// The wake model is just a file name, so a custom phrase trained later drops in unchanged.
// All tuning (threshold, frames above threshold, cooldown) is read live on every frame.

const SR = 16000;
const FRAME = 1280;           // 80 ms
const MEL_CONTEXT = 76;       // mel rows per embedding window
const EMB_CONTEXT = 16;       // embeddings per wake decision
const MEL_PAD = 480;          // 3 * 160 samples of left context the mel model needs

export class WakeWord {
  constructor({ base = '/static/wakeword/', model = 'hey_jarvis_v0.1.onnx', ort, onDetect, onScore, tuning }) {
    this.base = base;
    this.modelName = model;
    this.ort = ort;
    this.onDetect = onDetect || (() => {});
    this.onScore = onScore || (() => {});
    // tuning is a live object: { threshold, framesAbove, cooldownMs }. Mutate it at runtime.
    this.tuning = tuning || { threshold: 0.5, framesAbove: 1, cooldownMs: 2000 };
    this.reset();
  }

  reset() {
    this.pcm = new Float32Array(0);
    // Seed with ones, as the reference does, so the first embedding window is full.
    this.mel = Array.from({ length: MEL_CONTEXT }, () => new Float32Array(32).fill(1));
    this.emb = [];          // rows of 96
    this.above = 0;
    this.lastFire = -Infinity;
    this.lastScore = 0;
  }

  async load() {
    const opt = { executionProviders: ['wasm'] };
    const [mel, emb, wake] = await Promise.all([
      this.ort.InferenceSession.create(this.base + 'melspectrogram.onnx', opt),
      this.ort.InferenceSession.create(this.base + 'embedding_model.onnx', opt),
      this.ort.InferenceSession.create(this.base + this.modelName, opt),
    ]);
    this.melS = mel; this.embS = emb; this.wakeS = wake;
    this.reset();
    return this;
  }

  async setModel(name) {
    this.wakeS = await this.ort.InferenceSession.create(this.base + name,
                                                        { executionProviders: ['wasm'] });
    this.modelName = name;
    this.emb = []; this.above = 0;
  }

  // Feed arbitrary-length 16 kHz float audio. Resolves after all whole frames are scored.
  async feed(samples) {
    if (!this.wakeS) return;
    const merged = new Float32Array(this.pcm.length + samples.length);
    merged.set(this.pcm); merged.set(samples, this.pcm.length);
    this.pcm = merged;
    // Keep MEL_PAD samples of history before each frame for the mel model's window.
    while (this.pcm.length >= MEL_PAD + FRAME) {
      const win = this.pcm.subarray(0, MEL_PAD + FRAME);
      await this._frame(win);
      this.pcm = this.pcm.slice(FRAME);
    }
  }

  async _frame(win) {
    const ort = this.ort;
    // openWakeWord feeds int16-range values to the mel model.
    const scaled = new Float32Array(win.length);
    for (let i = 0; i < win.length; i++) scaled[i] = Math.max(-1, Math.min(1, win[i])) * 32767;
    const melOut = await this.melS.run({ [this.melS.inputNames[0]]: new ort.Tensor('float32', scaled, [1, scaled.length]) });
    const m = melOut[this.melS.outputNames[0]];
    // Output shape is (1, 1, rows, 32): rows come from the element count, not dims[0].
    const bins = m.dims[m.dims.length - 1], rows = m.data.length / bins;
    for (let r = 0; r < rows; r++) {
      const row = new Float32Array(bins);
      for (let b = 0; b < bins; b++) row[b] = m.data[r * bins + b] / 10 + 2;
      this.mel.push(row);
    }
    // Reference cadence: one embedding per 80 ms frame over the newest 76 mel rows.
    if (this.mel.length > 970) this.mel.splice(0, this.mel.length - 970);
    const ctx = this.mel.slice(-MEL_CONTEXT);
    const flat = new Float32Array(MEL_CONTEXT * 32);
    ctx.forEach((row, i) => flat.set(row, i * 32));
    const embOut = await this.embS.run({ [this.embS.inputNames[0]]: new ort.Tensor('float32', flat, [1, MEL_CONTEXT, 32, 1]) });
    this.emb.push(Float32Array.from(embOut[this.embS.outputNames[0]].data));
    if (this.emb.length > EMB_CONTEXT) this.emb.shift();
    if (this.emb.length < EMB_CONTEXT) return;

    const e = new Float32Array(EMB_CONTEXT * 96);
    this.emb.forEach((row, i) => e.set(row, i * 96));
    const wOut = await this.wakeS.run({ [this.wakeS.inputNames[0]]: new ort.Tensor('float32', e, [1, EMB_CONTEXT, 96]) });
    const score = wOut[this.wakeS.outputNames[0]].data[0];
    this.lastScore = score;
    this.onScore(score);

    const t = this.tuning;
    const now = performance.now();
    this.above = score >= t.threshold ? this.above + 1 : 0;
    if (this.above >= t.framesAbove && now - this.lastFire >= t.cooldownMs) {
      this.lastFire = now;
      this.above = 0;
      this.onDetect({ score, model: this.modelName });
    }
  }
}
