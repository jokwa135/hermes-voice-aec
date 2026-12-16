// AudioWorkletProcessor body bundled into a Blob URL at runtime by desktop/plugin.js.
// Expects `createRnnoiseV02Sync` and `createRnnoiseV01Async` to be defined in the
// same Blob scope right above this file.

const RNNOISE_SAMPLE_RATE = 48000;
const RNNOISE_FRAME_SIZE = 480;
const PCM16_SCALE = 32768;
const RING_CAPACITY = 4096;
const TELEMETRY_HZ = 15;

const PRESETS = {
  light: {
    quietVad: 0.25,
    playbackVad: 0.62,
    quietFloorGain: 0.18,
    playbackFloorGain: 0.08
  },
  balanced: {
    quietVad: 0.42,
    playbackVad: 0.78,
    quietFloorGain: 0.08,
    playbackFloorGain: 0.03
  },
  strict: {
    quietVad: 0.55,
    playbackVad: 0.86,
    quietFloorGain: 0.04,
    playbackFloorGain: 0.015
  }
};

class FloatRing {
  constructor() {
    this.buffer = new Float32Array(RING_CAPACITY);
    this.readIdx = 0;
    this.writeIdx = 0;
    this.count = 0;
  }

  get length() {
    return this.count;
  }

  push(sample) {
    if (this.count >= RING_CAPACITY) {
      this.readIdx = (this.readIdx + 1) % RING_CAPACITY;
      this.count--;
    }
    this.buffer[this.writeIdx] = sample;
    this.writeIdx = (this.writeIdx + 1) % RING_CAPACITY;
    this.count++;
  }

  pushZeros(n) {
    for (let i = 0; i < n; i++) this.push(0);
  }

  pop() {
    if (this.count === 0) return 0;
    const v = this.buffer[this.readIdx];
    this.readIdx = (this.readIdx + 1) % RING_CAPACITY;
    this.count--;
    return v;
  }
}

class HermesVoiceAecProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super(options);
    const opts = (options && options.processorOptions) || {};
    this.mod = null;
    this.state = 0;
    this.framePtr = 0;
    this.disposed = false;
    this.enabled = opts.enabled !== false;
    this.playing = !!opts.playing;
    this.presetKey = PRESETS[opts.preset] ? opts.preset : "balanced";

    this.inRing = new FloatRing();
    this.outRing = new FloatRing();
    this.frameScratch = new Float32Array(RNNOISE_FRAME_SIZE);

    this.needsResample = Math.round(sampleRate) !== RNNOISE_SAMPLE_RATE;
    this.inPhase = 0;
    this.inPrev = 0;
    this.outPhase = 0;
    this.outPrev = 0;

    this.smoothedVad = 0;
    this.gateGain = 1;
    this.holdFrames = 0;
    this.received = 0;
    this.nextReport = sampleRate / TELEMETRY_HZ;

    // One-frame algorithmic lookahead (10 ms) prevents output underruns.
    const prefill = Math.ceil((RNNOISE_FRAME_SIZE * sampleRate) / RNNOISE_SAMPLE_RATE);
    this.outRing.pushZeros(prefill);

    this._initWasm(opts.wasmBinary, opts.modelVersion || "0.1");

    this.port.onmessage = (event) => {
      const msg = event && event.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "dispose") {
        this._teardown();
      } else if (msg.type === "config") {
        if (typeof msg.enabled === "boolean") this.enabled = msg.enabled;
        if (typeof msg.playing === "boolean") this.playing = msg.playing;
        if (typeof msg.preset === "string" && PRESETS[msg.preset]) this.presetKey = msg.preset;
      } else if (msg.type === "playback") {
        this.playing = !!msg.playing;
      }
    };
  }

  _attachMod(mod) {
    if (this.disposed || !mod) return;
    const state = mod._rnnoise_create();
    const ptr = mod._malloc(RNNOISE_FRAME_SIZE * 4);
    if (state && ptr) {
      this.mod = mod;
      this.state = state;
      this.framePtr = ptr;
    } else {
      if (ptr) mod._free(ptr);
      if (state) mod._rnnoise_destroy(state);
    }
  }

  _initWasm(wasmBinary, modelVersion) {
    if (!wasmBinary) return;
    if (modelVersion === "0.2" && typeof createRnnoiseV02Sync === "function") {
      try {
        this._attachMod(createRnnoiseV02Sync({ wasmBinary }));
        return;
      } catch {
        this.mod = null;
      }
    }
    if (typeof createRnnoiseV01Async === "function") {
      try {
        Promise.resolve(createRnnoiseV01Async({ wasmBinary }))
          .then((mod) => this._attachMod(mod))
          .catch(() => {
            this.mod = null;
          });
      } catch {
        this.mod = null;
      }
    }
  }

  _teardown() {
    if (this.disposed) return;
    this.disposed = true;
    if (this.mod) {
      if (this.framePtr) {
        this.mod._free(this.framePtr);
        this.framePtr = 0;
      }
      if (this.state) {
        this.mod._rnnoise_destroy(this.state);
        this.state = 0;
      }
      this.mod = null;
    }
  }

  _pushInputTo48k(input) {
    if (!this.needsResample) {
      for (let i = 0; i < input.length; i++) this.inRing.push(input[i]);
      return;
    }
    const step = sampleRate / RNNOISE_SAMPLE_RATE;
    let prev = this.inPrev;
    let phase = this.inPhase;
    for (let i = 0; i < input.length; i++) {
      const curr = input[i];
      while (phase < 1) {
        this.inRing.push(prev + (curr - prev) * phase);
        phase += step;
      }
      phase -= 1;
      prev = curr;
    }
    this.inPrev = prev;
    this.inPhase = phase;
  }

  _pushOutputFrom48k(frame48k) {
    if (!this.needsResample) {
      for (let i = 0; i < frame48k.length; i++) this.outRing.push(frame48k[i]);
      return;
    }
    const step = RNNOISE_SAMPLE_RATE / sampleRate;
    let prev = this.outPrev;
    let phase = this.outPhase;
    for (let i = 0; i < frame48k.length; i++) {
      const curr = frame48k[i];
      while (phase < 1) {
        this.outRing.push(prev + (curr - prev) * phase);
        phase += step;
      }
      phase -= 1;
      prev = curr;
    }
    this.outPrev = prev;
    this.outPhase = phase;
  }

  _processFrames() {
    const mod = this.mod;
    const preset = PRESETS[this.presetKey] || PRESETS.balanced;

    while (this.inRing.length >= RNNOISE_FRAME_SIZE) {
      if (!this.enabled || !mod || !this.state || !this.framePtr) {
        for (let i = 0; i < RNNOISE_FRAME_SIZE; i++) {
          this.frameScratch[i] = this.inRing.pop();
        }
        this._pushOutputFrom48k(this.frameScratch);
        continue;
      }

      const base = this.framePtr >> 2;
      const heap = mod.HEAPF32;
      for (let i = 0; i < RNNOISE_FRAME_SIZE; i++) {
        heap[base + i] = this.inRing.pop() * PCM16_SCALE;
      }

      const rawVad = mod._rnnoise_process_frame(this.state, this.framePtr, this.framePtr);
      const clampedVad = Number.isFinite(rawVad) ? Math.max(0, Math.min(1, rawVad)) : 0;
      const vadAlpha = clampedVad > this.smoothedVad ? 0.55 : 0.18;
      this.smoothedVad += vadAlpha * (clampedVad - this.smoothedVad);

      // Hangover (~180 ms quiet, ~100 ms during playback) prevents mid-word clipping.
      const threshold = this.playing ? preset.playbackVad : preset.quietVad;
      if (this.smoothedVad >= threshold) {
        this.holdFrames = this.playing ? 10 : 18;
      } else if (this.holdFrames > 0) {
        this.holdFrames--;
      }

      const floorGain = this.playing ? preset.playbackFloorGain : preset.quietFloorGain;
      const targetGain = this.holdFrames > 0 ? 1 : floorGain;
      const gainAlpha = targetGain > this.gateGain ? 0.65 : 0.22;
      this.gateGain += gainAlpha * (targetGain - this.gateGain);

      const scaleOut = this.gateGain / PCM16_SCALE;
      for (let i = 0; i < RNNOISE_FRAME_SIZE; i++) {
        const s = heap[base + i] * scaleOut;
        this.frameScratch[i] = s > 1 ? 1 : s < -1 ? -1 : s;
      }
      this._pushOutputFrom48k(this.frameScratch);
    }
  }

  process(inputs, outputs) {
    if (this.disposed) return false;
    const input = inputs[0] && inputs[0][0];
    const output = outputs[0] && outputs[0][0];
    if (!output) return true;

    const frameCount = output.length;
    if (input) {
      this._pushInputTo48k(input);
      this._processFrames();
    } else {
      this.outRing.pushZeros(frameCount);
    }

    for (let i = 0; i < frameCount; i++) {
      output[i] = this.outRing.pop();
    }

    this.received += frameCount;
    if (this.received >= this.nextReport) {
      this.nextReport += sampleRate / TELEMETRY_HZ;
      this.port.postMessage({
        type: "telemetry",
        vad: this.mod ? this.smoothedVad : 0,
        gate: this.gateGain,
        playing: this.playing,
        ready: !!this.mod
      });
    }

    return true;
  }
}

registerProcessor("hermes-voice-aec-denoise", HermesVoiceAecProcessor);
