// AudioWorkletProcessor body for Hermes Voice AEC & Denoise.
// Runs inside the AudioWorkletGlobalScope (loaded from an in-memory Blob URL).
// Supports:
//   Stage 1: Two-Path PBFDAF Reference Acoustic Echo Canceller (16 kHz, 320 ms tail)
//            fed directly by Hermes TTS far-end playback audio (AudioBufferSourceNode
//            and HTMLAudioElement), with Wiener Residual Echo Suppression & double-talk
//            protection.
//   Stage 2: RNNoise v0.2 (sync WASM from backend) or RNNoise v0.1 (compact fallback)
//            at 48 kHz for broadband noise suppression & neural speech VAD telemetry.
//
// Injected by scripts/build.mjs above this file:
//   - createPartitionedAec, AEC_RATE, AEC_BLOCK
//   - createRnnoiseV02SyncModule(wasmBytes)
//   - createRnnoiseV01AsyncModule(wasmBytes)

const RNNOISE_SAMPLE_RATE = 48000;
const RNNOISE_FRAME_SIZE = 480;
const PCM16_SCALE = 32768;
const INV_PCM16_SCALE = 1 / PCM16_SCALE;
const REF_RING_SIZE = 65536; // ~4.1 s at 16 kHz (power of 2 for bitmask indexing)
const REF_RING_MASK = REF_RING_SIZE - 1;

const PRESET_PARAMS = {
  light: {
    playbackVadThreshold: 0.58,
    idleVadThreshold: 0.22,
    playbackFloorGain: 0.15,
    idleFloorGain: 0.42
  },
  balanced: {
    playbackVadThreshold: 0.68,
    idleVadThreshold: 0.28,
    playbackFloorGain: 0.06,
    idleFloorGain: 0.3
  },
  strict: {
    playbackVadThreshold: 0.78,
    idleVadThreshold: 0.34,
    playbackFloorGain: 0.02,
    idleFloorGain: 0.2
  }
};

function resampleLinear(input, outLength) {
  if (input.length === outLength) {
    return input;
  }
  const out = new Float32Array(outLength);
  if (outLength === 0 || input.length === 0) {
    return out;
  }
  // Exact 3:1 anti-aliased decimation (48 kHz -> 16 kHz) with zero phase drift
  if (input.length === outLength * 3) {
    const third = 1 / 3;
    for (let i = 0; i < outLength; i++) {
      const j = i * 3;
      out[i] = (input[j] + input[j + 1] + input[j + 2]) * third;
    }
    return out;
  }
  // Exact 1:3 linear interpolation (16 kHz -> 48 kHz) with continuous phase stride
  if (outLength === input.length * 3) {
    const last = input.length - 1;
    for (let i = 0; i < input.length; i++) {
      const a = input[i];
      const b = i < last ? input[i + 1] : a;
      const j = i * 3;
      out[j] = a;
      out[j + 1] = a + (b - a) * (1 / 3);
      out[j + 2] = a + (b - a) * (2 / 3);
    }
    return out;
  }
  const ratio = input.length / outLength;
  const maxIdx = input.length - 1;
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.min(maxIdx, Math.floor(pos));
    const next = Math.min(maxIdx, idx + 1);
    const frac = pos - Math.floor(pos);
    out[i] = input[idx] + (input[next] - input[idx]) * frac;
  }
  return out;
}

class HermesVoiceAecProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();

    const opts = (options && options.processorOptions) || {};
    this.enabled = opts.enabled !== false;
    this.preset = PRESET_PARAMS[opts.preset] ? opts.preset : "balanced";
    this.playbackActive = Boolean(opts.playing);
    this.disposed = false;

    this.modelVersion = opts.modelVersion || "0.1";
    this.module = null;
    this.state = 0;
    this.pcmPtr = 0;
    this.ready = false;

    this.hostSampleRate = typeof sampleRate === "number" && sampleRate > 0 ? sampleRate : RNNOISE_SAMPLE_RATE;

    // --- Stage 1: Reference-driven Two-Path PBFDAF AEC (16 kHz, 128-sample blocks) ---
    this.aec = createPartitionedAec({ preset: this.preset });
    this.refRing = new Float32Array(REF_RING_SIZE);
    this.refReadPos = 0;
    this.refWriteHorizon = 0;

    // Host <-> 16 kHz streaming buffers for AEC
    this.aecHostStep = Math.max(1, Math.round((AEC_BLOCK * this.hostSampleRate) / AEC_RATE));
    this.aecInQueue = new Float32Array(this.aecHostStep * 4);
    this.aecInCount = 0;
    this.aecOutQueue = new Float32Array(this.aecHostStep * 4);
    this.aecOutRead = 0;
    this.aecOutWrite = 0;
    this.aecRefBlock = new Float32Array(AEC_BLOCK);
    this.aecOutBlock = new Float32Array(AEC_BLOCK);
    this.aecStageOut = new Float32Array(128);

    // --- Stage 2: RNNoise 48 kHz frame accumulator ---
    this.hostFrameSize = Math.max(
      1,
      Math.round((RNNOISE_FRAME_SIZE * this.hostSampleRate) / RNNOISE_SAMPLE_RATE)
    );
    this.inQueue = new Float32Array(this.hostFrameSize * 4);
    this.inCount = 0;
    this.outQueue = new Float32Array(this.hostFrameSize * 4);
    this.outRead = 0;
    this.outWrite = 0;

    // Telemetry & gate smoothing
    this.smoothedGate = 1.0;
    this.lastVad = 0;
    this.lastErleDb = 0;
    this.lastRefActive = false;
    this.lastDoubleTalk = false;
    this.framesSinceTelemetry = 0;

    this.port.onmessage = (event) => {
      const msg = event && event.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "config") {
        if (typeof msg.enabled === "boolean") this.enabled = msg.enabled;
        if (typeof msg.preset === "string" && PRESET_PARAMS[msg.preset]) {
          this.preset = msg.preset;
          this.aec.setPreset(this.preset);
        }
        if (typeof msg.playing === "boolean") this.playbackActive = msg.playing;
      } else if (msg.type === "playback") {
        this.playbackActive = Boolean(msg.playing);
      } else if (msg.type === "refChunk") {
        this._enqueueRefChunk(msg.samples, msg.delaySamples || 0, Boolean(msg.append));
      } else if (msg.type === "clearRef") {
        this._clearFutureRef();
      } else if (msg.type === "dispose") {
        this._destroy();
      }
    };

    this._initRnnoise(opts.wasmBinary, this.modelVersion);
  }

  _enqueueRefChunk(samples, delaySamples, append) {
    if (!samples || !samples.length) return;
    const clampedDelay = Math.max(0, Math.min(REF_RING_SIZE - AEC_BLOCK - 1, delaySamples | 0));
    let start = this.refReadPos + clampedDelay;
    // Snap contiguous streaming chunks onto refWriteHorizon when within one AEC block
    // so quantized 128-sample read steps never cause seam overlap or clock drift.
    if (
      (append || Math.abs(start - this.refWriteHorizon) <= AEC_BLOCK) &&
      this.refWriteHorizon >= this.refReadPos &&
      this.refWriteHorizon - this.refReadPos < REF_RING_SIZE - AEC_BLOCK
    ) {
      start = this.refWriteHorizon;
    }
    const maxLen = Math.min(samples.length, REF_RING_SIZE - (start - this.refReadPos) - 1);
    for (let i = 0; i < maxLen; i++) {
      const idx = (start + i) & REF_RING_MASK;
      this.refRing[idx] += samples[i];
    }
    const endPos = start + maxLen;
    if (endPos > this.refWriteHorizon) {
      this.refWriteHorizon = endPos;
    }
  }

  _clearFutureRef() {
    // Zero unread future reference samples while keeping the current block clean
    const clearLen = Math.min(REF_RING_SIZE, Math.max(0, this.refWriteHorizon - this.refReadPos));
    for (let i = 0; i < clearLen; i++) {
      this.refRing[(this.refReadPos + i) & REF_RING_MASK] = 0;
    }
    this.refWriteHorizon = this.refReadPos;
  }

  _initRnnoise(wasmBinary, version) {
    if (!wasmBinary) return;
    try {
      const bytes = wasmBinary instanceof Uint8Array ? wasmBinary : new Uint8Array(wasmBinary);
      if (version === "0.2" && typeof createRnnoiseV02Sync === "function") {
        const mod = createRnnoiseV02Sync({ wasmBinary: bytes });
        this._attachModule(mod, "0.2");
        return;
      }
      if (typeof createRnnoiseV01Async === "function") {
        Promise.resolve(createRnnoiseV01Async({ wasmBinary: bytes }))
          .then((mod) => {
            if (!this.disposed) this._attachModule(mod, "0.1");
          })
          .catch(() => {});
      }
    } catch {
      // Fall back to AEC-only pass-through if WASM fails to instantiate.
    }
  }

  _attachModule(mod, version) {
    if (!mod || this.disposed) return;
    try {
      const state = mod._rnnoise_create();
      const pcmPtr = mod._malloc(RNNOISE_FRAME_SIZE * 4);
      if (!state || !pcmPtr) return;
      this.module = mod;
      this.state = state;
      this.pcmPtr = pcmPtr;
      this.modelVersion = version;
      this.ready = true;
      this.port.postMessage({ type: "ready", modelVersion: version });
    } catch {
      // Ignore init error; AEC pass-through stays active.
    }
  }

  _destroy() {
    this.disposed = true;
    this.ready = false;
    if (this.module) {
      try {
        if (this.pcmPtr) this.module._free(this.pcmPtr);
      } catch {
        // ignore
      }
      try {
        if (this.state) this.module._rnnoise_destroy(this.state);
      } catch {
        // ignore
      }
    }
    this.module = null;
    this.state = 0;
    this.pcmPtr = 0;
  }

  _runAecStage(input, output) {
    const n = input.length;

    // Push incoming host samples into AEC input queue
    if (this.aecInCount + n > this.aecInQueue.length) {
      const next = new Float32Array((this.aecInCount + n) * 2);
      next.set(this.aecInQueue.subarray(0, this.aecInCount));
      this.aecInQueue = next;
    }
    this.aecInQueue.set(input, this.aecInCount);
    this.aecInCount += n;

    while (this.aecInCount >= this.aecHostStep) {
      const hostChunk = this.aecInQueue.subarray(0, this.aecHostStep);
      const mic16k = resampleLinear(hostChunk, AEC_BLOCK);

      // Pop 128 samples from far-end reference ring and clear consumed slots
      for (let i = 0; i < AEC_BLOCK; i++) {
        const idx = (this.refReadPos + i) & REF_RING_MASK;
        this.aecRefBlock[i] = this.refRing[idx];
        this.refRing[idx] = 0;
      }
      this.refReadPos += AEC_BLOCK;
      if (this.refReadPos > this.refWriteHorizon) {
        this.refWriteHorizon = this.refReadPos;
      }

      const stats = this.aec.processBlock(
        mic16k,
        this.aecRefBlock,
        this.aecOutBlock,
        this.playbackActive
      );
      this.lastErleDb = stats.erleDb;
      this.lastRefActive = stats.refActive;
      this.lastDoubleTalk = stats.doubleTalk;

      // When far-end is inactive, pass through original full-band host samples untouched!
      const cleanedHost = stats.refActive
        ? resampleLinear(this.aecOutBlock, this.aecHostStep)
        : hostChunk;

      // Push to AEC output queue
      const avail = this.aecOutWrite - this.aecOutRead;
      if (this.aecOutWrite + this.aecHostStep > this.aecOutQueue.length) {
        if (avail > 0) {
          this.aecOutQueue.copyWithin(0, this.aecOutRead, this.aecOutWrite);
        }
        this.aecOutRead = 0;
        this.aecOutWrite = avail;
      }
      if (this.aecOutWrite + this.aecHostStep > this.aecOutQueue.length) {
        const next = new Float32Array((this.aecOutWrite + this.aecHostStep) * 2);
        next.set(this.aecOutQueue.subarray(0, this.aecOutWrite));
        this.aecOutQueue = next;
      }
      this.aecOutQueue.set(cleanedHost, this.aecOutWrite);
      this.aecOutWrite += this.aecHostStep;

      const rem = this.aecInCount - this.aecHostStep;
      if (rem > 0) {
        this.aecInQueue.copyWithin(0, this.aecHostStep, this.aecInCount);
      }
      this.aecInCount = rem;
    }

    const availOut = this.aecOutWrite - this.aecOutRead;
    if (availOut >= n) {
      output.set(this.aecOutQueue.subarray(this.aecOutRead, this.aecOutRead + n));
      this.aecOutRead += n;
      if (this.aecOutRead === this.aecOutWrite) {
        this.aecOutRead = 0;
        this.aecOutWrite = 0;
      }
    } else {
      output.fill(0);
    }
  }

  _processRnnoiseFrame(hostFrame) {
    const frame48 =
      hostFrame.length === RNNOISE_FRAME_SIZE
        ? hostFrame
        : resampleLinear(hostFrame, RNNOISE_FRAME_SIZE);

    const heap = this.module.HEAPF32;
    const base = this.pcmPtr >> 2;
    for (let i = 0; i < RNNOISE_FRAME_SIZE; i++) {
      heap[base + i] = frame48[i] * PCM16_SCALE;
    }

    const vad = this.module._rnnoise_process_frame(this.state, this.pcmPtr, this.pcmPtr);
    this.lastVad = typeof vad === "number" && Number.isFinite(vad) ? vad : 0;

    const params = PRESET_PARAMS[this.preset] || PRESET_PARAMS.balanced;
    // When Reference AEC is actively suppressing speaker echo and no double-talk is
    // present, hold the RNNoise post-gate tighter; open fast when user speech breaks through.
    const isEchoPhase = this.playbackActive || this.lastRefActive;
    const vadThreshold = isEchoPhase
      ? this.lastDoubleTalk
        ? params.idleVadThreshold + 0.1
        : params.playbackVadThreshold
      : params.idleVadThreshold;
    const floorGain = isEchoPhase ? params.playbackFloorGain : params.idleFloorGain;

    let targetGain = 1.0;
    if (this.lastVad < vadThreshold) {
      const ratio = Math.max(0, this.lastVad / Math.max(0.05, vadThreshold));
      targetGain = floorGain + (1.0 - floorGain) * ratio * ratio;
    }

    const alpha = targetGain > this.smoothedGate ? 0.5 : 0.18;
    this.smoothedGate += (targetGain - this.smoothedGate) * alpha;

    const denoised48 = new Float32Array(RNNOISE_FRAME_SIZE);
    const scale = INV_PCM16_SCALE * this.smoothedGate;
    for (let i = 0; i < RNNOISE_FRAME_SIZE; i++) {
      denoised48[i] = heap[base + i] * scale;
    }

    this.framesSinceTelemetry++;
    if (this.framesSinceTelemetry >= 8) {
      this.framesSinceTelemetry = 0;
      this.port.postMessage({
        type: "telemetry",
        ready: this.ready,
        vad: this.lastVad,
        gate: this.smoothedGate,
        playing: this.playbackActive,
        refActive: this.lastRefActive,
        doubleTalk: this.lastDoubleTalk,
        erleDb: this.lastErleDb
      });
    }

    return hostFrame.length === RNNOISE_FRAME_SIZE
      ? denoised48
      : resampleLinear(denoised48, hostFrame.length);
  }

  process(inputs, outputs) {
    if (this.disposed) return false;
    const inputChannel = inputs && inputs[0] && inputs[0][0];
    const outputChannel = outputs && outputs[0] && outputs[0][0];
    if (!inputChannel || !outputChannel) return true;

    if (!this.enabled) {
      outputChannel.set(inputChannel);
      return true;
    }

    // Stage 1: Reference-driven PBFDAF Acoustic Echo Canceller
    if (this.aecStageOut.length !== inputChannel.length) {
      this.aecStageOut = new Float32Array(inputChannel.length);
    }
    this._runAecStage(inputChannel, this.aecStageOut);

    if (!this.ready || !this.module) {
      outputChannel.set(this.aecStageOut);
      return true;
    }

    // Stage 2: RNNoise neural denoising & VAD gate
    const n = this.aecStageOut.length;
    if (this.inCount + n > this.inQueue.length) {
      const next = new Float32Array((this.inCount + n) * 2);
      next.set(this.inQueue.subarray(0, this.inCount));
      this.inQueue = next;
    }
    this.inQueue.set(this.aecStageOut, this.inCount);
    this.inCount += n;

    while (this.inCount >= this.hostFrameSize) {
      const frame = this.inQueue.subarray(0, this.hostFrameSize);
      const processed = this._processRnnoiseFrame(frame);

      const available = this.outWrite - this.outRead;
      if (this.outWrite + processed.length > this.outQueue.length) {
        if (available > 0) {
          this.outQueue.copyWithin(0, this.outRead, this.outWrite);
        }
        this.outRead = 0;
        this.outWrite = available;
      }
      if (this.outWrite + processed.length > this.outQueue.length) {
        const next = new Float32Array((this.outWrite + processed.length) * 2);
        next.set(this.outQueue.subarray(0, this.outWrite));
        this.outQueue = next;
      }
      this.outQueue.set(processed, this.outWrite);
      this.outWrite += processed.length;

      const remaining = this.inCount - this.hostFrameSize;
      if (remaining > 0) {
        this.inQueue.copyWithin(0, this.hostFrameSize, this.inCount);
      }
      this.inCount = remaining;
    }

    const availableOut = this.outWrite - this.outRead;
    if (availableOut >= outputChannel.length) {
      outputChannel.set(this.outQueue.subarray(this.outRead, this.outRead + outputChannel.length));
      this.outRead += outputChannel.length;
      if (this.outRead === this.outWrite) {
        this.outRead = 0;
        this.outWrite = 0;
      }
    } else {
      outputChannel.fill(0);
    }

    return true;
  }
}

registerProcessor("hermes-voice-aec-denoise", HermesVoiceAecProcessor);
