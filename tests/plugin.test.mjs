import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const builtPluginPath = path.join(root, "desktop", "plugin.js");
const v02WasmPath = path.join(root, "assets", "rnnoise-v02.wasm");
const v01WasmPath = path.join(root, "assets", "rnnoise-v01.wasm");

function extractConstString(source, constName) {
  const marker = `const ${constName} = `;
  const idx = source.indexOf(marker);
  assert.ok(idx >= 0, `Could not find ${constName} in desktop/plugin.js`);
  const rest = source.slice(idx + marker.length);
  const lineEnd = rest.indexOf(";\n");
  assert.ok(lineEnd > 0, `Could not find end of ${constName}`);
  return JSON.parse(rest.slice(0, lineEnd));
}

function makeHarmonicVoice(rate, samples) {
  const out = new Float32Array(samples);
  for (let i = 0; i < samples; i++) {
    const t = i / rate;
    out[i] =
      0.28 * Math.sin(2 * Math.PI * 180 * t) +
      0.18 * Math.sin(2 * Math.PI * 360 * t) +
      0.12 * Math.sin(2 * Math.PI * 540 * t) +
      0.08 * Math.sin(2 * Math.PI * 900 * t);
  }
  return out;
}

function makeBroadbandNoise(samples) {
  const out = new Float32Array(samples);
  let seed = 0x12345678;
  for (let i = 0; i < samples; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    out[i] = ((seed / 0xffffffff) * 2 - 1) * 0.12;
  }
  return out;
}

function rms(signal, start = 0) {
  let sum = 0;
  for (let i = start; i < signal.length; i++) sum += signal[i] * signal[i];
  return Math.sqrt(sum / Math.max(1, signal.length - start));
}

function instantiateWorkletFromBuiltPlugin(rate) {
  const built = fs.readFileSync(builtPluginPath, "utf8");
  const workletCode = extractConstString(built, "WORKLET_SOURCE");
  const messages = [];
  let Registered = null;

  const sandbox = {
    sampleRate: rate,
    currentFrame: 0,
    WebAssembly,
    Float32Array,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int8Array,
    Int16Array,
    Int32Array,
    ArrayBuffer,
    DataView,
    Math,
    Number,
    Object,
    Array,
    Promise,
    Error,
    TypeError,
    TextDecoder,
    console,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = {
          postMessage: (m) => messages.push(m),
          onmessage: null
        };
      }
    },
    registerProcessor: (name, ctor) => {
      assert.equal(name, "hermes-voice-aec-denoise");
      Registered = ctor;
    }
  };
  vm.createContext(sandbox);
  vm.runInContext(workletCode, sandbox);
  assert.ok(Registered, "registerProcessor was not called");
  return { ProcessorCtor: Registered, messages, sandbox };
}

function runSignal(processor, signal) {
  const out = new Float32Array(signal.length);
  for (let offset = 0; offset < signal.length; offset += 128) {
    const size = Math.min(128, signal.length - offset);
    const inChunk = signal.subarray(offset, offset + size);
    const outChunk = new Float32Array(size);
    processor.process([[inChunk]], [[outChunk]]);
    out.set(outChunk, offset);
  }
  return out;
}

test("built desktop/plugin.js stays under Hermes Desktop 512 KiB limit with valid imports only", () => {
  const built = fs.readFileSync(builtPluginPath, "utf8");
  const bytes = Buffer.byteLength(built, "utf8");
  assert.ok(bytes > 100_000, "desktop/plugin.js looks unexpectedly small");
  assert.ok(bytes < 512 * 1024, `desktop/plugin.js is ${bytes} bytes (> 512 KiB)`);

  const allowed = new Set(["@hermes/plugin-sdk", "react", "react/jsx-runtime"]);
  const imports = [...built.matchAll(/^\s*import\s+[\s\S]*?from\s+["']([^"']+)["']/gm)].map((m) => m[1]);
  assert.ok(imports.length >= 3, "Expected SDK and React imports");
  for (const spec of imports) {
    assert.ok(allowed.has(spec), `Forbidden import specifier: ${spec}`);
  }
});

test("worklet runs RNNoise v0.2 synchronously at 48 kHz and 44.1 kHz, crushing broadband noise and passing voice", () => {
  const v02Wasm = new Uint8Array(fs.readFileSync(v02WasmPath));

  for (const rate of [48000, 44100]) {
    const { ProcessorCtor, messages } = instantiateWorkletFromBuiltPlugin(rate);
    const proc = new ProcessorCtor({
      processorOptions: {
        wasmBinary: v02Wasm,
        modelVersion: "0.2",
        enabled: true,
        preset: "balanced",
        playing: false
      }
    });

    const noise = makeBroadbandNoise(Math.floor(rate * 0.4));
    const outNoise = runSignal(proc, noise);
    const noiseTelemetry = messages.at(-1);
    assert.ok(noiseTelemetry && noiseTelemetry.ready, `RNNoise v0.2 not ready at ${rate} Hz`);
    assert.ok(
      rms(outNoise, Math.floor(rate * 0.15)) < rms(noise, Math.floor(rate * 0.15)) * 0.1,
      `Expected >20 dB noise suppression at ${rate} Hz`
    );
    assert.ok(noiseTelemetry.vad < 0.25, `Expected low VAD on noise, got ${noiseTelemetry.vad}`);

    messages.length = 0;
    const voice = makeHarmonicVoice(rate, Math.floor(rate * 0.4));
    const outVoice = runSignal(proc, voice);
    const voiceTelemetry = messages.at(-1);
    assert.ok(voiceTelemetry.vad > 0.75, `Expected high VAD on voice, got ${voiceTelemetry.vad}`);
    assert.ok(rms(outVoice, Math.floor(rate * 0.1)) > 0.12, "Expected clean voice passthrough");

    // Clean dispose stops further processing
    proc.port.onmessage({ data: { type: "dispose" } });
    assert.equal(proc.process([[new Float32Array(128)]], [[new Float32Array(128)]]), false);
  }
});

test("worklet runs compact RNNoise v0.1 standalone fallback asynchronously", async () => {
  const v01Wasm = new Uint8Array(fs.readFileSync(v01WasmPath));
  const { ProcessorCtor, messages } = instantiateWorkletFromBuiltPlugin(48000);
  const proc = new ProcessorCtor({
    processorOptions: {
      wasmBinary: v01Wasm,
      modelVersion: "0.1",
      enabled: true,
      preset: "balanced",
      playing: true
    }
  });

  await new Promise((resolve) => setTimeout(resolve, 40));

  const voice = makeHarmonicVoice(48000, 48000 * 0.35);
  const outVoice = runSignal(proc, voice);
  const telemetry = messages.at(-1);
  assert.ok(telemetry && telemetry.ready, "RNNoise v0.1 fallback did not initialize");
  assert.ok(telemetry.vad > 0.75, `Expected high VAD on voice, got ${telemetry.vad}`);
  assert.ok(rms(outVoice, 4800) > 0.1, "Expected voice to pass through during playback");

  proc.port.onmessage({ data: { type: "dispose" } });
});

test("worklet Reference PBFDAF AEC crushes delayed reverberant speaker echo while preserving double-talk barge-in", () => {
  const v02Wasm = new Uint8Array(fs.readFileSync(v02WasmPath));
  const rate = 48000;
  const refRate = 16000;
  const { ProcessorCtor, messages } = instantiateWorkletFromBuiltPlugin(rate);
  const proc = new ProcessorCtor({
    processorOptions: {
      wasmBinary: v02Wasm,
      modelVersion: "0.2",
      enabled: true,
      preset: "balanced",
      playing: true
    }
  });

  // 5 seconds at 16 kHz far-end TTS signal (modulated multi-formant voice)
  const totalSec = 5;
  const refLen = refRate * totalSec;
  const far16k = new Float32Array(refLen);
  let seed = 1337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  for (let i = 0; i < refLen; i++) {
    const t = i / refRate;
    const syll = 0.55 + 0.45 * Math.sin(2 * Math.PI * 3.6 * t);
    const f0 = 190 + 30 * Math.sin(2 * Math.PI * 1.4 * t);
    far16k[i] =
      0.42 *
      syll *
      (0.45 * Math.sin(2 * Math.PI * f0 * t) +
        0.3 * Math.sin(2 * Math.PI * (f0 * 2.7) * t) +
        0.18 * Math.sin(2 * Math.PI * (f0 * 5.1) * t) +
        0.1 * rand());
  }

  // Realistic room impulse response at 48 kHz: 75 ms delay (3600 samples) + reflections + speaker nonlinearity
  const micLen = rate * totalSec;
  const mic = new Float32Array(micLen);
  const nearEnd = new Float32Array(micLen);
  const taps = [
    [3600, 0.55],
    [3690, -0.28],
    [3920, 0.22],
    [4300, -0.16],
    [4950, 0.11],
    [5800, -0.07]
  ];

  // User interrupts during seconds 3.2..4.6 (double-talk!)
  for (let i = Math.floor(3.2 * rate); i < Math.floor(4.6 * rate); i++) {
    const t = i / rate;
    const syll = 0.65 + 0.35 * Math.sin(2 * Math.PI * 4.4 * t);
    const f0 = 126 + 18 * Math.cos(2 * Math.PI * 1.8 * t);
    nearEnd[i] =
      0.34 *
      syll *
      (0.5 * Math.sin(2 * Math.PI * f0 * t) +
        0.35 * Math.sin(2 * Math.PI * (f0 * 3.1) * t) +
        0.2 * Math.sin(2 * Math.PI * (f0 * 6.2) * t));
  }

  for (let i = 0; i < micLen; i++) {
    let echo = 0;
    for (const [d, g] of taps) {
      const srcIdx = i - d;
      if (srcIdx >= 0) {
        const refIdx = Math.min(refLen - 1, Math.floor(srcIdx / 3));
        echo += g * far16k[refIdx];
      }
    }
    echo = Math.tanh(echo * 1.35) / 1.35;
    mic[i] = echo + nearEnd[i] + 0.002 * rand();
  }

  // Feed far-end reference in 0.5 s chunks ahead of playback, matching plugin-main.js
  const out = new Float32Array(micLen);
  const chunkRef = refRate / 2;
  let nextRefFeedSample = 0;
  for (let pos = 0; pos + 128 <= micLen; pos += 128) {
    const curRefSample = Math.floor(pos / 3);
    if (curRefSample >= nextRefFeedSample && nextRefFeedSample < refLen) {
      const slice = far16k.subarray(nextRefFeedSample, Math.min(refLen, nextRefFeedSample + chunkRef));
      proc.port.onmessage({
        data: { type: "refChunk", samples: slice, delaySamples: Math.max(0, nextRefFeedSample - curRefSample) }
      });
      nextRefFeedSample += chunkRef;
    }
    const inBlock = mic.subarray(pos, pos + 128);
    const outBlock = new Float32Array(128);
    proc.process([[inBlock]], [[outBlock]]);
    out.set(outBlock, pos);
  }

  const rmsWindow = (buf, s0, s1) => {
    const a = Math.floor(s0 * rate);
    const b = Math.floor(s1 * rate);
    let sum = 0;
    for (let i = a; i < b; i++) sum += buf[i] * buf[i];
    return Math.sqrt(sum / (b - a));
  };

  // 0. Cold-start window (first 500 ms before adaptive filter weights warm up)
  // must already clamp speaker echo by >= 18 dB so a brand-new voice session
  // never self-interrupts on its very first sentence.
  const coldIn = rmsWindow(mic, 0.1, 0.5);
  const coldOut = rmsWindow(out, 0.1, 0.5);
  const coldReductionDb = 20 * Math.log10((coldIn + 1e-9) / (coldOut + 1e-9));
  assert.ok(
    coldReductionDb >= 18,
    `Expected >=18 dB cold-start (0.1..0.5s) echo suppression, got ${coldReductionDb.toFixed(1)} dB`
  );

  const echoIn = rmsWindow(mic, 1.0, 3.0);
  const echoOut = rmsWindow(out, 1.0, 3.0);
  const echoReductionDb = 20 * Math.log10((echoIn + 1e-9) / (echoOut + 1e-9));

  const dtOut = rmsWindow(out, 3.5, 4.5);
  const dtOverEchoDb = 20 * Math.log10((dtOut + 1e-9) / (echoOut + 1e-9));

  assert.ok(
    echoReductionDb >= 25,
    `Expected >=25 dB speaker echo suppression, got ${echoReductionDb.toFixed(1)} dB (in=${echoIn.toFixed(4)}, out=${echoOut.toFixed(4)})`
  );
  assert.ok(
    dtOverEchoDb >= 15,
    `Expected double-talk voice >=15 dB above echo floor, got ${dtOverEchoDb.toFixed(1)} dB (dtOut=${dtOut.toFixed(4)}, echoOut=${echoOut.toFixed(4)})`
  );
  assert.ok(
    messages.some((m) => m.type === "telemetry" && m.refActive === true),
    "Expected live refActive telemetry from worklet"
  );

  // Post-barge-in recovery: even if `playing` stays true due to a missed stop event,
  // clearing the reference buffer must restore clean near-end voice passthrough within ~400 ms.
  proc.port.onmessage({ data: { type: "clearRef" } });
  const recoveryVoice = makeHarmonicVoice(rate, rate);
  const recoveryOut = runSignal(proc, recoveryVoice);
  assert.ok(
    rms(recoveryOut, Math.floor(rate * 0.5)) > rms(recoveryVoice, Math.floor(rate * 0.5)) * 0.75,
    "Expected clean post-barge-in voice passthrough once reference playback stops"
  );

  proc.port.onmessage({ data: { type: "dispose" } });
});

test("late worklet attach replays unread far-end AudioBufferSourceNode and local HTMLAudioElement references", async () => {
  const built = fs.readFileSync(builtPluginPath, "utf8");
  // Strip ESM imports/export default so we can instantiate plugin.register() in an isolated VM.
  const runnable = built
    .replace(/^\s*import\s+[\s\S]*?;\s*$/gm, "")
    .replace(/\bexport\s+default\s+\{/, "globalThis.__plugin = {");

  const postedMessages = [];
  const createEventTarget = () => {
    const map = new Map();
    return {
      addEventListener(type, fn) {
        if (!map.has(type)) map.set(type, []);
        map.get(type).push(fn);
      },
      dispatch(type) {
        for (const fn of map.get(type) || []) fn();
      }
    };
  };

  class FakeAudioBufferSourceNode {
    constructor(ctx, buffer) {
      Object.assign(this, createEventTarget());
      this.context = ctx;
      this.buffer = buffer;
    }
    start() {}
    stop() {}
  }

  class FakeHTMLAudioElement {
    constructor(src) {
      Object.assign(this, createEventTarget());
      this.src = src;
      this.currentSrc = src;
      this.currentTime = 0;
      this.paused = false;
      this.ended = false;
    }
    play() {
      return Promise.resolve();
    }
  }

  const fakeDecodedSamples = new Float32Array(48000);
  for (let i = 0; i < fakeDecodedSamples.length; i++) fakeDecodedSamples[i] = 0.25;
  const fakeDecodedBuffer = {
    numberOfChannels: 1,
    sampleRate: 48000,
    length: 48000,
    duration: 1.0,
    getChannelData: () => fakeDecodedSamples
  };

  let addModuleRelease = null;
  class FakeAudioContext {
    constructor() {
      this.sampleRate = 48000;
      this.state = "running";
      this.currentTime = 0;
      this.destination = {};
      this.audioWorklet = {
        addModule: () =>
          new Promise((resolve) => {
            addModuleRelease = resolve;
          })
      };
    }
    resume() {
      return Promise.resolve();
    }
    close() {
      this.state = "closed";
      return Promise.resolve();
    }
    decodeAudioData() {
      return Promise.resolve(fakeDecodedBuffer);
    }
    createMediaStreamSource() {
      return { connect() {}, disconnect() {} };
    }
    createMediaStreamDestination() {
      const outTrack = {
        getSettings: () => ({ echoCancellation: true }),
        stop() {}
      };
      return {
        stream: { getAudioTracks: () => [outTrack], getTracks: () => [outTrack] },
        disconnect() {}
      };
    }
    createGain() {
      return { gain: { value: 1 }, connect() {}, disconnect() {} };
    }
  }

  class FakeAudioWorkletNode {
    constructor() {
      this.port = {
        onmessage: null,
        postMessage: (msg) => postedMessages.push(msg)
      };
    }
    connect() {}
    disconnect() {}
  }

  const rawTrack = {
    ...createEventTarget(),
    getSettings: () => ({ echoCancellation: "all" }),
    stop() {}
  };
  const rawStream = {
    getAudioTracks: () => [rawTrack],
    getTracks: () => [rawTrack]
  };

  const sandbox = {
    console: { warn() {}, error() {}, log() {} },
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    performance,
    Date,
    Math,
    Number,
    Object,
    Array,
    Map,
    Set,
    Promise,
    Uint8Array,
    Float32Array,
    ArrayBuffer,
    Error,
    TypeError,
    DOMException,
    Blob: class {},
    URL: { createObjectURL: () => "blob:fake", revokeObjectURL() {} },
    atob: (s) => Buffer.from(s, "base64").toString("binary"),
    fetch: async () => ({ ok: true, arrayBuffer: async () => new ArrayBuffer(16) }),
    AudioContext: FakeAudioContext,
    AudioBufferSourceNode: FakeAudioBufferSourceNode,
    HTMLAudioElement: FakeHTMLAudioElement,
    AudioWorkletNode: FakeAudioWorkletNode,
    MediaStream: class {},
    navigator: {
      mediaDevices: {
        getUserMedia: async () => rawStream
      }
    },
    window: null,
    // Stubs for SDK/React symbols imported at top of desktop/plugin.js
    atom: (init) => {
      let v = init;
      return { get: () => v, set: (n) => { v = n; } };
    },
    useValue: (a) => a.get(),
    PALETTE_AREA: "palette",
    STATUSBAR_AREAS: { right: "right" },
    jsx: () => null,
    jsxs: () => null,
    Fragment: Symbol("Fragment"),
    useEffect: () => {},
    useRef: () => ({ current: null }),
    useState: (v) => [v, () => {}]
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;

  vm.createContext(sandbox);
  vm.runInContext(runnable, sandbox);

  let disposeFn = null;
  const fakeCtx = {
    storage: { get: () => undefined, set() {} },
    onDispose: (fn) => {
      disposeFn = fn;
    },
    registerMany() {},
    api: { fetch: async () => ({ ok: false }) },
    host: { notify() {} }
  };

  sandbox.__plugin.register(fakeCtx);

  try {
    // 1. Start TTS AudioBufferSourceNode + local HTMLAudioElement BEFORE worklet attaches!
    const ttsCtx = new FakeAudioContext();
    ttsCtx.currentTime = 1.0;
    const ttsSamples = new Float32Array(48000); // 1.0 s @ 48 kHz -> 16000 samples @ 16 kHz
    for (let i = 0; i < ttsSamples.length; i++) ttsSamples[i] = 0.5;
    const ttsBuffer = {
      numberOfChannels: 1,
      sampleRate: 48000,
      length: 48000,
      duration: 1.0,
      getChannelData: () => ttsSamples
    };
    const bufSrc = new FakeAudioBufferSourceNode(ttsCtx, ttsBuffer);
    bufSrc.start(1.0);

    const htmlEl = new FakeHTMLAudioElement("http://127.0.0.1:9119/api/tts/clip.mp3");
    await htmlEl.play();
    // Wait a tick for async decodeElementUrlTo16k to populate htmlElementRefs
    await new Promise((r) => setTimeout(r, 20));

    // Advance playback clock 250 ms while mic worklet is still initializing!
    ttsCtx.currentTime = 1.25;
    htmlEl.currentTime = 0.25;

    // 2. Now getUserMedia begins attaching the worklet asynchronously.
    const gumPromise = sandbox.navigator.mediaDevices.getUserMedia({ audio: true });
    await new Promise((r) => setTimeout(r, 20));
    assert.ok(addModuleRelease, "Expected audioWorklet.addModule to be awaited");
    addModuleRelease();
    await gumPromise;

    // 3. Newly attached worklet must immediately receive playing=true and unread refChunks!
    const playMsg = postedMessages.find((m) => m.type === "playback");
    assert.ok(playMsg && playMsg.playing === true, "Expected playing=true sync on late attach");

    const refMsgs = postedMessages.filter((m) => m.type === "refChunk");
    assert.ok(refMsgs.length >= 2, `Expected replayed refChunks, got ${refMsgs.length}`);

    // AudioBufferSourceNode started at 1.0s, attached at 1.25s -> ~0.75s = 12000 unread samples!
    const totalSamples = refMsgs.reduce((sum, m) => sum + m.samples.length, 0);
    assert.ok(
      totalSamples >= 12000,
      `Expected >=12000 replayed samples (0.75s remaining + HTMLAudio lookahead), got ${totalSamples}`
    );

    bufSrc.dispatch("ended");
    htmlEl.dispatch("ended");
  } finally {
    if (disposeFn) disposeFn();
  }
});
