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
