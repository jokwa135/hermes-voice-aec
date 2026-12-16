import {
  atom,
  Button,
  host,
  PALETTE_AREA,
  Popover,
  PopoverContent,
  PopoverTrigger,
  SegmentedControl,
  Separator,
  STATUSBAR_AREAS,
  StatusDot,
  Switch,
  useValue
} from "@hermes/plugin-sdk";
import { useCallback, useEffect, useState } from "react";
import { jsx, jsxs } from "react/jsx-runtime";

const PLUGIN_ID = "hermes-voice-aec";
const WORKLET_PROCESSOR_NAME = "hermes-voice-aec-denoise";
const PRESET_OPTIONS = [
  { id: "light", label: "Light" },
  { id: "balanced", label: "Balanced" },
  { id: "strict", label: "Strict" }
];

// Injected by scripts/build.mjs (self-contained worklet source + compact RNNoise v0.1 WASM fallback).
const WORKLET_SOURCE = __WORKLET_SOURCE__;
const RNNOISE_V01_WASM_B64 = __RNNOISE_V01_WASM_B64__;

// Reactive plugin state atoms (read imperatively in handlers, via useValue in leaves).
const $enabled = atom(true);
const $preset = atom("balanced");
const $activePipelines = atom(0);
const $aecMode = atom("idle"); // 'idle' | 'loopback' | 'standard' | 'off'
const $modelVersion = atom("0.1"); // '0.2' | '0.1'
const $vad = atom(0);
const $gate = atom(1);
const $erleDb = atom(0);
const $refActive = atom(false);
const $doubleTalk = atom(false);
const $playing = atom(false);
const $backendStatus = atom(null); // { platform, loopback_flag_configured, rnnoise_v02_available }
const $flagBusy = atom(false);

const AEC_REF_RATE = 16000;

function downmixAndResampleTo16k(audioBuffer, offsetSec = 0, durationSec = undefined) {
  if (!audioBuffer || !audioBuffer.numberOfChannels || !audioBuffer.length) return null;
  const srcRate = audioBuffer.sampleRate || 48000;
  const startSample = Math.max(0, Math.min(audioBuffer.length, Math.floor((offsetSec || 0) * srcRate)));
  const maxSamples = audioBuffer.length - startSample;
  const srcLen =
    typeof durationSec === "number" && Number.isFinite(durationSec) && durationSec > 0
      ? Math.min(maxSamples, Math.ceil(durationSec * srcRate))
      : maxSamples;
  if (srcLen <= 0) return null;

  const chCount = audioBuffer.numberOfChannels;
  const channels = [];
  for (let c = 0; c < chCount; c++) {
    channels.push(audioBuffer.getChannelData(c));
  }

  const outLen = Math.max(1, Math.round((srcLen * AEC_REF_RATE) / srcRate));
  const out = new Float32Array(outLen);
  const ratio = srcLen / outLen;
  const invCh = 1 / chCount;

  for (let i = 0; i < outLen; i++) {
    const pos = startSample + i * ratio;
    const idx = Math.min(audioBuffer.length - 1, Math.floor(pos));
    const next = Math.min(audioBuffer.length - 1, idx + 1);
    const frac = pos - Math.floor(pos);
    let sum = 0;
    for (let c = 0; c < chCount; c++) {
      const a = channels[c][idx];
      const b = channels[c][next];
      sum += a + (b - a) * frac;
    }
    out[i] = sum * invCh;
  }
  return out;
}

function decodeBase64ToBytes(b64) {
  const raw = atob(b64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) {
    bytes[i] = raw.charCodeAt(i);
  }
  return bytes;
}

let v01BytesCache = null;
function getV01Bytes() {
  if (!v01BytesCache) {
    v01BytesCache = decodeBase64ToBytes(RNNOISE_V01_WASM_B64);
  }
  return v01BytesCache;
}

let v02BytesCache = null;
let v02FetchPromise = null;

async function prefetchV02Wasm(ctx) {
  if (v02BytesCache) return v02BytesCache;
  if (!ctx || typeof ctx.rest !== "function") return null;
  if (!v02FetchPromise) {
    v02FetchPromise = ctx
      .rest("/rnnoise-v02", { timeoutMs: 8000 })
      .then((res) => {
        if (res && res.ok && typeof res.wasm_base64 === "string") {
          v02BytesCache = decodeBase64ToBytes(res.wasm_base64);
          $modelVersion.set("0.2");
          return v02BytesCache;
        }
        return null;
      })
      .catch(() => null);
  }
  return v02FetchPromise;
}

async function refreshBackendStatus(ctx) {
  if (!ctx || typeof ctx.rest !== "function") return null;
  try {
    const res = await ctx.rest("/status", { timeoutMs: 4000 });
    if (res && res.ok) {
      $backendStatus.set(res);
      return res;
    }
  } catch {
    // Standalone desktop-only mode (no Python backend half installed).
  }
  return null;
}

function isUnsupportedConstraintError(err) {
  if (err instanceof TypeError) return true;
  return (
    err instanceof DOMException &&
    (err.name === "OverconstrainedError" || err.name === "NotSupportedError")
  );
}

function readEchoSetting(stream) {
  try {
    const track = stream && stream.getAudioTracks && stream.getAudioTracks()[0];
    return track && track.getSettings ? track.getSettings().echoCancellation : undefined;
  } catch {
    return undefined;
  }
}

function isEchoActive(setting) {
  return setting === true || setting === "all" || setting === "remote-only";
}

function createAudioInterceptor(ctx) {
  const activeNodes = new Set();
  const activePipelines = new Set();
  let workletBlobUrl = null;
  let activeLoopbackStreams = 0;

  // Far-end TTS playback reference observer + digital PCM tap.
  // Feeds the exact 16 kHz speaker waveform into the AudioWorklet's Two-Path
  // PBFDAF acoustic echo canceller for both WebAudio and HTMLAudioElement TTS.
  const activeAudioElements = new Set();
  const activeBufferSources = new Map(); // AudioBufferSourceNode -> { ctx, timer, pcm16k, startAtSec, startedAtPerfMs }
  const htmlElementTimers = new Map();
  const htmlElementRefs = new Map(); // HTMLAudioElement -> { pcm16k }
  const decodedAudioCache = new Map(); // src -> Promise<Float32Array | null>
  let decodeCtx = null;

  const nowPerfMs = () =>
    typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now();

  const getDecodeContext = () => {
    if (!decodeCtx && typeof window !== "undefined") {
      const Ctor = window.AudioContext || window.webkitAudioContext;
      if (Ctor) {
        try {
          decodeCtx = new Ctor();
        } catch {
          decodeCtx = null;
        }
      }
    }
    return decodeCtx;
  };

  const postRefChunkToNode = (node, samples, delaySamples = 0) => {
    if (!node || !samples || !samples.length) return;
    // Slice large clips into 0.5 s chunks so postMessage stays tiny & responsive.
    const chunkMax = AEC_REF_RATE >> 1;
    for (let off = 0; off < samples.length; off += chunkMax) {
      const slice = samples.subarray(off, Math.min(samples.length, off + chunkMax));
      const d = Math.max(0, Math.round(delaySamples + off));
      const append = off > 0;
      try {
        node.port.postMessage({ type: "refChunk", samples: slice, delaySamples: d, append });
      } catch {
        // port closed
      }
    }
  };

  const postRefChunk = (samples, delaySamples = 0) => {
    if (!samples || !samples.length || activeNodes.size === 0) return;
    for (const node of activeNodes) {
      postRefChunkToNode(node, samples, delaySamples);
    }
  };

  const replayActiveReferencesToNode = (node) => {
    if (!node) return;
    const isPlaying = activeAudioElements.size > 0 || activeBufferSources.size > 0;
    try {
      node.port.postMessage({ type: "playback", playing: isPlaying });
    } catch {
      // port closed
    }

    let replayedSamples = 0;
    const nowMs = nowPerfMs();

    for (const meta of activeBufferSources.values()) {
      if (!meta || !meta.pcm16k || !meta.pcm16k.length) continue;
      const elapsedSec =
        meta.ctx && meta.ctx.state !== "closed" && typeof meta.ctx.currentTime === "number"
          ? meta.ctx.currentTime - meta.startAtSec
          : (nowMs - meta.startedAtPerfMs) / 1000;

      if (elapsedSec < 0) {
        const delaySamples = Math.round(-elapsedSec * AEC_REF_RATE);
        postRefChunkToNode(node, meta.pcm16k, delaySamples);
        replayedSamples += meta.pcm16k.length;
      } else {
        const skip = Math.floor(elapsedSec * AEC_REF_RATE);
        if (skip < meta.pcm16k.length) {
          const remaining = skip > 0 ? meta.pcm16k.subarray(skip) : meta.pcm16k;
          postRefChunkToNode(node, remaining, 0);
          replayedSamples += remaining.length;
        }
      }
    }

    for (const el of activeAudioElements) {
      if (el.paused || el.ended) continue;
      const refState = htmlElementRefs.get(el);
      if (!refState || !refState.pcm16k || !refState.pcm16k.length) continue;
      const nowPos = Math.max(0, Math.floor((el.currentTime || 0) * AEC_REF_RATE));
      const horizon = Math.min(refState.pcm16k.length, nowPos + Math.round(AEC_REF_RATE * 0.12));
      if (horizon > nowPos) {
        const slice = refState.pcm16k.subarray(nowPos, horizon);
        postRefChunkToNode(node, slice, 0);
        replayedSamples += slice.length;
      }
    }

    if (replayedSamples > 0) {
      console.warn(
        "[voice-tts] [hermes-voice-aec] replayed in-flight ref samples=" + replayedSamples
      );
    }
  };

  const postClearRef = () => {
    for (const node of activeNodes) {
      try {
        node.port.postMessage({ type: "clearRef" });
      } catch {
        // port closed
      }
    }
  };

  const updatePlayingState = () => {
    const isPlaying = activeAudioElements.size > 0 || activeBufferSources.size > 0;
    if ($playing.get() !== isPlaying) {
      $playing.set(isPlaying);
      for (const node of activeNodes) {
        try {
          node.port.postMessage({ type: "playback", playing: isPlaying });
        } catch {
          // port closed
        }
      }
      if (!isPlaying) {
        postClearRef();
      }
    }
  };

  const isLocalAudioUrl = (src) => {
    if (!src || typeof src !== "string") return false;
    return (
      src.startsWith("data:") ||
      src.startsWith("blob:") ||
      src.startsWith("hermes-media:") ||
      src.startsWith("http://127.0.0.1") ||
      src.startsWith("http://localhost") ||
      src.startsWith("/api/")
    );
  };

  const decodeElementUrlTo16k = (src) => {
    if (!isLocalAudioUrl(src)) return Promise.resolve(null);
    if (decodedAudioCache.has(src)) return decodedAudioCache.get(src);

    const p = fetch(src)
      .then((res) => (res && res.ok !== false ? res.arrayBuffer() : null))
      .then((buf) => {
        if (!buf) return null;
        const dc = getDecodeContext();
        if (!dc) return null;
        return dc.decodeAudioData(buf.slice(0));
      })
      .then((audioBuf) => (audioBuf ? downmixAndResampleTo16k(audioBuf) : null))
      .catch(() => null);

    if (decodedAudioCache.size > 16) {
      const oldest = decodedAudioCache.keys().next().value;
      if (oldest) decodedAudioCache.delete(oldest);
    }
    decodedAudioCache.set(src, p);
    return p;
  };

  const broadcastConfig = () => {
    const payload = {
      type: "config",
      enabled: $enabled.get(),
      preset: $preset.get(),
      playing: $playing.get()
    };
    for (const node of activeNodes) {
      try {
        node.port.postMessage(payload);
      } catch {
        // port closed
      }
    }
  };

  // Patch HTMLAudioElement.prototype.play passively (tracks state + decodes far-end reference).
  const origAudioPlay =
    typeof HTMLAudioElement !== "undefined" ? HTMLAudioElement.prototype.play : null;
  if (origAudioPlay) {
    HTMLAudioElement.prototype.play = function patchedHermesAecPlay(...args) {
      const el = this;
      const stopPump = () => {
        const timer = htmlElementTimers.get(el);
        if (timer) {
          clearInterval(timer);
          htmlElementTimers.delete(el);
        }
      };
      const done = () => {
        stopPump();
        htmlElementRefs.delete(el);
        if (activeAudioElements.delete(el)) updatePlayingState();
      };
      if (!activeAudioElements.has(el)) {
        activeAudioElements.add(el);
        el.addEventListener("ended", done, { once: true });
        el.addEventListener("pause", done, { once: true });
        el.addEventListener("error", done, { once: true });
        updatePlayingState();

        // Always decode local TTS clips into 16 kHz far-end reference PCM regardless of
        // activeNodes.size so worklets that finish attaching mid-utterance still get ref audio.
        const audioSrc = el.currentSrc || el.src;
        if (audioSrc && isLocalAudioUrl(audioSrc)) {
          let lastSampleSent = Math.floor((el.currentTime || 0) * AEC_REF_RATE);
          void decodeElementUrlTo16k(audioSrc).then((pcm16k) => {
            if (!pcm16k || !activeAudioElements.has(el) || el.paused || el.ended) return;
            htmlElementRefs.set(el, { pcm16k });
            console.warn("[voice-tts] [hermes-voice-aec] ref tap HTMLAudioElement samples=" + pcm16k.length);
            const pump = () => {
              if (!activeAudioElements.has(el) || el.paused || el.ended) {
                stopPump();
                return;
              }
              const nowPos = Math.floor((el.currentTime || 0) * AEC_REF_RATE);
              if (activeNodes.size === 0) {
                // Keep pointer synced with live playback until a worklet attaches.
                lastSampleSent = nowPos;
                return;
              }
              const horizon = Math.min(pcm16k.length, nowPos + Math.round(AEC_REF_RATE * 0.12));
              if (nowPos < lastSampleSent - AEC_REF_RATE * 0.25) {
                lastSampleSent = nowPos;
              }
              const startPos = Math.max(nowPos, lastSampleSent);
              if (horizon > startPos) {
                const slice = pcm16k.subarray(startPos, horizon);
                const delaySamples = Math.max(0, startPos - nowPos);
                postRefChunk(slice, delaySamples);
                lastSampleSent = horizon;
              }
            };
            pump();
            const timer = setInterval(pump, 40);
            htmlElementTimers.set(el, timer);
          });
        }
      }
      const result = origAudioPlay.apply(this, args);
      if (result && typeof result.catch === "function") {
        result.catch(done);
      }
      return result;
    };
  }

  const releaseBufferSource = (src) => {
    const meta = activeBufferSources.get(src);
    if (!meta) return false;
    if (meta.timer) clearTimeout(meta.timer);
    activeBufferSources.delete(src);
    updatePlayingState();
    return true;
  };

  // Patch AudioBufferSourceNode.prototype.start & .stop passively (tracks WebAudio TTS streams
  // and feeds exact scheduled far-end PCM into our PBFDAF acoustic echo canceller).
  const origSourceStart =
    typeof AudioBufferSourceNode !== "undefined" ? AudioBufferSourceNode.prototype.start : null;
  const origSourceStop =
    typeof AudioBufferSourceNode !== "undefined" ? AudioBufferSourceNode.prototype.stop : null;
  const origAudioCtxClose =
    typeof AudioContext !== "undefined" ? AudioContext.prototype.close : null;

  if (origSourceStart) {
    AudioBufferSourceNode.prototype.start = function patchedHermesAecStart(when, offset, duration) {
      const src = this;
      const done = () => {
        releaseBufferSource(src);
      };
      const ctxTime = src.context ? src.context.currentTime : 0;
      const startAt = typeof when === "number" && Number.isFinite(when) ? when : ctxTime;
      const delaySec = Math.max(0, startAt - ctxTime);
      const bufDur =
        typeof duration === "number" && Number.isFinite(duration) && duration > 0
          ? duration
          : src.buffer
            ? Math.max(0, src.buffer.duration - (offset || 0))
            : 4;
      // Safety expiration timer guarantees `$playing` can never stick true if
      // AudioContext.close() cuts a source without firing its `ended` event.
      const expireMs = Math.min(90000, Math.max(400, Math.ceil((delaySec + bufDur) * 1000) + 350));

      let meta = activeBufferSources.get(src);
      if (!meta) {
        const timer = setTimeout(done, expireMs);
        meta = {
          ctx: src.context || null,
          timer,
          pcm16k: null,
          startAtSec: startAt,
          startedAtPerfMs: nowPerfMs() + delaySec * 1000
        };
        activeBufferSources.set(src, meta);
        src.addEventListener("ended", done, { once: true });
        updatePlayingState();
      }
      try {
        const res = origSourceStart.apply(this, arguments);
        // Always capture & cache 16 kHz far-end PCM even when activeNodes.size === 0 so a
        // worklet that finishes async initialization mid-playback replays the unread tail.
        if (src.buffer) {
          const pcm16k = downmixAndResampleTo16k(src.buffer, offset || 0, duration);
          if (pcm16k && pcm16k.length > 0) {
            meta.pcm16k = pcm16k;
            meta.startAtSec = startAt;
            meta.startedAtPerfMs = nowPerfMs() + delaySec * 1000;
            if (activeNodes.size > 0) {
              const delaySamples = Math.round(delaySec * AEC_REF_RATE);
              console.warn(
                "[voice-tts] [hermes-voice-aec] ref tap AudioBufferSourceNode samples=" +
                  pcm16k.length +
                  " delay=" +
                  delaySamples
              );
              postRefChunk(pcm16k, delaySamples);
            }
          }
        }
        return res;
      } catch (err) {
        done();
        throw err;
      }
    };
  }
  if (origSourceStop) {
    AudioBufferSourceNode.prototype.stop = function patchedHermesAecStop(...args) {
      releaseBufferSource(this);
      return origSourceStop.apply(this, args);
    };
  }
  if (origAudioCtxClose) {
    AudioContext.prototype.close = function patchedHermesAecCtxClose(...args) {
      const closedCtx = this;
      let removed = false;
      for (const [src, meta] of [...activeBufferSources.entries()]) {
        if (meta.ctx === closedCtx) {
          if (meta.timer) clearTimeout(meta.timer);
          activeBufferSources.delete(src);
          removed = true;
        }
      }
      if (removed) updatePlayingState();
      return origAudioCtxClose.apply(this, args);
    };
  }

  const getWorkletUrl = () => {
    if (!workletBlobUrl) {
      const blob = new Blob([WORKLET_SOURCE], { type: "application/javascript" });
      workletBlobUrl = URL.createObjectURL(blob);
    }
    return workletBlobUrl;
  };

  const wrapStreamWithRnnoise = async (rawStream) => {
    const AudioCtx =
      typeof window !== "undefined" && (window.AudioContext || window.webkitAudioContext);
    if (
      !AudioCtx ||
      typeof AudioWorkletNode === "undefined" ||
      typeof MediaStream === "undefined"
    ) {
      return rawStream;
    }

    const rawTrack = rawStream.getAudioTracks()[0];
    if (!rawTrack) return rawStream;

    const rawSettings = rawTrack.getSettings ? { ...rawTrack.getSettings() } : {};
    const echoSetting = rawSettings.echoCancellation;
    const isLoopback = echoSetting === "all";
    const echoOn = isEchoActive(echoSetting);

    if (isLoopback) activeLoopbackStreams++;
    $aecMode.set(isLoopback ? "loopback" : echoOn ? "standard" : "off");

    let audioCtx = null;
    let source = null;
    let worklet = null;
    let dest = null;
    let silentSink = null;
    let cleanedUp = false;

    const cleanup = () => {
      if (cleanedUp) return;
      cleanedUp = true;
      if (isLoopback) activeLoopbackStreams = Math.max(0, activeLoopbackStreams - 1);
      if (worklet) {
        activeNodes.delete(worklet);
        try {
          worklet.port.postMessage({ type: "dispose" });
        } catch {
          // ignore
        }
        worklet.port.onmessage = null;
        try {
          worklet.disconnect();
        } catch {
          // ignore
        }
        worklet = null;
      }
      try {
        source && source.disconnect();
      } catch {
        // ignore
      }
      try {
        silentSink && silentSink.disconnect();
      } catch {
        // ignore
      }
      try {
        dest && dest.disconnect();
      } catch {
        // ignore
      }
      if (audioCtx && audioCtx.state !== "closed") {
        void audioCtx.close().catch(() => {});
      }
      audioCtx = null;
      rawStream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch {
          // ignore
        }
      });
      activePipelines.delete(cleanup);
      $activePipelines.set(activePipelines.size);
      if (activePipelines.size === 0) {
        $aecMode.set("idle");
        $vad.set(0);
        $gate.set(1);
        $erleDb.set(0);
        $refActive.set(false);
        $doubleTalk.set(false);
      }
    };

    try {
      audioCtx = new AudioCtx();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      await audioCtx.audioWorklet.addModule(getWorkletUrl());

      const v02Bytes = v02BytesCache || (await Promise.race([
        prefetchV02Wasm(ctx),
        new Promise((resolve) => setTimeout(() => resolve(null), 250))
      ]));
      const wasmBytes = v02Bytes || getV01Bytes();
      const modelVersion = v02Bytes ? "0.2" : "0.1";
      $modelVersion.set(modelVersion);

      source = audioCtx.createMediaStreamSource(rawStream);
      worklet = new AudioWorkletNode(audioCtx, WORKLET_PROCESSOR_NAME, {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        channelCount: 1,
        channelCountMode: "explicit",
        channelInterpretation: "speakers",
        processorOptions: {
          wasmBinary: new Uint8Array(wasmBytes.slice(0)),
          modelVersion,
          enabled: $enabled.get(),
          preset: $preset.get(),
          playing: $playing.get()
        }
      });

      dest = audioCtx.createMediaStreamDestination();
      silentSink = audioCtx.createGain();
      silentSink.gain.value = 0;

      worklet.port.onmessage = (event) => {
        const d = event && event.data;
        if (d && d.type === "telemetry") {
          $vad.set(d.vad);
          $gate.set(d.gate);
          if (typeof d.erleDb === "number") $erleDb.set(d.erleDb);
          if (typeof d.refActive === "boolean") $refActive.set(d.refActive);
          if (typeof d.doubleTalk === "boolean") $doubleTalk.set(d.doubleTalk);
        }
      };

      source.connect(worklet);
      worklet.connect(dest);
      worklet.connect(silentSink);
      silentSink.connect(audioCtx.destination);

      activeNodes.add(worklet);
      replayActiveReferencesToNode(worklet);
      activePipelines.add(cleanup);
      $activePipelines.set(activePipelines.size);
      console.warn(
        "[voice-tts] [hermes-voice-aec] mic pipeline active v" +
          modelVersion +
          " rate=" +
          audioCtx.sampleRate +
          " echo=" +
          String(echoSetting)
      );

      const outStream = dest.stream;
      const outTrack = outStream.getAudioTracks()[0];

      if (outTrack) {
        // Expose echoCancellation: true (boolean) so Hermes Desktop's stock
        // `trackEchoCancellation()` recognizes `'all'` and uses fast barge-in.
        const origGetSettings = outTrack.getSettings ? outTrack.getSettings.bind(outTrack) : null;
        outTrack.getSettings = () => ({
          ...(origGetSettings ? origGetSettings() : {}),
          ...rawSettings,
          echoCancellation: echoOn ? true : rawSettings.echoCancellation
        });

        const origStop = outTrack.stop.bind(outTrack);
        outTrack.stop = () => {
          origStop();
          cleanup();
        };

        rawTrack.addEventListener("ended", () => {
          origStop();
          cleanup();
        }, { once: true });
      }

      return outStream;
    } catch (err) {
      // Never break microphone capture if AudioWorklet fails to initialize.
      console.error("[hermes-voice-aec] worklet init failed:", err);
      cleanup();
      return rawStream;
    }
  };

  // Intercept navigator.mediaDevices.getUserMedia cleanly.
  const mediaDevices = typeof navigator !== "undefined" ? navigator.mediaDevices : null;
  const origGetUserMedia =
    mediaDevices && typeof mediaDevices.getUserMedia === "function"
      ? mediaDevices.getUserMedia.bind(mediaDevices)
      : null;

  if (mediaDevices && origGetUserMedia) {
    mediaDevices.getUserMedia = async function patchedHermesAecGetUserMedia(constraints) {
      if (!$enabled.get() || !constraints || !constraints.audio) {
        return origGetUserMedia(constraints);
      }

      const audio = constraints.audio;
      const isUncancelledTwin = typeof audio === "object" && audio.echoCancellation === false;

      // Block Hermes Desktop's competing uncancelled twin capture whenever our
      // Reference AEC + RNNoise pipeline is active on this device so open-speaker
      // barge-in never bypasses echo cancellation.
      if (isUncancelledTwin && (activeLoopbackStreams > 0 || activePipelines.size > 0)) {
        throw new DOMException(
          "Uncancelled twin skipped while Voice AEC pipeline is active",
          "OverconstrainedError"
        );
      }

      if (isUncancelledTwin) {
        return origGetUserMedia(constraints);
      }

      const baseAudio = typeof audio === "object" ? { ...audio } : {};
      const preferred = {
        ...constraints,
        audio: {
          ...baseAudio,
          autoGainControl: baseAudio.autoGainControl ?? true,
          noiseSuppression: baseAudio.noiseSuppression ?? true,
          echoCancellation: "all"
        }
      };

      let rawStream;
      try {
        rawStream = await origGetUserMedia(preferred);
      } catch (err) {
        if (!isUnsupportedConstraintError(err)) throw err;
        rawStream = await origGetUserMedia({
          ...constraints,
          audio: {
            ...baseAudio,
            autoGainControl: baseAudio.autoGainControl ?? true,
            noiseSuppression: baseAudio.noiseSuppression ?? true,
            echoCancellation: true
          }
        });
      }

      return wrapStreamWithRnnoise(rawStream);
    };
  }

  return {
    broadcastConfig,
    dispose() {
      if (mediaDevices && origGetUserMedia) {
        mediaDevices.getUserMedia = origGetUserMedia;
      }
      if (origAudioPlay) {
        HTMLAudioElement.prototype.play = origAudioPlay;
      }
      if (origSourceStart) {
        AudioBufferSourceNode.prototype.start = origSourceStart;
      }
      if (origSourceStop) {
        AudioBufferSourceNode.prototype.stop = origSourceStop;
      }
      if (origAudioCtxClose) {
        AudioContext.prototype.close = origAudioCtxClose;
      }
      for (const meta of activeBufferSources.values()) {
        if (meta.timer) clearTimeout(meta.timer);
      }
      for (const timer of htmlElementTimers.values()) {
        clearInterval(timer);
      }
      htmlElementTimers.clear();
      htmlElementRefs.clear();
      decodedAudioCache.clear();
      if (decodeCtx && decodeCtx.state !== "closed") {
        void decodeCtx.close().catch(() => {});
        decodeCtx = null;
      }
      for (const cleanup of [...activePipelines]) {
        cleanup();
      }
      activeNodes.clear();
      activeAudioElements.clear();
      activeBufferSources.clear();
      if (workletBlobUrl) {
        URL.revokeObjectURL(workletBlobUrl);
        workletBlobUrl = null;
      }
    }
  };
}

function VadMeterBar() {
  const vad = useValue($vad);
  const active = useValue($activePipelines) > 0;
  const playing = useValue($playing);
  const refActive = useValue($refActive);
  const erleDb = useValue($erleDb);
  const doubleTalk = useValue($doubleTalk);
  const pct = Math.round(Math.max(0, Math.min(1, vad)) * 100);
  const erleRounded = Math.round(erleDb);

  const label = refActive || playing
    ? doubleTalk
      ? "VAD · User Barge-In"
      : erleRounded >= 3
        ? `Ref AEC · -${erleRounded} dB`
        : "Ref AEC Active"
    : "Neural Speech VAD";

  return jsxs("div", {
    style: { display: "flex", flexDirection: "column", gap: "4px" },
    children: [
      jsxs("div", {
        style: {
          display: "flex",
          justifyContent: "space-between",
          fontSize: "11px",
          color: "var(--ui-text-secondary)"
        },
        children: [
          jsx("span", { children: label }),
          jsx("span", { style: { fontVariantNumeric: "tabular-nums" }, children: active ? `${pct}%` : "Idle" })
        ]
      }),
      jsx("div", {
        style: {
          height: "6px",
          borderRadius: "3px",
          background: "var(--ui-stroke-secondary)",
          overflow: "hidden"
        },
        children: jsx("div", {
          style: {
            width: `${active ? pct : 0}%`,
            height: "100%",
            background: "var(--ui-accent)",
            transition: "width 70ms linear"
          }
        })
      })
    ]
  });
}

function VoiceAecStatusChip({ ctx, onToggle, onPreset }) {
  const enabled = useValue($enabled);
  const preset = useValue($preset);
  const activeCount = useValue($activePipelines);
  const aecMode = useValue($aecMode);
  const modelVersion = useValue($modelVersion);
  const backendStatus = useValue($backendStatus);
  const flagBusy = useValue($flagBusy);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (open) {
      void refreshBackendStatus(ctx);
      if (!v02BytesCache) {
        v02FetchPromise = null;
        void prefetchV02Wasm(ctx);
      }
    }
  }, [open, ctx]);

  const handleToggleLoopbackFlag = useCallback(async () => {
    if (!ctx || typeof ctx.rest !== "function") return;
    $flagBusy.set(true);
    try {
      const configured = !!(backendStatus && backendStatus.loopback_flag_configured);
      const endpoint = configured ? "/disable-loopback-flag" : "/enable-loopback-flag";
      const res = await ctx.rest(endpoint, { method: "POST", timeoutMs: 5000 });
      if (res && res.ok) {
        await refreshBackendStatus(ctx);
        host.notify({
          kind: "info",
          message: res.enabled
            ? "Windows loopback AEC flag saved. Restart Hermes Desktop to apply."
            : "Windows loopback AEC flag removed. Restart Hermes Desktop to apply."
        });
      }
    } catch {
      host.notify({ kind: "error", message: "Could not update desktop.electron_flags." });
    } finally {
      $flagBusy.set(false);
    }
  }, [ctx, backendStatus]);

  const tone = !enabled ? "muted" : activeCount > 0 ? "good" : "warn";
  const aecBadge =
    activeCount > 0
      ? aecMode === "loopback"
        ? "Loopback + Ref AEC"
        : "Ref AEC Active"
      : "Standby";

  const showWinFlagAction =
    backendStatus && backendStatus.platform === "win32";

  return jsxs(Popover, {
    open,
    onOpenChange: setOpen,
    children: [
      jsx(PopoverTrigger, {
        asChild: true,
        children: jsxs("button", {
          type: "button",
          title: "Voice AEC & RNNoise Denoise",
          style: {
            display: "inline-flex",
            alignItems: "center",
            gap: "6px",
            height: "22px",
            padding: "0 7px",
            borderRadius: "4px",
            fontSize: "11px",
            color: enabled ? "var(--ui-text-primary)" : "var(--ui-text-quaternary)",
            background: "transparent",
            border: "none",
            cursor: "pointer"
          },
          children: [
            jsx(StatusDot, { tone }),
            jsx("span", { children: enabled ? "AEC" : "AEC Off" })
          ]
        })
      }),
      jsx(PopoverContent, {
        align: "end",
        side: "top",
        sideOffset: 8,
        onOpenAutoFocus: (e) => e.preventDefault(),
        style: { width: "272px", padding: "12px 12px 14px" },
        children: jsxs("div", {
          style: { display: "flex", flexDirection: "column", gap: "10px" },
          children: [
            jsxs("div", {
              style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" },
              children: [
                jsxs("div", {
                  style: { display: "flex", flexDirection: "column" },
                  children: [
                    jsx("span", {
                      style: { fontSize: "12px", fontWeight: 600, color: "var(--ui-text-primary)" },
                      children: "Voice AEC & Denoise"
                    }),
                    jsx("span", {
                      style: { fontSize: "11px", color: "var(--ui-text-secondary)" },
                      children: `RNNoise v${modelVersion} · ${aecBadge}`
                    })
                  ]
                }),
                jsx(Switch, { checked: enabled, onCheckedChange: onToggle })
              ]
            }),
            jsx(Separator, {}),
            jsxs("div", {
              style: { display: "flex", flexDirection: "column", gap: "6px" },
              children: [
                jsx("span", {
                  style: { fontSize: "11px", color: "var(--ui-text-secondary)" },
                  children: "Speaker Echo Gate"
                }),
                jsx(SegmentedControl, {
                  className: "w-full",
                  options: PRESET_OPTIONS,
                  value: preset,
                  onChange: onPreset,
                  disabled: !enabled
                })
              ]
            }),
            jsx(VadMeterBar, {}),
            showWinFlagAction
              ? jsxs("div", {
                  style: { display: "flex", flexDirection: "column", gap: "8px" },
                  children: [
                    jsx(Separator, {}),
                    jsxs("div", {
                      style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" },
                      children: [
                        jsx("span", {
                          style: { fontSize: "11px", color: "var(--ui-text-secondary)" },
                          children: "Windows Loopback AEC"
                        }),
                        jsx("span", {
                          style: {
                            fontSize: "10.5px",
                            fontWeight: 500,
                            lineHeight: "16px",
                            padding: "1px 7px",
                            borderRadius: "9999px",
                            background: backendStatus.loopback_flag_configured
                              ? "rgba(34, 197, 94, 0.16)"
                              : "var(--ui-surface-secondary)",
                            color: backendStatus.loopback_flag_configured
                              ? "rgb(74, 222, 128)"
                              : "var(--ui-text-secondary)"
                          },
                          children: backendStatus.loopback_flag_configured ? "Configured" : "Not Set"
                        })
                      ]
                    }),
                    jsx(Button, {
                      size: "xs",
                      variant: backendStatus.loopback_flag_configured ? "outline" : "default",
                      disabled: flagBusy,
                      onClick: handleToggleLoopbackFlag,
                      style: { width: "100%", height: "28px" },
                      children: backendStatus.loopback_flag_configured
                        ? "Remove Loopback Flag"
                        : "Enable Windows Loopback Flag"
                    })
                  ]
                })
              : null
          ]
        })
      })
    ]
  });
}

export default {
  id: PLUGIN_ID,
  name: "Voice AEC & Denoise",
  description:
    "Native Windows loopback acoustic echo cancellation and real-time RNNoise neural denoising + VAD gating for open-speaker voice barge-in.",
  register(ctx) {
    // Restore saved user preferences.
    const savedEnabled = ctx.storage.get("enabled", true);
    if (typeof savedEnabled === "boolean") $enabled.set(savedEnabled);
    const savedPreset = ctx.storage.get("preset", "balanced");
    if (savedPreset === "light" || savedPreset === "balanced" || savedPreset === "strict") {
      $preset.set(savedPreset);
    }

    const interceptor = createAudioInterceptor(ctx);
    ctx.onDispose(() => interceptor.dispose());

    const onToggle = (next) => {
      const value = typeof next === "boolean" ? next : !$enabled.get();
      $enabled.set(value);
      ctx.storage.set("enabled", value);
      interceptor.broadcastConfig();
    };

    const onPreset = (next) => {
      $preset.set(next);
      ctx.storage.set("preset", next);
      interceptor.broadcastConfig();
    };

    // Prefetch RNNoise v0.2 WASM & Windows loopback flag status asynchronously.
    void refreshBackendStatus(ctx);
    void prefetchV02Wasm(ctx);

    ctx.registerMany([
      {
        id: "status-chip",
        area: STATUSBAR_AREAS.right,
        order: 60,
        render: () => jsx(VoiceAecStatusChip, { ctx, onToggle, onPreset })
      },
      {
        id: "toggle-aec",
        area: PALETTE_AREA,
        data: {
          id: "voice-aec.toggle",
          label: "Voice AEC: Toggle Denoise & Echo Cancellation",
          keywords: ["voice", "aec", "echo", "denoise", "barge-in", "rnnoise"],
          run: () => {
            const next = !$enabled.get();
            onToggle(next);
            host.notify({
              kind: "info",
              message: next ? "Voice AEC & Denoise enabled." : "Voice AEC & Denoise paused."
            });
          }
        }
      }
    ]);

    console.warn("[voice-tts] [hermes-voice-aec] v1.2.1 Ref-AEC+RNNoise registered");
  }
};
