import {
  atom,
  Badge,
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
const $playing = atom(false);
const $backendStatus = atom(null); // { platform, loopback_flag_configured, rnnoise_v02_available }
const $flagBusy = atom(false);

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

  // Lightweight playback activity observer so the AudioWorklet tightens its
  // neural VAD threshold while Hermes TTS is actively speaking out loud.
  const activeAudioElements = new Set();
  const activeBufferSources = new Set();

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
    }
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

  // Patch HTMLAudioElement.prototype.play passively (no behavior change).
  const origAudioPlay =
    typeof HTMLAudioElement !== "undefined" ? HTMLAudioElement.prototype.play : null;
  if (origAudioPlay) {
    HTMLAudioElement.prototype.play = function patchedHermesAecPlay(...args) {
      const el = this;
      const done = () => {
        if (activeAudioElements.delete(el)) updatePlayingState();
      };
      if (!activeAudioElements.has(el)) {
        activeAudioElements.add(el);
        el.addEventListener("ended", done, { once: true });
        el.addEventListener("pause", done, { once: true });
        el.addEventListener("error", done, { once: true });
        updatePlayingState();
      }
      const result = origAudioPlay.apply(this, args);
      if (result && typeof result.catch === "function") {
        result.catch(done);
      }
      return result;
    };
  }

  // Patch AudioBufferSourceNode.prototype.start passively (tracks WebAudio TTS streams).
  const origSourceStart =
    typeof AudioBufferSourceNode !== "undefined" ? AudioBufferSourceNode.prototype.start : null;
  if (origSourceStart) {
    AudioBufferSourceNode.prototype.start = function patchedHermesAecStart(...args) {
      const src = this;
      const done = () => {
        if (activeBufferSources.delete(src)) updatePlayingState();
      };
      if (!activeBufferSources.has(src)) {
        activeBufferSources.add(src);
        src.addEventListener("ended", done, { once: true });
        updatePlayingState();
      }
      try {
        return origSourceStart.apply(this, args);
      } catch (err) {
        done();
        throw err;
      }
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
        }
      };

      source.connect(worklet);
      worklet.connect(dest);
      worklet.connect(silentSink);
      silentSink.connect(audioCtx.destination);

      activeNodes.add(worklet);
      activePipelines.add(cleanup);
      $activePipelines.set(activePipelines.size);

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
    } catch {
      // Never break microphone capture if AudioWorklet fails to initialize.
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

      // Block Hermes Desktop's competing uncancelled twin capture when Windows
      // WASAPI system-loopback AEC ('all') is already active on this device.
      if (isUncancelledTwin && activeLoopbackStreams > 0) {
        throw new DOMException(
          "Uncancelled twin skipped while system-loopback AEC is active",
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
  const pct = Math.round(Math.max(0, Math.min(1, vad)) * 100);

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
          jsx("span", { children: playing ? "Neural VAD (Speaker Active)" : "Neural Speech VAD" }),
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
    aecMode === "loopback"
      ? "Loopback AEC"
      : aecMode === "standard"
        ? "Standard AEC"
        : activeCount > 0
          ? "No AEC"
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
                  style: { display: "flex", flexDirection: "column", gap: "6px" },
                  children: [
                    jsx(Separator, {}),
                    jsxs("div", {
                      style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px" },
                      children: [
                        jsx("span", {
                          style: { fontSize: "11px", color: "var(--ui-text-secondary)" },
                          children: "Windows Loopback AEC"
                        }),
                        jsx(Badge, {
                          variant: backendStatus.loopback_flag_configured ? "default" : "secondary",
                          children: backendStatus.loopback_flag_configured ? "Configured" : "Not Set"
                        })
                      ]
                    }),
                    jsx(Button, {
                      size: "xs",
                      variant: backendStatus.loopback_flag_configured ? "outline" : "default",
                      disabled: flagBusy,
                      onClick: handleToggleLoopbackFlag,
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

    console.log("[hermes-voice-aec] registered into statusBar.right");
  }
};
