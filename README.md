# Hermes Voice AEC & Denoise

**Use case:** Stop Hermes Desktop voice barge-in from cutting off replies or capturing phantom speech when using open speakers. This update-proof plugin combines a real-time **Two-Path PBFDAF Reference Acoustic Echo Canceller** (fed directly by Hermes's live TTS playback stream), **RNNoise v0.2 neural denoising**, and optional Windows Chromium AEC flags directly inside Hermes Desktop — no Krisp, NVIDIA Broadcast, or external virtual microphones required.

## Why This Exists

On open speakers (especially on Windows), Chromium's built-in `echoCancellation: true` often fails to cancel same-app TTS playback, causing Hermes Desktop's barge-in mode to cut off replies mid-sentence and capture phantom speech when nobody is talking.

This unified Hermes plugin fixes both problems natively inside Hermes Desktop and **survives Hermes updates** without modifying any core Hermes Desktop files:

1. **Two-Path PBFDAF Reference Acoustic Echo Canceller (`AudioWorklet`, 320 ms tail)**: Passively taps the exact digital far-end TTS playback stream from both `AudioBufferSourceNode` and `HTMLAudioElement` into a 65.5-second 16 kHz reference ring buffer, runs a 40-partition frequency-domain NLMS adaptive filter + Wiener residual echo suppressor with double-talk protection, and physically subtracts Hermes's speaker output from your mic while letting your voice punch through for instant barge-in.
2. **Real-Time RNNoise Neural Denoiser & VAD (`AudioWorklet` + WASM)**: Runs Xiph's RNNoise v0.2 neural network (with built-in compact v0.1 fallback) directly inside the renderer audio pipeline at 48 kHz (transparent resampling for 44.1 kHz mics). Strips fans, hum, keyboard clicks, and room hiss before `MediaRecorder`, live STT, or barge-in ever see the signal.
3. **Optional Windows Chromium AEC Flags**: Uses Hermes Desktop's built-in `desktop.electron_flags` setting (`--enable-features=ChromeWideEchoCancellation,SystemLoopbackAsAecReference:forced_on/true`) with exact 4-space YAML formatting for additional OS-level cancellation where supported.
4. **Competing Twin Stream Guard & Safe Post-Barge-In Recovery**: Skips Hermes Desktop's uncancelled twin capture while our AEC pipeline is active, and drives echo gating strictly from real far-end reference energy (+ `AudioContext.close` cleanup) so your mic returns cleanly to full unity gain immediately after barge-in.
5. **Status Bar Controls**: Compact status-bar chip with live AEC mode, RNNoise engine version (`v0.2` / `v0.1`), live ERLE / neural VAD meter, sensitivity presets (`Light`, `Balanced`, `Strict`), master ON/OFF toggle, and a 1-click Windows loopback flag toggle.

## Install

### From Git / Hermes Market

1. In Hermes Desktop, open **Capabilities -> Plugins -> Install from Git** and enter `https://github.com/jokwa135/hermes-voice-aec`, or install via CLI:
   ```bash
   hermes plugins install https://github.com/jokwa135/hermes-voice-aec
   ```
2. Enable the **Desktop** half in **Capabilities -> Plugins**.
3. Click the **AEC** chip in the bottom-right status bar and click **Enable Windows Loopback Flag** (Windows only), then restart Hermes Desktop once.

### Local / Manual Desktop-Only Install

Copy `desktop/plugin.js` to `<HERMES_HOME>/desktop-plugins/hermes-voice-aec/plugin.js` and reload desktop plugins. Even without the Python backend half, the plugin includes a compact RNNoise v0.1 WASM fallback; installing the full unified package upgrades automatically to the 1.44 MB RNNoise v0.2 neural model locally.

## Development & Verification

```bash
node scripts/build.mjs
node --test tests/plugin.test.mjs
```

## Disclosure & Privacy

- **100% local, zero network calls**: All RNNoise WASM weights and audio processing run locally in-process inside Hermes Desktop. No audio, transcripts, or telemetry are ever sent externally.
- **Reversible**: Disabling the plugin immediately restores the original `navigator.mediaDevices.getUserMedia` and playback prototypes. Removing the Windows loopback flag restores `desktop.electron_flags` cleanly.

## Contributors

- **jokwa135** — Creator & Project Direction
- **Nina** — Architecture, Audio Pipeline & Plugin Implementation
- **Gemini** (Google) — Audio DSP & Engineering
- **Hermes Agent** (Nous Research) — Harness, Desktop Shell & Plugin Runtime

## License & Attribution

Licensed under Apache-2.0. Bundles precompiled RNNoise WASM artifacts derived from `@jitsi/rnnoise-wasm` (Apache-2.0) and Xiph.Org's RNNoise (BSD-3-Clause).
