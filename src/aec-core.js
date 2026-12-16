// Two-Path Partitioned-Block Frequency-Domain Acoustic Echo Canceller (PBFDAF)
// with Wiener Residual Echo Suppression (RES) for real-time open-speaker barge-in.
//
// Operates at 16 kHz internal rate with B = 128 sample blocks (8 ms) and M = 256
// FFT size across P = 28 partitions (224 ms acoustic delay + room tail).
// Zero external dependencies; designed to run inside an AudioWorkletProcessor
// using pre-allocated Float32Array buffers (no per-frame heap allocations).

const AEC_RATE = 16000;
const AEC_BLOCK = 128;
const AEC_FFT = 256;
const AEC_BINS = 129; // AEC_FFT / 2 + 1
const AEC_PARTITIONS = 40; // 40 * 8 ms = 320 ms delay + reverb tail

const AEC_PRESET_TUNING = {
  light: {
    resAlpha: 1.4,
    leakBeta: 0.14,
    minGain: 0.06,
    echoOnlyFloor: 0.035,
    doubleTalkRatio: 0.28
  },
  balanced: {
    resAlpha: 2.2,
    leakBeta: 0.28,
    minGain: 0.015,
    echoOnlyFloor: 0.01,
    doubleTalkRatio: 0.36
  },
  strict: {
    resAlpha: 3.4,
    leakBeta: 0.45,
    minGain: 0.005,
    echoOnlyFloor: 0.004,
    doubleTalkRatio: 0.48
  }
};

function createRadix2Fft(n) {
  const bits = Math.round(Math.log2(n));
  const rev = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    rev[i] = r;
  }

  const cosTable = new Float32Array(n >> 1);
  const sinTable = new Float32Array(n >> 1);
  for (let i = 0; i < (n >> 1); i++) {
    const angle = (-2 * Math.PI * i) / n;
    cosTable[i] = Math.cos(angle);
    sinTable[i] = Math.sin(angle);
  }

  function transform(re, im, inverse) {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i];
        re[i] = re[j];
        re[j] = t;
        t = im[i];
        im[i] = im[j];
        im[j] = t;
      }
    }

    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1;
      const step = n / size;
      for (let i = 0; i < n; i += size) {
        for (let j = 0; j < half; j++) {
          const idx = j * step;
          const wr = cosTable[idx];
          const wi = inverse ? -sinTable[idx] : sinTable[idx];
          const k = i + j;
          const l = k + half;
          const tr = wr * re[l] - wi * im[l];
          const ti = wr * im[l] + wi * re[l];
          re[l] = re[k] - tr;
          im[l] = im[k] - ti;
          re[k] += tr;
          im[k] += ti;
        }
      }
    }

    if (inverse) {
      const invN = 1 / n;
      for (let i = 0; i < n; i++) {
        re[i] *= invN;
        im[i] *= invN;
      }
    }
  }

  return {
    forwardReal(timeIn, reOut, imOut) {
      for (let i = 0; i < n; i++) {
        reOut[i] = timeIn[i];
        imOut[i] = 0;
      }
      transform(reOut, imOut, false);
    },
    inverseHalfSpectrum(reHalf, imHalf, reScratch, imScratch) {
      reScratch[0] = reHalf[0];
      imScratch[0] = 0;
      const half = n >> 1;
      reScratch[half] = reHalf[half];
      imScratch[half] = 0;
      for (let k = 1; k < half; k++) {
        reScratch[k] = reHalf[k];
        imScratch[k] = imHalf[k];
        reScratch[n - k] = reHalf[k];
        imScratch[n - k] = -imHalf[k];
      }
      transform(reScratch, imScratch, true);
    }
  };
}

function createPartitionedAec(options = {}) {
  const P = options.partitions || AEC_PARTITIONS;
  const fft = createRadix2Fft(AEC_FFT);

  // Far-end sliding window [prev 128, curr 128]
  const refPrev = new Float32Array(AEC_BLOCK);
  const refWindow = new Float32Array(AEC_FFT);

  // Ring of P far-end spectra X[p][k]
  const xRe = Array.from({ length: P }, () => new Float32Array(AEC_BINS));
  const xIm = Array.from({ length: P }, () => new Float32Array(AEC_BINS));
  let xHead = 0;

  // Main (stable) and shadow (fast-adapting) partition weights
  const wMainRe = Array.from({ length: P }, () => new Float32Array(AEC_BINS));
  const wMainIm = Array.from({ length: P }, () => new Float32Array(AEC_BINS));
  const wShadRe = Array.from({ length: P }, () => new Float32Array(AEC_BINS));
  const wShadIm = Array.from({ length: P }, () => new Float32Array(AEC_BINS));

  // Scratch FFT buffers
  const tmpRe = new Float32Array(AEC_FFT);
  const tmpIm = new Float32Array(AEC_FFT);
  const yMainRe = new Float32Array(AEC_BINS);
  const yMainIm = new Float32Array(AEC_BINS);
  const yShadRe = new Float32Array(AEC_BINS);
  const yShadIm = new Float32Array(AEC_BINS);
  const yMainTime = new Float32Array(AEC_BLOCK);
  const yShadTime = new Float32Array(AEC_BLOCK);

  const errMainTime = new Float32Array(AEC_FFT);
  const errShadTime = new Float32Array(AEC_FFT);
  const errMainRe = new Float32Array(AEC_FFT);
  const errMainIm = new Float32Array(AEC_FFT);
  const errShadRe = new Float32Array(AEC_FFT);
  const errShadIm = new Float32Array(AEC_FFT);

  // Overlap-add synthesis buffers for smooth residual echo post-filtering
  const resInWindow = new Float32Array(AEC_FFT);
  const resRe = new Float32Array(AEC_FFT);
  const resIm = new Float32Array(AEC_FFT);
  const resPrev = new Float32Array(AEC_BLOCK);
  const resOverlap = new Float32Array(AEC_BLOCK);
  const resOut = new Float32Array(AEC_BLOCK);
  const hann = new Float32Array(AEC_FFT);
  for (let i = 0; i < AEC_FFT; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / AEC_FFT));
  }

  // Smoothed power estimates per bin
  const xPowerSmooth = new Float32Array(AEC_BINS);
  const yPowerSmooth = new Float32Array(AEC_BINS);
  const ePowerSmooth = new Float32Array(AEC_BINS);
  const gainSmooth = new Float32Array(AEC_BINS);
  gainSmooth.fill(1.0);

  let preset = options.preset || "balanced";
  let frameCounter = 0;
  let refTailFrames = 0;
  let refRunFrames = 0;
  let refPowerBroad = 0;
  let micPowerBroad = 0;
  let errMainPowerBroad = 0;
  let errShadPowerBroad = 0;
  let erleDb = 0;
  let doubleTalk = false;
  let doubleTalkStreak = 0;
  let refActive = false;
  let broadbandGain = 1.0;

  // Enforce overlap-save linear convolution constraint on one partition per frame
  function constrainPartition(wReArr, wImArr, partIdx) {
    fft.inverseHalfSpectrum(wReArr[partIdx], wImArr[partIdx], tmpRe, tmpIm);
    for (let i = AEC_BLOCK; i < AEC_FFT; i++) {
      tmpRe[i] = 0;
    }
    fft.forwardReal(tmpRe, tmpRe, tmpIm);
    const reDst = wReArr[partIdx];
    const imDst = wImArr[partIdx];
    for (let k = 0; k < AEC_BINS; k++) {
      reDst[k] = tmpRe[k];
      imDst[k] = tmpIm[k];
    }
  }

  function reset() {
    refPrev.fill(0);
    resPrev.fill(0);
    resOverlap.fill(0);
    xPowerSmooth.fill(0);
    yPowerSmooth.fill(0);
    ePowerSmooth.fill(0);
    gainSmooth.fill(1.0);
    for (let p = 0; p < P; p++) {
      xRe[p].fill(0);
      xIm[p].fill(0);
      wMainRe[p].fill(0);
      wMainIm[p].fill(0);
      wShadRe[p].fill(0);
      wShadIm[p].fill(0);
    }
    refTailFrames = 0;
    refRunFrames = 0;
    refPowerBroad = 0;
    micPowerBroad = 0;
    errMainPowerBroad = 0;
    errShadPowerBroad = 0;
    erleDb = 0;
    doubleTalk = false;
    doubleTalkStreak = 0;
    refActive = false;
    broadbandGain = 1.0;
  }

  function processBlock(mic128, ref128, output128, forcePlaying = false) {
    const tuning = AEC_PRESET_TUNING[preset] || AEC_PRESET_TUNING.balanced;

    // 1. Measure far-end block energy
    let refEnergy = 0;
    let micEnergy = 0;
    for (let i = 0; i < AEC_BLOCK; i++) {
      const r = ref128[i];
      const m = mic128[i];
      refEnergy += r * r;
      micEnergy += m * m;
    }
    const refRms = Math.sqrt(refEnergy / AEC_BLOCK);
    const micRms = Math.sqrt(micEnergy / AEC_BLOCK);

    if (refRms > 0.0008) {
      // Keep AEC tail active for ~360 ms after far-end drops to silence
      refTailFrames = P + 6;
      refRunFrames = Math.min(P, refRunFrames + 1);
    } else if (refTailFrames > 0) {
      refTailFrames--;
    } else {
      refRunFrames = 0;
    }
    // Drive refActive strictly from actual far-end reference audio so a missed
    // playback-end event can NEVER leave the mic gated after barge-in.
    refActive = refTailFrames > 0;

    // 2. Push far-end 256-sample overlap-save window into partition ring
    for (let i = 0; i < AEC_BLOCK; i++) {
      refWindow[i] = refPrev[i];
      refWindow[AEC_BLOCK + i] = ref128[i];
      refPrev[i] = ref128[i];
    }

    xHead = (xHead + P - 1) % P;
    fft.forwardReal(refWindow, tmpRe, tmpIm);
    const curXRe = xRe[xHead];
    const curXIm = xIm[xHead];
    for (let k = 0; k < AEC_BINS; k++) {
      curXRe[k] = tmpRe[k];
      curXIm[k] = tmpIm[k];
    }

    // Fast path: when far-end has been silent past the entire tail, bypass transparently
    if (!refActive) {
      for (let i = 0; i < AEC_BLOCK; i++) {
        output128[i] = mic128[i];
        resPrev[i] = mic128[i];
        resOverlap[i] = 0;
      }
      for (let k = 0; k < AEC_BINS; k++) {
        gainSmooth[k] = 0.7 * gainSmooth[k] + 0.3;
      }
      broadbandGain = 0.7 * broadbandGain + 0.3;
      doubleTalk = false;
      erleDb *= 0.92;
      return {
        refActive: false,
        doubleTalk: false,
        erleDb,
        gain: broadbandGain
      };
    }

    // 3. Convolve X with both Main and Shadow partition filters
    yMainRe.fill(0);
    yMainIm.fill(0);
    yShadRe.fill(0);
    yShadIm.fill(0);

    for (let p = 0; p < P; p++) {
      const idx = (xHead + p) % P;
      const xr = xRe[idx];
      const xi = xIm[idx];
      const wmr = wMainRe[p];
      const wmi = wMainIm[p];
      const wsr = wShadRe[p];
      const wsi = wShadIm[p];
      for (let k = 0; k < AEC_BINS; k++) {
        const a = xr[k];
        const b = xi[k];
        yMainRe[k] += a * wmr[k] - b * wmi[k];
        yMainIm[k] += a * wmi[k] + b * wmr[k];
        yShadRe[k] += a * wsr[k] - b * wsi[k];
        yShadIm[k] += a * wsi[k] + b * wsr[k];
      }
    }

    // Inverse FFT to obtain predicted echo (last 128 samples are linear convolution)
    fft.inverseHalfSpectrum(yMainRe, yMainIm, tmpRe, tmpIm);
    for (let i = 0; i < AEC_BLOCK; i++) yMainTime[i] = tmpRe[AEC_BLOCK + i];

    fft.inverseHalfSpectrum(yShadRe, yShadIm, tmpRe, tmpIm);
    for (let i = 0; i < AEC_BLOCK; i++) yShadTime[i] = tmpRe[AEC_BLOCK + i];

    // 4. Compute linear cancellation errors
    errMainTime.fill(0, 0, AEC_BLOCK);
    errShadTime.fill(0, 0, AEC_BLOCK);
    let eMainEnergy = 0;
    let eShadEnergy = 0;
    for (let i = 0; i < AEC_BLOCK; i++) {
      const em = mic128[i] - yMainTime[i];
      const es = mic128[i] - yShadTime[i];
      errMainTime[AEC_BLOCK + i] = em;
      errShadTime[AEC_BLOCK + i] = es;
      eMainEnergy += em * em;
      eShadEnergy += es * es;
    }

    // Update smoothed broadband powers
    refPowerBroad = 0.85 * refPowerBroad + 0.15 * refEnergy;
    micPowerBroad = 0.82 * micPowerBroad + 0.18 * micEnergy;
    errMainPowerBroad = 0.82 * errMainPowerBroad + 0.18 * eMainEnergy;
    errShadPowerBroad = 0.82 * errShadPowerBroad + 0.18 * eShadEnergy;

    // Two-path filter selection: copy shadow -> main when shadow clearly outperforms main
    let useShadowErr = false;
    if (
      errShadPowerBroad < errMainPowerBroad * 0.88 &&
      errShadPowerBroad < micPowerBroad * 0.92
    ) {
      for (let p = 0; p < P; p++) {
        wMainRe[p].set(wShadRe[p]);
        wMainIm[p].set(wShadIm[p]);
      }
      errMainPowerBroad = errShadPowerBroad;
      useShadowErr = true;
    } else if (errShadPowerBroad > micPowerBroad * 1.35) {
      // Shadow diverged during loud double-talk; reset shadow back to stable main filter
      for (let p = 0; p < P; p++) {
        wShadRe[p].set(wMainRe[p]);
        wShadIm[p].set(wMainIm[p]);
      }
      errShadPowerBroad = errMainPowerBroad;
    }

    // Never let filter blow up louder than raw mic
    let linearErr = useShadowErr ? errShadTime : errMainTime;
    let linearErrEnergy = useShadowErr ? eShadEnergy : eMainEnergy;
    if (linearErrEnergy > micEnergy * 1.25) {
      linearErr = null;
      linearErrEnergy = micEnergy;
    }

    // Estimate ERLE (linear echo cancellation ratio in dB)
    const rawErle =
      micPowerBroad > 1e-8
        ? 10 * Math.log10((micPowerBroad + 1e-9) / (Math.min(errMainPowerBroad, micPowerBroad) + 1e-9))
        : 0;
    erleDb = 0.9 * erleDb + 0.1 * Math.max(0, Math.min(40, rawErle));

    // Double-talk indicator with 3-frame (~24 ms) confirmation so brief nonlinear
    // plosive bursts from speakers never open the echo gate prematurely.
    const predictedEnergy = Math.max(0, micPowerBroad - errMainPowerBroad);
    const echoConverged = predictedEnergy > micPowerBroad * 0.25;
    const residualRatio = (eMainEnergy + 1e-8) / (micEnergy + 1e-8);
    const rawDoubleTalk =
      micRms > 0.02 &&
      eMainEnergy > refEnergy * 0.08 &&
      ((echoConverged && eMainEnergy > predictedEnergy * tuning.doubleTalkRatio) ||
        (!echoConverged && residualRatio > 0.88 && micRms > Math.max(0.06, refRms * 1.15)));
    if (rawDoubleTalk) {
      doubleTalkStreak = Math.min(20, doubleTalkStreak + 1);
    } else {
      doubleTalkStreak = Math.max(0, doubleTalkStreak - 2);
    }
    doubleTalk = doubleTalkStreak >= 3;

    // 5. Adapt frequency-domain NLMS filters
    fft.forwardReal(errMainTime, errMainRe, errMainIm);
    fft.forwardReal(errShadTime, errShadRe, errShadIm);

    // Total far-end bin power across all P partitions
    for (let k = 0; k < AEC_BINS; k++) {
      let pSum = 0;
      for (let p = 0; p < P; p++) {
        const xr = xRe[p][k];
        const xi = xIm[p][k];
        pSum += xr * xr + xi * xi;
      }
      xPowerSmooth[k] = 0.7 * xPowerSmooth[k] + 0.3 * pSum;
    }

    const muShadow = 0.42;
    const muMain = doubleTalk ? 0.03 : 0.22;
    const leak = 0.9997;

    if (refPowerBroad > 1e-7) {
      for (let p = 0; p < P; p++) {
        const idx = (xHead + p) % P;
        const xr = xRe[idx];
        const xi = xIm[idx];
        const wsr = wShadRe[p];
        const wsi = wShadIm[p];
        const wmr = wMainRe[p];
        const wmi = wMainIm[p];
        for (let k = 0; k < AEC_BINS; k++) {
          const denom = xPowerSmooth[k] + 1e-3;
          const a = xr[k];
          const b = xi[k];

          // Shadow update: W += mu * conj(X) * E / denom
          const esr = errShadRe[k];
          const esi = errShadIm[k];
          const gsr = (a * esr + b * esi) / denom;
          const gsi = (a * esi - b * esr) / denom;
          wsr[k] = wsr[k] * leak + muShadow * gsr;
          wsi[k] = wsi[k] * leak + muShadow * gsi;

          // Main update (slows during double-talk to protect room model)
          const emr = errMainRe[k];
          const emi = errMainIm[k];
          const gmr = (a * emr + b * emi) / denom;
          const gmi = (a * emi - b * emr) / denom;
          wmr[k] = wmr[k] * leak + muMain * gmr;
          wmi[k] = wmi[k] * leak + muMain * gmi;
        }
      }

      // Round-robin overlap-save gradient constraint (2 partitions per frame)
      const c1 = frameCounter % P;
      const c2 = (frameCounter + (P >> 1)) % P;
      constrainPartition(wShadRe, wShadIm, c1);
      constrainPartition(wMainRe, wMainIm, c2);
    }

    // 6. Residual Echo Suppression (Wiener post-filter in Hann overlap-add STFT)
    for (let i = 0; i < AEC_BLOCK; i++) {
      const sample = linearErr ? linearErr[AEC_BLOCK + i] : mic128[i];
      resInWindow[i] = resPrev[i] * hann[i];
      resInWindow[AEC_BLOCK + i] = sample * hann[AEC_BLOCK + i];
      resPrev[i] = sample;
    }

    fft.forwardReal(resInWindow, resRe, resIm);

    let gainAvg = 0;
    const activeYRe = useShadowErr ? yShadRe : yMainRe;
    const activeYIm = useShadowErr ? yShadIm : yMainIm;

    const coldWarmup = !echoConverged && !doubleTalk;
    const leakCoeff = coldWarmup ? Math.max(tuning.leakBeta, 2.5) : tuning.leakBeta;
    const activePartitions = coldWarmup ? Math.max(1, refRunFrames) : P;

    for (let k = 0; k < AEC_BINS; k++) {
      const ePow = resRe[k] * resRe[k] + resIm[k] * resIm[k];
      const yPow = activeYRe[k] * activeYRe[k] + activeYIm[k] * activeYIm[k];

      ePowerSmooth[k] = 0.55 * ePowerSmooth[k] + 0.45 * ePow;
      yPowerSmooth[k] = 0.65 * yPowerSmooth[k] + 0.35 * yPow;

      // Estimated nonlinear + unmodeled residual echo power in bin k.
      // Before the adaptive filter converges on a cold session (yPowerSmooth ~ 0),
      // normalize over activePartitions rather than full P so the first 320 ms of
      // speaker playback cannot leak through and trigger false barge-in.
      const resEchoPow =
        tuning.resAlpha * yPowerSmooth[k] +
        (leakCoeff * xPowerSmooth[k]) / activePartitions;

      let targetGain = 1.0 - resEchoPow / (ePowerSmooth[k] + 1e-7);
      const floor = doubleTalk ? tuning.minGain * 2.5 : tuning.echoOnlyFloor;
      if (targetGain < floor) targetGain = floor;
      if (targetGain > 1.0) targetGain = 1.0;

      // Fast attack when speech breaks through; fast clamp during cold-start warmup.
      const alpha = targetGain > gainSmooth[k] ? 0.55 : coldWarmup ? 0.65 : 0.25;
      gainSmooth[k] = gainSmooth[k] + alpha * (targetGain - gainSmooth[k]);

      resRe[k] *= gainSmooth[k];
      resIm[k] *= gainSmooth[k];
      gainAvg += gainSmooth[k];
    }

    broadbandGain = gainAvg / AEC_BINS;

    fft.inverseHalfSpectrum(resRe, resIm, tmpRe, tmpIm);
    for (let i = 0; i < AEC_BLOCK; i++) {
      resOut[i] = resOverlap[i] + tmpRe[i];
      resOverlap[i] = tmpRe[AEC_BLOCK + i];
      output128[i] = resOut[i];
    }

    frameCounter++;
    return {
      refActive: true,
      doubleTalk,
      erleDb,
      gain: broadbandGain
    };
  }

  return {
    setPreset(next) {
      if (next === "light" || next === "balanced" || next === "strict") {
        preset = next;
      }
    },
    reset,
    processBlock,
    getStats() {
      return { refActive, doubleTalk, erleDb, gain: broadbandGain };
    }
  };
}

export { AEC_RATE, AEC_BLOCK, AEC_FFT, AEC_PARTITIONS, createPartitionedAec };
