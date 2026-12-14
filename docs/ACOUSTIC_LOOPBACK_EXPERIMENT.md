# Live Acoustic QPSK Loopback Experiment

**Status:** Tier 1 single-host physical speaker-to-microphone empirical capture and Tier 4 replay verification  
**Scope:** Real-time over-the-air QPSK transmission and reception across this Windows 11 host's physical speaker and digital microphone array, raw 16-bit mono WAV archival with SHA-256 digests, pilot frame synchronization, complex channel estimation, conservative `QAMRefusalGate` authorization vs. refusal behavior, offline WAV replay, and Tier 4 Virtual Layer / Ed25519 quorum / E-CPU admission.  
**Non-goals:** Independent two-host acoustic links, physical emitter authentication, hardware attestation, cryptographic binding of microphones/speakers, or claims of general-purpose acoustic computation.

## 1. Experimental question and channel equations

Can R-CPU's pure-stdlib QPSK demodulator, pilot channel estimator, and strict open-disk refusal gate reliably distinguish valid over-the-air physical QPSK symbols from room reverberation, low-SNR noise, OS audio DSP attenuation, ambient silence, and carrier mismatch — and refuse without mutating Tier 4 Virtual Layer authority state whenever physical channel uncertainty crosses the guard band?

For received physical waveform \(r[n]\), the acoustic speaker–room–microphone path satisfies:

\[
r[n] = \sum_{\ell=0}^{L-1} h_\ell \, x[n - \tau_0 - \ell] + w[n],
\]

where \(\tau_0 = \tau_{\text{buf}} + \tau_{\text{air}}\) is the host audio buffer round-trip latency plus acoustic propagation delay, \(h_\ell\) is the combined transducer and room impulse response, and \(w[n]\) is ambient room and ADC noise.

Given \(M = 6\) aperiodic pilot symbols (`DEFAULT_PILOT_PREAMBLE = ("Q0", "Q0", "Q1", "Q3", "Q2", "Q1")`) with relative pilot residual \(\rho = \text{residual\_rms} / |\hat{h}|\) and `uncertainty_sigma = 3.0`, the conservative post-equalization Euclidean uncertainty radius in `rcpu/channel_est.py` scales approximately as:

\[
\hat{\sigma} = \sqrt{\frac{\sum_{k=1}^{M} |r_k|^2}{2(M-1)}} = \sqrt{\frac{3}{5}}\,\text{residual\_rms} \approx 0.775\,\text{residual\_rms},
\]

\[
\varepsilon_{\text{eq}}(\rho) \approx \frac{3\hat{\sigma} + \frac{3\hat{\sigma}}{\sqrt{M/2}}|\hat{z}|}{|\hat{h}| - \frac{3\hat{\sigma}}{\sqrt{M/2}}} \approx \frac{3.666\,\rho}{1 - 1.342\,\rho} \quad (|\hat{z}| \approx 1).
\]

Under `QAMRefusalGate(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)`, a symbol is authorized if and only if \(|\hat{z} - Q_k| + \varepsilon_{\text{eq}} < 0.35\). Consequently, pilot residuals \(\rho \gtrsim 7.5\%\) automatically push \(\varepsilon_{\text{eq}} \gtrsim 0.30\) and cause conservative refusal even when every decoded symbol lies in the correct quadrant.

## 2. Host hardware and empirically discovered driver phenomena

Measured on Windows 11 (AMD64, Python 3.14.0, 25 PortAudio devices):
- **Input (default MME index 1):** `Microphone Array (2- Intel® Smart Sound Technology for Digital Microphones)`
- **Output (default MME index 3):** `Speakers (2- Realtek(R) Audio)`
- **WASAPI alternative (indices 9 / 8, 48 kHz):** same physical transducers via Windows WASAPI.

Running live `sounddevice.playrec` captures revealed four real hardware/driver behaviors that offline simulation did not exhibit:

1. **Windows MME round-trip latency exceeds 0.40 s:** Measured MME round-trip latency was `0.392–0.442 s` (vs. `0.217–0.236 s` on WASAPI). The original `capture_live_acoustic_loopback` default `capture_tail_s=0.35` (plus `0.05 s` trail silence = `0.40 s`) truncated the end of frames on default Windows MME. Default `capture_tail_s` was raised to `0.65 s`.
2. **Microphone stream wakeup fade-in (~250–350 ms) and cold-codec sleep:** Opening a capture stream from idle causes the Intel SST microphone array gain to ramp from ~30% to 100% over the first ~250–350 ms (distorting `PILOT[0..3]` when `lead_silence_s=0.05`). Adding `capture_lead_s=0.40` in `capture_live_acoustic_loopback` absorbs the normal stream wakeup ramp. After extended idle (>1–4 min), a first cold-start Realtek codec wakeup can still exhibit elevated jitter (`latency = 0.434 s`, `pilot_res_pct = 9.46%`), which R-CPU honestly refuses (`0/4` authorized).
3. **Intel SST stationary-tone DSP suppression at ~1.0 s:** Continuous narrowband QPSK carriers lasting longer than `~0.96–1.00 s` trigger Intel SST noise suppression / echo cancellation, clamping received amplitude by roughly `-15 dB` (`|z|` drops from `~1.00` to `~0.18` at both 4 kHz and 18 kHz while preserving carrier phase within `±0.05 rad`). Keeping active packet duration below `~0.96 s` (e.g., 10 symbols × `0.08 s = 0.80 s`) stays inside the linear passband window; exceeding `1.0 s` reliably triggers `QAMRefusalGate` null-zone refusal on late symbols.
4. **Frequency-dependent room reverberation (ISI):** Across a 2–20 kHz sweep at constant `0.08 s` symbols (`core_trim_fraction=0.25`), pilot residual % was dominated by linear room multipath (constant ~6–7% at 4 kHz across a 33 dB TX amplitude sweep from `0.35` down to `0.008`), peaked at `38.8%` at 12 kHz (room comb-filter notch), and dropped to `3.2–5.9%` at near-ultrasonic 18 kHz where room absorption damps late reflections faster. Using `core_trim_fraction=0.28` (`22.4 ms` guard trim per symbol edge) yielded `20/20` authorizations across 5 consecutive 18 kHz runs and `13/20` across 5 consecutive 4 kHz runs.

## 3. Reproducible empirical battery and archived WAV results

Run live capture on physical speakers/microphone:

```sh
python -m rcpu.acoustic_experiment --out-dir artifacts/empirical_acoustic
```

Verify raw WAV SHA-256 digests and replay every captured WAV deterministically offline (zero audio hardware required):

```sh
python -m rcpu.acoustic_experiment --replay-manifest artifacts/empirical_acoustic/empirical_report.json
```

Archived capture set in `artifacts/empirical_acoustic/empirical_report.json` (`2026-12-04T19:59:48Z`, default MME devices `[1, 3]`, `QAMRefusalGate(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)`):

| Scenario | Raw WAV (`SHA-256` prefix) | Carrier / Duration | Pilot Res. % | `sync_coherence` (`min(pilot, wave)`) | Live Auth Match | Offline Replay Match (`is_live_capture=False`) | Outcome |
|---|---|---|---:|---:|---:|---:|---|
| `live_18khz_authorized` | `live_18khz_authorized.wav` (`016590da`) | 18 kHz / 0.80 s | 3.22% | 0.9780 | 4/4 | 4/4 | All 4 payload symbols (`Q3, Q0, Q2, Q1`) authorized (`max_unc=0.125`) |
| `live_4khz_audible` | `live_4khz_audible.wav` (`3cbfa94c`) | 4 kHz / 0.80 s | 5.01% | 0.9898 | 4/4 | 4/4 | All 4 payload symbols (`Q3, Q0, Q2, Q1`) authorized (`max_unc=0.201`) |
| `live_4khz_low_snr_refusal` | `live_4khz_low_snr_refusal.wav` (`a1c2502a`) | 4 kHz / amp `0.008` | 5.83% | 0.1807 | 0/4 | 0/4 | 100% refused (`max_unc=0.574`, `uncertainty_crosses_acceptance_boundary`) |
| `live_18khz_dsp_suppression_refusal` | `live_18khz_dsp_suppression_refusal.wav` (`a7144ac7`) | 18 kHz / 1.44 s | 2.93% | 0.9880 | 2/6 | 2/6 | Ticks 0–1 before ~1.0 s authorized; ticks 2–5 after DSP suppression refused |
| `ambient_silence_control` | `live_ambient_silence_control.wav` (`50873663`) | Zero TX / 1.80 s | — | 0.0020 | 0/4 | 0/4 | Strict `min_sync_coherence=0.80` raises `AcousticCaptureError` (`0.0020 < 0.8000`); gate refuses 4/4 |
| `cross_carrier_refusal_control` | Replays `live_18khz_authorized.wav` (`016590da`) at 17.5 kHz | 17.5 kHz demod | — | 0.0171 | — | 0/4 | 100% refused under 500 Hz carrier mismatch (`pilot_coh=0.9974` sidelobe vs `wave_coh=0.0171`) |

An independent live run of the same suite on **Windows WASAPI** (`--input-device 9 --output-device 8`, lower latency `0.219–0.249 s`) yielded `4/4` authorized at 18 kHz (`pilot_res_pct = 5.20%`, `max_unc = 0.205`, Tier 4 `4/4` committed), `0/4` at 4 kHz (`pilot_res_pct = 7.82%`, `max_unc = 0.329`, honestly refused due to room ISI), `0/4` on low-SNR control, `2/6` on 18 kHz DSP suppression, `0/4` on ambient control, and `0/4` on cross-carrier control.

### Tier 4 Virtual Layer and E-CPU admission on saved real WAVs

Replaying `live_18khz_authorized.wav` and `live_4khz_low_snr_refusal.wav` through `VirtualLayerAuthorityBridge` backed by the sibling `The Virtual Layer` (`Signal8Backend`, `ReceiverHypervisor`, durable `EffectLedger` WAL, 3-node 2-of-3 `Ed25519QuorumCluster`, `CasQuantumRegister`) and `E-CPU-main` (`PhaseObservation`):

- `replay_is_live_capture = False` (offline replay never claims live reception);
- Ticks 0–3 (`Q3, Q0, Q2, Q1`) committed cleanly with Signal8 coordinates `(7, 1, 5, 3)`, Ed25519 quorum certificates, and CAS epoch advancing `0 -> 4`;
- Idempotent WAL replay of tick 0 returned `stage = "replayed_idempotent"`, `executed_now = False`, CAS epoch unchanged (`4 -> 4`);
- Submitting the same observation with uncertified `EpistemicStatus.FITTED` was refused at `hypervisor_refused` (`CAS epoch = 4`);
- All 4 ticks of `live_4khz_low_snr_refusal.wav` were refused at `signal_gate_refused`, leaving both CAS epoch (`4 -> 4`) and WAL file lines (`8 -> 8`) completely untouched;
- All 4 authorized observations projected cleanly via `to_ecpu_phase_observation` into E-CPU `PhaseObservation` records with matching `phase_quadrant` (`3, 0, 2, 1`).

## 4. Evidence limits

1. **Single-host loopback is not an independent multi-host link.** Both speaker and microphone belong to the same laptop with shared host clock domains (explaining `< 1 ppm` observed carrier phase stability). Two independent hosts will exhibit crystal clock skew (CFO), requiring per-symbol or sliding-window phase tracking (`PilotChannelTracker`).
2. **Room/hardware sensitivity.** As demonstrated by the cold-start `0/4` MME run (`pilot_res_pct = 9.46%`), an earlier MME `3/4` 18 kHz run (tick 0 refused at `dist = 0.099, unc = 0.325`), and the WASAPI `0/4` 4 kHz run (`pilot_res_pct = 7.82%`), acoustic reliability is sensitive to codec power management, room reverberation/motion at \(\lambda_{18\text{ kHz}} \approx 1.9\text{ cm}\), and OS audio enhancements. R-CPU treats marginal channel quality as a refusal rather than lowering safety margins.
3. **No source authentication.** `contributing_sources` labels remain unauthenticated observation metadata; cryptographic authority rests strictly in the receiver-owned Virtual Layer hypervisor and Ed25519 quorum.
