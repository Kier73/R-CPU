# R-CPU Tiers, Empirical Experiments, and Status

This document preserves the Tier 0 to Tier 4 status matrix, acoustic loopback record, Tier 4 Virtual Layer authority pipeline, passive thermal capture protocol, module catalog, and next falsifiable physical experiments migrated from the root README.

## Tiers and Evidence

| Tier | Status | Scope |
|---|---|---|
| **0** | Implemented | Deterministic software IQ simulation with drift, persistent echoes, Rayleigh uncertainty, pilot channel estimation, refusal-gated state demo, PSA scalar reference, M17 Golay/RRC FEC, and Triplet software reference |
| **1** | Implemented (offline & single-host live loopback verified) | Passive thermal/CPU capture, replay and RC baseline; QPSK WAV generation, pilot-synchronized acoustic demodulator/equalizer, `sounddevice` live speaker-to-mic loopback driver, and archived Windows 11 empirical WAVs + Tier 4 replay ([Acoustic Loopback Experiment](ACOUSTIC_LOOPBACK_EXPERIMENT.md)) |
| **2** | Proposed | Independently controlled physical emitters and receivers |
| **3** | Proposed | Calibrated heterogeneous physical domains |
| **4** | Implemented (integration bridge) | `rcpu.vl_bridge` wiring into Virtual Layer `Signal8Backend`, `ReceiverHypervisor`, `EffectLedger`, `CasQuantumRegister`, `Ed25519QuorumCluster`, and E-CPU `PhaseObservation` |

## Acoustic QPSK Receive Path

- **Offline WAV and PCM loopback (`AcousticCaptureSubstrate`, `load_acoustic_wav_substrate`, `demodulate_qpsk_wav`):** Supports plain WAV files (`rcpu.tier1_probe.generate_acoustic_qpsk_wav`) and pilot-framed packets (`generate_framed_qpsk_wav`, 6-symbol aperiodic preamble `("Q0", "Q0", "Q1", "Q3", "Q2", "Q1")`), single-pass complex baseband prefix-sum synchronization (`find_frame_start`), exact 2x2 OLS quadrature demodulation (`demodulate_symbol_window`), in-symbol residual/drift bounds, and pilot equalization. Multi-channel WAVs raise `AcousticCaptureError` unless an explicit 0-based `channel` is supplied. Offline captures report `is_live_capture=False`.
- **Optional live speaker-to-microphone capture (`list_audio_devices`, `capture_live_acoustic_loopback`, `rcpu.acoustic_experiment`):** Lazily imports optional `sounddevice` and `numpy`, runs concurrent `playrec` with leading warmup silence (`capture_lead_s = 0.40` s) and trailing padding (`capture_tail_s = 0.65` s), records physical device and host-API provenance (`is_live_capture=True`), and archives raw WAVs plus SHA-256 manifests under `artifacts/empirical_acoustic/`.

## Tier 4 Virtual Layer and E-CPU Authority Bridge

`rcpu.vl_bridge.VirtualLayerAuthorityBridge.admit_observation` evaluates via dependency injection:

1. `QAMRefusalGate` (signal quorum + open disk + closed uncertainty ball).
2. `rcpu.signal8` plus optional `vl.signal.Signal8Backend.observe_symbol` (Voronoi ambiguity check and observer-covariant verification).
3. `vl.authority.ReceiverHypervisor` (`EpistemicStatus.CERTIFIED_GROUND`, admitted ground fingerprint, receiver cost ceiling).
4. `vl.authority.EffectLedger.execute_idempotent` (serialized with pre-WAL CAS and quorum checks), optional `vl.authority.Ed25519QuorumCluster` (`2q > N` immutable certificate), and `vl.authority.CasQuantumRegister` monotonic advance.

`to_ecpu_phase_observation` projects an `AUTHORIZED` R-CPU decision (`Q0` to `Q3`) into E-CPU's `mailcpu.observation.PhaseObservation`.

## Passive Thermal Capture and Replay

See [Thermal Memory Experiment](THERMAL_MEMORY_EXPERIMENT.md). `rcpu.thermal` (added in v0.4.0) captures host-reported thermal zones and interval-ending CPU busy fraction into atomically written SHA-256-chained JSONL files, keeps missing sensors explicit, requires caller-supplied temperature uncertainty bounds for PSA frames (`encode_thermal_windows`), and fits an exploratory first-order thermal RC baseline scored on held-out segments against persistence:

```sh
rcpu-thermal-capture thermal-session.jsonl --samples 180 --interval 1
rcpu-thermal-analyze thermal-session.jsonl --zone thermal_zone0 --uncertainty-c 0.5 --window-size 5
```

This experiment does not alter workloads, fans, clocks, power, or firmware controls. Hash chaining detects accidental tampering or truncation only and does not attest hardware identity.

## Module Catalog

- `rcpu/address_space.py`: domain registry and observation envelope.
- `rcpu/sim_iq.py`: deterministic IQ channel simulator (drift, echoes, Rayleigh uncertainty).
- `rcpu/channel_est.py`: pilot-based channel estimator, equalizer, and sliding tracker.
- `rcpu/qam_gate.py`: exact-count quorum and refusal gate.
- `rcpu/signal8.py`: Virtual Layer Signal8 representation bridge.
- `rcpu/acoustic.py` & `rcpu/acoustic_experiment.py`: QPSK acoustic demodulator, pilot sync, WAV substrate, and empirical loopback battery.
- `rcpu/vl_bridge.py`: Tier 4 Virtual Layer authority and E-CPU observation bridge.
- `rcpu/coordinator.py`: in-memory evidence-gated state transition example (non-durable; lost on restart).
- `rcpu/psa.py`: bounded feature/state contracts and reference operators.
- `rcpu/triplet.py` & `rcpu/triplet_demo.py`: exact $2I$ backend, continuous quaternions, and reversible interpreter.
- `rcpu/capability_entrypoints.py`: capability RPC entrypoints for `rcpu.reversible-triplet-compiler` and `rcpu.rayleigh-belnap-gate`.
- `rcpu/tier1_probe.py`, `rcpu/thermal.py`, `rcpu/m17_fec.py`: host probes, acoustic WAV generator, thermal baseline, and libm17 RRC + Golay(24,12,8) FEC.

## Next Falsifiable Physical Experiments

- Extend single-host acoustic loopback (shared DAC/ADC clock) to an independent two-host speaker-to-microphone link with real crystal clock skew (CFO), verifying `PilotChannelTracker` tracking and occlusion refusal under authenticated emitter identities.
- For Triplet, capture two synchronized complex-valued physical channels with calibration provenance, estimate a geodesic baseline, evaluate held-out innovations against drift envelopes, and test physical re-emission only in a separate follow-up experiment.

## Live Verification Record (2027-01-02)

- `python -m pytest -q`: `159 passed, 41 subtests passed` (`EXIT 0`).
- `python -m rcpu.demo`: `EXIT 0` (applies `Q0` constructive agreement, refuses destructive null zone and off-lattice samples).
- `python -m rcpu.triplet_demo`: `EXIT 0` (`execution_status: ACCEPT`, `return_status: IDENTITY`, `two_i_feistel_round_trip_exact: true`, `physical_computation_claimed: false`).
- `capabilities/rcpu.reversible-triplet-compiler.capability.json` and `capabilities/rcpu.rayleigh-belnap-gate.capability.json`: dual-validated under `vl.capability_conformance audit` (`EXIT 0`, LF, zero-float wire).
