# R-CPU

**Real-Substrate Localhost Virtual Machine** — a physical-signal substrate whose observations can be interpreted by the Virtual Layer and admitted by E-CPU authority.

R-CPU explores a different computational boundary from a conventional instruction processor:

> A physical medium supplies observations; a separate semantic and authority path decides whether those observations may change accepted computational state.

The repository contains a Tier 0 complex-baseband simulator with channel drift and noise-derived uncertainty, pilot-based channel estimation and equalization, an evidence-refusal gate, an in-memory lineage coordinator, a thin Signal8 representation bridge, a Tier 1 acoustic QPSK demodulation / optional live loopback receive path, M17 Golay(24,12,8) / RRC physical-link FEC primitives, passive thermal capture / RC baseline utilities, PSA bounded feature/state operators, a Triplet reversible-quaternion software reference, a Tier 4 Virtual Layer / E-CPU authority bridge, and regression tests.

## Architecture

1. **Physical substrate:** emitters and a measured medium produce complex IQ observations.
2. **Signal interpretation:** pilot-based equalization and the refusal gate check observations against an explicit signal constellation and conservative uncertainty policy.
3. **Signal/state representation:** PSA and Signal8 preserve measured features, phase, provenance and uncertainty.
4. **Experimental Triplet language:** continuous S³ operations and an exact binary-icosahedral group backend provide reversible, phase-addressed instruction experiments.
5. **Semantic execution:** an admitted observation or derived representation can be presented to a Virtual Layer / E-CPU computation as an input.
6. **Receiver authority:** accepted state changes, durable effects, signatures, quorum certificates and recovery belong to the existing receiver-owned authority systems.

R-CPU does not duplicate receiver authority, durable consensus, or the Hypervisor. Triplet is an experimental reversible operator language and reference interpreter; it is not yet a physical computer or a complete general-purpose ISA.

## Implemented signal law

For symbol tick t, the Tier 0 simulator evolves medium gain and phase state

    phi_med[t] = phi_med[t-1] + delta_phi + eta_phi[t]
    g_med[t]   = g_med[t-1] * exp(alpha_g + eta_g[t])

and computes

    d_i[t] = g_med[t] exp(j phi_med[t]) * g_i exp(j phi_i) x[i,t]
    s[t]   = sum_i d_i[t] + sum_i r_i exp(j psi_i) d_i[t-1] + r_med exp(j psi_med) s[t-1]
    y[t]   = s[t] + n[t]

where g and phi are direct-path gain and phase, r and psi describe one-tick multipath echoes (which persist across silent ticks), and n is complex Gaussian noise with per-axis standard deviation sigma. The simulator advances ticks once and contiguously after its initial tick; staged bursts cannot be skipped, and a returned tick cannot be changed or re-observed.

The observation envelope carries a non-negative IQ uncertainty radius epsilon. For complex AWGN with per-axis standard deviation sigma, the Tier 0 simulator reports a Rayleigh-calibrated uncertainty radius epsilon = k * sigma (default k = 3.0, covering 1 - exp(-k^2 / 2) ~= 98.89% of 2D noise realizations), which collapses to 0.0 only when sigma = 0.0.

The unit-energy QPSK symbols are

    Q0 = (1 + j) / sqrt(2)
    Q1 = (-1 + j) / sqrt(2)
    Q2 = (-1 - j) / sqrt(2)
    Q3 = (1 - j) / sqrt(2)

For configured exact quorum q, ideal constructive targets are q Qk. The gate requires exactly q distinct source labels, rejects the destructive null zone, and authorizes only samples strictly inside one non-overlapping target disk:

    |y[t] - q Qk| + epsilon < acceptance_radius

Fewer than q distinct source labels yield INSUFFICIENT_QUORUM; more than q, destructive interference, and off-lattice samples yield CONFLICT. Source labels are claims inside the observation envelope, not authenticated identities. A real receiver must bind physical sources to independently trusted identities before treating them as a security quorum.

## Pilot-based channel estimation and equalization

The `rcpu.channel_est` module estimates an unknown flat-fading complex channel from known pilot targets `x_k` and measured observations `y_k`:

    h_hat     = (sum_k conj(x_k) * y_k) / (sum_k |x_k|^2)
    r_k       = y_k - h_hat * x_k
    sigma_hat = sqrt(sum_k |r_k|^2 / (2 * (M - 1)))       (M >= 2 pilots)

By default at least 2 pilots are required so residual variance has at least 2 real degrees of freedom and a 1-pilot exact fit cannot falsely claim zero noise. Equalizing an observation `z_hat = y / h_hat` propagates both pre-equalization noise and channel-estimate uncertainty (plus optional per-tick drift margin) into a conservative post-equalization `uncertainty_radius`:

    eps_eq = (eps_n + eps_h_eff * |z_hat|) / (|h_hat| - eps_h_eff)

When effective channel uncertainty reaches `|h_hat|`, the channel is unidentifiable and equalization either raises `ChannelEstimationError` (`strict=True`) or outputs an observation whose uncertainty radius forces downstream refusal (`strict=False`). `PilotChannelTracker` maintains a sliding pilot window for drifting channels.

## Signal8 correspondence

R-CPU's four QPSK phase positions are the odd eighth-turn coordinates in the Virtual Layer's Signal8 algebra:

| R-CPU symbol | Signal8 coordinate | Phase |
|---|---:|---:|
| Q0 | 1 | 45 degrees |
| Q1 | 3 | 135 degrees |
| Q2 | 5 | 225 degrees |
| Q3 | 7 | 315 degrees |

The rcpu.signal8 module contains only this mapping and an observation adapter. It does not duplicate Signal8 arithmetic or observer reframing. The signal8_components function preserves measured phase without snapping it to a constellation symbol and keeps amplitude / observation provenance separately. When an observation carries a positive IQ uncertainty radius epsilon > 0, the adapter derives a conservative phase-error bound asin(epsilon / |y|) when the uncertainty disk excludes the origin (or pi radians when epsilon >= |y|); an explicitly supplied calibration bound must be at least this large. When epsilon == 0, the caller must supply `phase_error_bound` explicitly so unknown phase error is never silently treated as zero. The components can construct the Virtual Layer's existing SignalPhasorValue when its class is supplied:

    components.to_virtual_layer_value(SignalPhasorValue)

The Signal8 backend remains the source of truth for observer reframing, phasor arithmetic and three-valued branch semantics.

## Acoustic QPSK receive path

The `rcpu.acoustic` module implements a pure-stdlib QPSK acoustic transmit/receive pipeline plus an optional live loopback capture path:

- **Offline WAV and PCM loopback (`AcousticCaptureSubstrate`, `load_acoustic_wav_substrate`, `demodulate_qpsk_wav`):** supports both plain WAV files generated by `rcpu.tier1_probe.generate_acoustic_qpsk_wav` and pilot-framed packets (`generate_framed_qpsk_wav`, defaulting to the 6-symbol aperiodic low-sidelobe preamble `DEFAULT_PILOT_PREAMBLE = ("Q0", "Q0", "Q1", "Q3", "Q2", "Q1")` to avoid periodic 1-symbol sync slips). Uses a single-pass complex baseband prefix sum for phase-invariant matched-filter frame synchronization (`find_frame_start`, rejecting dead/silent buffers below `min_sync_score`), exact 2x2 OLS quadrature demodulation (`demodulate_symbol_window`), in-symbol residual noise + split-half drift bounds, and pilot channel equalization (`rcpu.channel_est`). Multi-channel WAVs raise `AcousticCaptureError` by default unless a 0-based `channel` is explicitly selected. Offline captures always report `is_live_capture=False` in metadata and never claim live acoustic loopback.
- **Optional live speaker-to-microphone capture (`list_audio_devices`, `capture_live_acoustic_loopback`, `rcpu.acoustic_experiment`):** lazily imports optional `sounddevice` and `numpy` (core `rcpu` remains zero-dependency), runs concurrent `sounddevice.playrec` transmission and capture with leading stream-warmup silence (`capture_lead_s`, default `0.40` s to absorb OS microphone fade-in transients) and trailing capture padding (`capture_tail_s`, default `0.65` s to absorb Windows MME ~0.41 s round-trip latency without truncating the received frame), records physical input/output device and host-API provenance with `is_live_capture=True`, and saves raw captured WAVs + SHA-256 manifests for auditable offline replay. See [`docs/ACOUSTIC_LOOPBACK_EXPERIMENT.md`](docs/ACOUSTIC_LOOPBACK_EXPERIMENT.md) for measured Windows 11 physical loopback results, DSP suppression thresholds, and refusal controls.

## Tier 4 Virtual Layer and E-CPU authority bridge

The `rcpu.vl_bridge` module connects R-CPU observations to the sibling Virtual Layer (`vl.authority`, `vl.signal`) and E-CPU (`mailcpu.observation`) authority paths via dependency injection (zero mandatory dependencies):

- `VirtualLayerAuthorityBridge.admit_observation` evaluates:
  1. `QAMRefusalGate` (signal quorum + open disk + closed uncertainty ball),
  2. `rcpu.signal8` + optional `vl.signal.Signal8Backend.observe_symbol` (Voronoi ambiguity check and observer-covariant coordinate verification),
  3. `vl.authority.ReceiverHypervisor` (requires `EpistemicStatus.CERTIFIED_GROUND`, admitted ground fingerprint, and cost within receiver ceiling),
  4. `vl.authority.EffectLedger.execute_idempotent` (serialized under a bridge lock with pre-WAL CAS and quorum membership checks to prevent stranded uncommitted intents), optional `vl.authority.Ed25519QuorumCluster` (cryptographic `2q > N` authority quorum, returned as a deeply immutable certificate on receipts), and `vl.authority.CasQuantumRegister` (monotonic CAS epoch advance).
- `to_ecpu_phase_observation` projects an `AUTHORIZED` R-CPU decision (`Q0`–`Q3`) into E-CPU's `mailcpu.observation.PhaseObservation`.

## State transition and limits

RCPUCoordinator provides a process-local example of evidence-gated state mutation. It uses a lock, optional predecessor / generation checks, and an in-memory observation-digest replay cache. A refused observation leaves registers, generation and high-water digest unchanged. The QAM gate admits only when the complete closed uncertainty ball is strictly contained in one acceptance disk; uncertainty intersecting the destructive null zone or a target boundary is refused.

The in-memory coordinator cache is lost on restart and is not durable replay protection. The coordinator does not authenticate source labels or persist effects. Production integration must use `VirtualLayerAuthorityBridge` backed by the existing Virtual Layer receiver-owned authority, write-ahead effect ledger, compare-and-swap state and quorum / continuity contracts. Signal agreement and authority quorum are different concepts:

- **Signal quorum:** a configured number of distinct source labels contributed to one measured composite.
- **Authority quorum:** trusted, independently admitted authorities certify a state transition under a persistent lineage.

## PSA-0.1 cross-modal feature and state layer

The `rcpu.psa` module adds a modality-neutral scalar feature contract alongside (not in place of) the complex-IQ observation path. It provides:

- `ChannelDescriptor` for source identity, units, nominal rate, freshness and affine calibration provenance;
- `TimedScalarSample` and `FeatureFrame` for monotonic timestamps, explicit missing samples, sample coverage and feature uncertainty bounds;
- a reference scalar encoder for level, slope and mean-square energy;
- bounded recurrent `StateBlock` updates with elapsed-time decay, sparse coupling and conservative uncertainty propagation;
- deterministic floating-point operators and saturating signed Q16.16 reference arithmetic.

The first encoder is intentionally small. It does not perform spectral analysis, microphone capture, sensor attestation, or authority decisions. A valid sample must carry an explicit finite uncertainty bound; unknown uncertainty is not silently treated as zero. Partial feature frames require explicit opt-in at the state transition. See [`docs/PSA_RCPU_SPEC.md`](docs/PSA_RCPU_SPEC.md) for the equations, data contract and acceptance criteria.

## Triplet-0.1 reversible quaternion language

The new `rcpu.triplet` module develops the machine as a software reference:

- exact binary icosahedral group (120 unit quaternions) in `Z[phi]`, with a phase-addressed finite interpreter and exact multiplication table;
- an exact `TwoIBranchProgram` evaluator whose Boolean-selected, non-commutative group word becomes a deliberately lossy Feistel `F` while preserving exact pair reversal;
- continuous unit-quaternion arithmetic with distinct S³ spinor and SO(3) orientation metrics, canonical IMU innovations, and the two-complex-channel representation;
- Feistel reversible rounds that admit arbitrary, including non-injective, deterministic transforms;
- phase snapshots retained by both continuous and finite interpreters so reverse execution restores registers and the original phase clock;
- ground/innovation extraction from an IMU-style geodesic prediction, including an uncertainty- and provenance-preserving adapter from PSA feature frames;
- metric-aware instruction drift contracts, full Feistel product-space Jacobian estimates, and two-register directional return residuals;
- a versioned `TripletProgram` JSON operator language with canonical serialization, SHA-256 program identity, closed built-in opcodes and no dynamic code evaluation;
- guarded hemisphere selection whose uncertainty-derived branch guard defers ambiguous input without committing a partial round;
- a runnable synthetic vibration-emulation demonstration via `python -m rcpu.triplet_demo` or the `rcpu-triplet-demo` console command.

A minimal program can be serialized, reloaded and replayed:

~~~json
{
  "version": "triplet-0.1",
  "instructions": [
    {"address": 0, "opcode": "COLLAPSE", "phase_advance_rad": 0.25},
    {"address": 1, "opcode": "PHASE_RIGHT", "axis": [0, 0, 1], "gain_rad": 0.04}
  ]
}
~~~

The software inverse and a physical wavefield return are separate mechanisms. A passing software round-trip does not demonstrate physical time reversal or computation in a vibrating medium. The implementation and physical experiment contract are documented in [`docs/TRIPLET_0_1.md`](docs/TRIPLET_0_1.md).

## Tiers and evidence

| Tier | Status | Scope |
|---|---|---|
| 0 | Implemented | Deterministic software IQ simulation with drift, persistent echoes, Rayleigh uncertainty, pilot channel estimation, refusal-gated state demo, PSA scalar reference, M17 Golay/RRC FEC, and Triplet software reference |
| 1 | Implemented (offline & single-host live loopback verified) | Passive thermal/CPU capture, replay and RC baseline; QPSK WAV generation, pilot-synchronized acoustic demodulator / equalizer, `sounddevice` live speaker-to-mic loopback driver, and archived Windows 11 empirical WAVs + Tier 4 replay (`docs/ACOUSTIC_LOOPBACK_EXPERIMENT.md`) |
| 2 | Proposed | Independently controlled physical emitters and receivers |
| 3 | Proposed | Calibrated heterogeneous physical domains |
| 4 | Implemented (integration bridge) | `rcpu.vl_bridge` wiring into Virtual Layer `Signal8Backend`, `ReceiverHypervisor`, `EffectLedger`, `CasQuantumRegister`, `Ed25519QuorumCluster`, and E-CPU `PhaseObservation` |

No physical RF computation, hardware attestation, distributed network consensus, or performance advantage is claimed by the current implementation. Live acoustic loopback behavior depends on physical speaker/microphone hardware and room acoustics and is verified separately from offline WAV tests.

## Install and run

Python 3.10 or newer; no mandatory runtime dependencies (`sounddevice` and `numpy` are optional for live audio loopback).

    python -m pip install -e .
    python -m rcpu.demo
    python -m rcpu.triplet_demo
    python -m unittest discover -s tests -v

The Tier 0 demo exercises constructive agreement, destructive cancellation and off-lattice refusal. The Triplet demo uses synthetic IMU-style data to derive an innovation, execute a serialized phase-addressed program containing a lossy instruction, and uncompute the register pair and phase clock. It also evaluates an exact Boolean branching word in 2I and uses it as a lossy Feistel transform. It is a software experiment, not a physical vibration-computation claim. The Triplet-specific test module exercises exact group closure, 2I branch-product order, lossy Feistel reversal, finite and continuous phase-address replay, JSON program validation, innovation provenance and drift classification.

## Repository layout

- rcpu/address_space.py — domain registry and observation envelope
- rcpu/sim_iq.py — deterministic IQ channel simulator (drift, echoes, Rayleigh uncertainty)
- rcpu/channel_est.py — pilot-based channel estimator, equalizer and sliding tracker
- rcpu/qam_gate.py — exact-count quorum and refusal gate
- rcpu/signal8.py — Virtual Layer Signal8 representation bridge
- rcpu/acoustic.py — QPSK acoustic demodulator, pilot sync, WAV substrate and optional live loopback
- rcpu/acoustic_experiment.py — reproducible live acoustic loopback capture battery and SHA-256-verified offline/Tier-4 replay
- rcpu/vl_bridge.py — Tier 4 Virtual Layer authority & E-CPU observation bridge
- rcpu/coordinator.py — in-memory evidence-gated state transition
- rcpu/psa.py — bounded feature/state contracts and reference operators
- rcpu/triplet.py — exact 2I backend, continuous quaternions and reversible interpreter
- rcpu/tier1_probe.py — host probes and acoustic WAV generator
- rcpu/thermal.py — passive thermal capture, integrity-checked replay and RC baseline
- rcpu/m17_fec.py — libm17 81-tap RRC pulse shaping, Golay(24,12,8) Chase-II soft decoder, and quadratic interleaver
- docs/PSA_RCPU_SPEC.md — PSA equations and data contract
- docs/TRIPLET_0_1.md — Triplet language and experiment contract
- docs/ACOUSTIC_LOOPBACK_EXPERIMENT.md — live speaker-to-microphone empirical results, hardware/DSP findings, and evidence limits
- docs/THERMAL_MEMORY_EXPERIMENT.md — capture protocol and evidence limits
- artifacts/empirical_acoustic/ — archived raw captured WAVs and SHA-256 manifest from live Windows 11 loopback
- tests/ — regression tests

## Next falsifiable physical experiments

Extend from single-host acoustic loopback (shared DAC/ADC clock domain) to an independent two-host speaker-to-microphone acoustic link with real crystal clock skew (CFO), verify `PilotChannelTracker` continuous phase tracking and refusal behavior under physical room occlusion/movement, and bind independent physical emitters to cryptographically authenticated identities before feeding `VirtualLayerAuthorityBridge`.

For Triplet, first capture two synchronized complex-valued channels with calibration and phase provenance. Preserve their raw amplitude, estimate a geodesic baseline, compute innovation on held-out windows, and compare controlled perturbations against the interpreter's drift envelopes. Only after that should a separate experiment attempt physical re-emission/refocusing. A simulator trace or successful software replay is not evidence of physical computation in a vibrating medium.

## Passive thermal capture and replay

See [`docs/THERMAL_MEMORY_EXPERIMENT.md`](docs/THERMAL_MEMORY_EXPERIMENT.md) for the experiment protocol, model equations and measurement limits.

R-CPU 0.4.0 adds a passive thermal-memory experiment path:

- `rcpu.thermal` captures host-reported thermal zones and interval-ending system-wide CPU busy fraction;
- JSONL captures have a SHA-256 integrity chain and are atomically written, then verified during replay;
- missing sensors and unavailable CPU counters remain explicit;
- `encode_thermal_windows` creates PSA frames only when the caller supplies an explicit absolute temperature error bound;
- a first-order thermal RC model is fitted on an early chronological segment and scored on a later held-out segment against a persistence baseline.

Run a passive capture on a Linux host:

    rcpu-thermal-capture thermal-session.jsonl --samples 180 --interval 1

Replay and evaluate one thermal zone (the uncertainty bound must come from an actual sensor specification or defensible calibration):

    rcpu-thermal-analyze thermal-session.jsonl --zone thermal_zone0 --uncertainty-c 0.5 --window-size 5

This experiment does not generate workloads or change fan, clock, power or firmware controls. CPU busy fraction is aggregate host utilization, not process-specific attribution. A hash chain detects accidental modification or truncation; it does not authenticate the machine or protect against an editor who recomputes the chain. A fitted RC model is exploratory evidence only. The model is not evidence of a general-purpose physical computer.
