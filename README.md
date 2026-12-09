# R-CPU

**Real-Substrate Localhost Virtual Machine** — a physical-signal substrate whose observations can be interpreted by the Virtual Layer and admitted by E-CPU authority.

R-CPU explores a different computational boundary from a conventional instruction processor:

> A physical medium supplies observations; a separate semantic and authority path decides whether those observations may change accepted computational state.

The repository contains a Tier 0 complex-baseband simulator, an evidence-refusal gate, an in-memory lineage coordinator, a thin Signal8 representation bridge, Tier 1 host-probe / acoustic-wave-generation utilities, PSA bounded feature/state operators, and a Triplet reversible-quaternion software reference with regression tests.

## Architecture

1. **Physical substrate:** emitters and a measured medium produce complex IQ observations.
2. **Signal interpretation:** the observation is checked against an explicit signal constellation and refusal policy.
3. **Signal/state representation:** PSA and Signal8 preserve measured features, phase, provenance and uncertainty.
4. **Experimental Triplet language:** continuous S³ operations and an exact binary-icosahedral group backend provide reversible, phase-addressed instruction experiments.
5. **Semantic execution:** an admitted observation or derived representation can be presented to a Virtual Layer / E-CPU computation as an input.
6. **Receiver authority:** accepted state changes, durable effects, signatures, quorum certificates and recovery belong to the existing receiver-owned authority systems.

R-CPU does not duplicate receiver authority, durable consensus, or the Hypervisor. Triplet is an experimental reversible operator language and reference interpreter; it is not yet a physical computer or a complete general-purpose ISA.

## Implemented signal law

For symbol tick t, the Tier 0 simulator computes

    y[t] = sum_i (g_i exp(j phi_i) x[i,t] + r_i exp(j psi_i) y[i,t-1]) + n[t]

where g and phi are direct-path gain and phase, r and psi describe an optional one-tick echo, and n is complex Gaussian noise. The simulator advances ticks once and contiguously after its initial tick; staged bursts cannot be skipped, and a returned tick cannot be changed or re-observed.

The observation envelope also carries an optional non-negative IQ uncertainty radius epsilon. This is a calibrated Euclidean error bound supplied by a real driver; the Tier 0 simulator defaults to zero measurement uncertainty because its noisy sample is the exact output of the software model.

The unit-energy QPSK symbols are

    Q0 = (1 + j) / sqrt(2)
    Q1 = (-1 + j) / sqrt(2)
    Q2 = (-1 - j) / sqrt(2)
    Q3 = (1 - j) / sqrt(2)

For configured exact quorum q, ideal constructive targets are q Qk. The gate requires exactly q distinct source labels, rejects the destructive null zone, and authorizes only samples strictly inside one non-overlapping target disk:

    |y[t] - q Qk| + epsilon < acceptance_radius

Fewer than q distinct source labels yield INSUFFICIENT_QUORUM; more than q, destructive interference, and off-lattice samples yield CONFLICT. Source labels are claims inside the observation envelope, not authenticated identities. A real receiver must bind physical sources to independently trusted identities before treating them as a security quorum.

## Signal8 correspondence

R-CPU's four QPSK phase positions are the odd eighth-turn coordinates in the Virtual Layer's Signal8 algebra:

| R-CPU symbol | Signal8 coordinate | Phase |
|---|---:|---:|
| Q0 | 1 | 45 degrees |
| Q1 | 3 | 135 degrees |
| Q2 | 5 | 225 degrees |
| Q3 | 7 | 315 degrees |

The rcpu.signal8 module contains only this mapping and an observation adapter. It does not duplicate Signal8 arithmetic or observer reframing. The signal8_components function preserves measured phase without snapping it to a constellation symbol and keeps amplitude / observation provenance separately. A calibrated phase_error_bound must be supplied by the caller. The components can construct the Virtual Layer's existing SignalPhasorValue when its class is supplied:

    components.to_virtual_layer_value(SignalPhasorValue)

The Signal8 backend remains the source of truth for observer reframing, phasor arithmetic and three-valued branch semantics. The adapter derives a conservative phase-error bound asin(epsilon / |y|) when the uncertainty disk excludes the origin; an explicitly supplied calibration bound must be at least this large. A disk that reaches the origin has no useful bounded phase and yields a pi-radian bound.

## State transition and limits

RCPUCoordinator provides a process-local example of evidence-gated state mutation. It uses a lock, optional predecessor / generation checks, and an in-memory observation-digest replay cache. A refused observation leaves registers, generation and high-water digest unchanged. The QAM gate admits only when the complete closed uncertainty ball is strictly contained in one acceptance disk; uncertainty intersecting the destructive null zone or a target boundary is refused.

The cache is lost on restart and is not durable replay protection. The coordinator does not authenticate source labels or persist effects. Production integration must use the existing Virtual Layer receiver-owned authority, write-ahead effect ledger, compare-and-swap state and quorum / continuity contracts. Signal agreement and authority quorum are different concepts:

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
| 0 | Implemented | Deterministic software IQ simulation, refusal-gated state demo, PSA scalar reference and Triplet software reference |
| 1 | Partial utilities | Passive thermal/CPU capture, replay and RC baseline; thermal/RAPL probes and QPSK WAV generation; no microphone capture / decoder |
| 2 | Proposed | Independently controlled physical emitters and receivers |
| 3 | Proposed | Calibrated heterogeneous physical domains |
| 4 | Proposed | Receiver-authorized E-CPU / Virtual Layer integration |

No physical acoustic or RF computation, hardware attestation, distributed consensus, or performance advantage is claimed by the current Tier 0 implementation.

## Install and run

Python 3.10 or newer; no runtime dependencies.

    python -m pip install -e .
    python -m rcpu.demo
    python -m rcpu.triplet_demo
    python -m unittest discover -s tests -v

The Tier 0 demo exercises constructive agreement, destructive cancellation and off-lattice refusal. The Triplet demo uses synthetic IMU-style data to derive an innovation, execute a serialized phase-addressed program containing a lossy instruction, and uncompute the register pair and phase clock. It also evaluates an exact Boolean branching word in 2I and uses it as a lossy Feistel transform. It is a software experiment, not a physical vibration-computation claim. The Triplet-specific test module exercises exact group closure, 2I branch-product order, lossy Feistel reversal, finite and continuous phase-address replay, JSON program validation, innovation provenance and drift classification.

## Repository layout

- rcpu/address_space.py — domain registry and observation envelope
- rcpu/sim_iq.py — deterministic IQ channel simulator
- rcpu/qam_gate.py — exact-count quorum and refusal gate
- rcpu/signal8.py — Virtual Layer Signal8 representation bridge
- rcpu/coordinator.py — in-memory evidence-gated state transition
- rcpu/psa.py — bounded feature/state contracts and reference operators
- rcpu/triplet.py — exact 2I backend, continuous quaternions and reversible interpreter
- rcpu/tier1_probe.py — host probes and acoustic WAV generator
- rcpu/thermal.py — passive thermal capture, integrity-checked replay and RC baseline
- docs/PSA_RCPU_SPEC.md — PSA equations and data contract
- docs/TRIPLET_0_1.md — Triplet language and experiment contract
- docs/THERMAL_MEMORY_EXPERIMENT.md — capture protocol and evidence limits
- tests/ — regression tests

## Next falsifiable physical experiments

For the existing QPSK path, implement real capture for one declared physical medium. Independently transmit a known QPSK sequence, capture raw samples, estimate carrier / phase / amplitude and a conservative phase-error bound, and refuse any observation whose uncertainty region crosses a decision boundary. The capture driver must report its physical interface and calibration provenance; a generated WAV file alone is not evidence of loopback reception.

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
