# R-CPU (`rcpu`)

R-CPU implements a deterministic complex-baseband IQ simulator, pilot channel equalizer, Rayleigh-Belnap refusal gate, acoustic QPSK receive pipeline, and exact $2I$ reversible Triplet quaternion interpreter in Python. The library converts raw complex or scalar physical observations into uncertainty-bounded decisions and Virtual Layer authority receipts.

Part of the Virtual Layer (VL-E) stack. Sits between physical or simulated signal media and `VL-K-main`, `The Virtual Layer`, and `E-CPU-main`.

## Quick Start

Requires Python 3.10 or newer with zero mandatory runtime dependencies (`sounddevice` and `numpy` are optional for live audio loopback).

```sh
python -m pytest -q
python -m rcpu.demo
python -m rcpu.triplet_demo
```

Expected live results (computed fresh, zero cached fixtures):

- `python -m pytest -q`: `159 passed, 41 subtests passed`, exit code `0`.
- `python -m rcpu.demo`: JSON calibration and three tick outcomes (`applied` for `Q0`, `evidence_refused` for `destructive_interference_null_zone` and `guard_band_off_lattice_refusal`), exit code `0`.
- `python -m rcpu.triplet_demo`: JSON output with `"execution_status": "ACCEPT"`, `"return_status": "IDENTITY"`, `"two_i_feistel_round_trip_exact": true`, and `"physical_computation_claimed": false`, exit code `0`.

## Contracts and Invariants

- **Determinism:** Tier 0 IQ ticks advance once and contiguously. `TwoIBranchProgram`, `TripletProgram`, and capability manifests use canonical JSON with SHA-256 digests.
- **Numeric policy:** Capability contracts (`rcpu.reversible-triplet-compiler` and `rcpu.rayleigh-belnap-gate`) enforce zero-float integer `*_ppm` and millidecibel wire parameters. PSA provides saturating signed Q16.16 reference arithmetic alongside explicit uncertainty propagation in IQ and quaternion simulators.
- **Failure mode:** Every gate fails closed. Uncertainty balls intersecting the null zone or acceptance boundary refuse admission. Unidentifiable pilot channels raise an error or force refusal, and ambiguous Triplet branches defer without mutating state.
- **Data boundary:** Source labels in observation envelopes are unauthenticated claims. Durable replay protection and authority quorums belong to `VirtualLayerAuthorityBridge` and receiver-owned ledgers. Software tests do not claim physical RF or vibrational computation.

## Codebase Map

- `rcpu/`: core modules for IQ simulation (`sim_iq.py`), pilot equalization (`channel_est.py`), QAM refusal gate (`qam_gate.py`), Signal8 bridge (`signal8.py`), acoustic QPSK (`acoustic.py`, `acoustic_experiment.py`), M17 FEC (`m17_fec.py`), PSA (`psa.py`), Triplet $2I$/$S^3$ interpreter (`triplet.py`), thermal baseline (`thermal.py`), Tier 4 authority bridge (`vl_bridge.py`), and capability entrypoints (`capability_entrypoints.py`).
- `capabilities/`: SHA-256-sealed `rcpu.reversible-triplet-compiler.capability.json` and `rcpu.rayleigh-belnap-gate.capability.json`.
- `artifacts/empirical_acoustic/`: archived empirical loopback WAV captures and SHA-256 manifest.
- `tests/`: regression, acoustic, FEC, Triplet, thermal, authority-bridge, and capability manifest tests.
- `docs/`: theory, specs, experiment protocols, and status records.

## Component Status

| Component | Status | Verification |
|---|---|---|
| Tier 0 IQ simulator, pilot equalizer, and QAM refusal gate | Verified | `python -m pytest -q` (159 passed, 41 subtests) and `python -m rcpu.demo` |
| Triplet $2I$ / $S^3$ reversible interpreter and compiler capability | Verified | `python -m pytest -q` and `python -m rcpu.triplet_demo` |
| Tier 1 offline acoustic QPSK, M17 Golay/RRC FEC, and thermal replay | Verified | `python -m pytest -q` (offline WAV and synthetic replay; live loopback archived separately) |
| Tier 4 Virtual Layer authority and E-CPU observation bridge | Verified | `python -m pytest -q` via injected `VirtualLayerAuthorityBridge` contracts |
| Tier 2 and Tier 3 multi-host physical emitter experiments | Proposed | Not yet verified on independent multi-host hardware; see [docs/STATUS.md](docs/STATUS.md) |

## Documentation

- [docs/THEORY.md](docs/THEORY.md): signal laws, Rayleigh calibration, pilot equalization equations, Signal8 table, PSA contract, and Triplet algebra.
- [docs/STATUS.md](docs/STATUS.md): Tier 0 to Tier 4 matrix, acoustic and thermal protocols, module catalog, and next physical experiments.
- [docs/PSA_RCPU_SPEC.md](docs/PSA_RCPU_SPEC.md): PSA scalar feature and state specification.
- [docs/TRIPLET_0_1.md](docs/TRIPLET_0_1.md): Triplet-0.1 language and physical experiment contract.
- [docs/ACOUSTIC_LOOPBACK_EXPERIMENT.md](docs/ACOUSTIC_LOOPBACK_EXPERIMENT.md): empirical speaker-to-microphone loopback protocol and limits.
- [docs/THERMAL_MEMORY_EXPERIMENT.md](docs/THERMAL_MEMORY_EXPERIMENT.md): passive thermal capture protocol and limits.
