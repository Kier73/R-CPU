# R-CPU Theory, Signal Laws, and Triplet Algebra

This document preserves the architectural layers, baseband signal equations, pilot equalization model, Signal8 correspondence, PSA scalar contract, and Triplet reversible quaternion semantics migrated from the root README. See [PSA R-CPU Spec](PSA_RCPU_SPEC.md), [Triplet 0.1](TRIPLET_0_1.md), and [Structural Phase Evidence](STRUCTURAL_PHASE_EVIDENCE.md).

## Computational Boundary and Architecture

R-CPU explores a boundary where a physical medium supplies observations while a separate semantic and authority path decides whether those observations may change accepted computational state:

1. **Physical substrate:** emitters and a measured medium produce complex IQ observations.
2. **Signal interpretation:** pilot-based equalization and the refusal gate check observations against an explicit signal constellation and conservative uncertainty policy.
3. **Signal/state representation:** PSA and Signal8 preserve measured features, phase, provenance, and uncertainty.
4. **Experimental Triplet language:** continuous $S^3$ operations and an exact binary-icosahedral group ($2I$) backend provide reversible, phase-addressed instruction experiments.
5. **Semantic execution:** an admitted observation or derived representation is presented to a Virtual Layer or E-CPU computation as an input.
6. **Receiver authority:** accepted state changes, durable effects, signatures, quorum certificates, and recovery belong to receiver-owned authority systems.

## Implemented Signal Law (Tier 0)

For symbol tick $t$, the Tier 0 simulator evolves medium gain and phase state:

$$
\phi_{\text{med}}[t] = \phi_{\text{med}}[t-1] + \delta_\phi + \eta_\phi[t], \qquad
g_{\text{med}}[t] = g_{\text{med}}[t-1] \exp(\alpha_g + \eta_g[t])
$$

and computes:

$$
d_i[t] = g_{\text{med}}[t] e^{j \phi_{\text{med}}[t]} \cdot g_i e^{j \phi_i} x[i, t]
$$

$$
s[t] = \sum_i d_i[t] + \sum_i r_i e^{j \psi_i} d_i[t-1] + r_{\text{med}} e^{j \psi_{\text{med}}} s[t-1], \qquad
y[t] = s[t] + n[t]
$$

where $g$ and $\phi$ are direct-path gain and phase, $r$ and $\psi$ describe one-tick multipath echoes (persisting across silent ticks), and $n$ is complex Gaussian noise with per-axis standard deviation $\sigma$. Ticks advance once and contiguously; staged bursts cannot be skipped, and returned ticks cannot be mutated or re-observed.

For complex AWGN with per-axis $\sigma$, Tier 0 reports a Rayleigh-calibrated IQ uncertainty radius $\epsilon = k \sigma$ (default $k = 3.0$, covering $1 - \exp(-k^2 / 2) \approx 98.89\%$ of 2D noise realizations), collapsing to $0.0$ only when $\sigma = 0.0$.

### QPSK Constellation and Refusal Gate

Unit-energy QPSK symbols are:

$$
Q_0 = \frac{1 + j}{\sqrt{2}}, \quad
Q_1 = \frac{-1 + j}{\sqrt{2}}, \quad
Q_2 = \frac{-1 - j}{\sqrt{2}}, \quad
Q_3 = \frac{1 - j}{\sqrt{2}}.
$$

For exact signal quorum $q$, ideal constructive targets are $q Q_k$. The gate requires exactly $q$ distinct source labels, rejects the destructive null zone, and authorizes only when the complete closed uncertainty ball fits strictly inside one non-overlapping target disk:

$$
|y[t] - q Q_k| + \epsilon < r_{\text{accept}}.
$$

Fewer than $q$ distinct source labels yield `INSUFFICIENT_QUORUM`; more than $q$, destructive interference, or off-lattice samples yield `CONFLICT`.

- **Signal quorum:** a configured number of distinct source labels contributed to one measured composite. Source labels are claims in the envelope, not authenticated identities.
- **Authority quorum:** trusted, independently admitted authorities certify a state transition under persistent lineage.

## Pilot-Based Channel Estimation and Equalization

`rcpu.channel_est` estimates an unknown flat-fading complex channel from known pilot targets $x_k$ and measured observations $y_k$ ($M \ge 2$ pilots required by default so residual variance retains at least 2 real degrees of freedom):

$$
\hat{h} = \frac{\sum_k \overline{x_k} y_k}{\sum_k |x_k|^2}, \qquad
r_k = y_k - \hat{h} x_k, \qquad
\hat{\sigma} = \sqrt{\frac{\sum_k |r_k|^2}{2 (M - 1)}}.
$$

Equalizing $\hat{z} = y / \hat{h}$ propagates pre-equalization noise and channel-estimate uncertainty (plus optional per-tick drift margin) into a conservative post-equalization radius:

$$
\epsilon_{\text{eq}} = \frac{\epsilon_n + \epsilon_{h,\text{eff}} |\hat{z}|}{|\hat{h}| - \epsilon_{h,\text{eff}}}.
$$

When $\epsilon_{h,\text{eff}} \ge |\hat{h}|$, the channel is unidentifiable and equalization raises `ChannelEstimationError` (`strict=True`) or outputs an uncertainty radius forcing downstream refusal (`strict=False`). `PilotChannelTracker` maintains a sliding pilot window for drifting channels.

## Signal8 Correspondence

R-CPU maps its four QPSK phase positions to odd eighth-turn coordinates in Virtual Layer's Signal8 algebra:

| R-CPU symbol | Signal8 coordinate | Phase |
|---|---:|---:|
| `Q0` | 1 | 45 degrees |
| `Q1` | 3 | 135 degrees |
| `Q2` | 5 | 225 degrees |
| `Q3` | 7 | 315 degrees |

`rcpu.signal8` preserves measured phase without snapping to a constellation symbol and derives a conservative phase-error bound $\arcsin(\epsilon / |y|)$ when $\epsilon < |y|$ (or $\pi$ when $\epsilon \ge |y|$). When $\epsilon = 0$, the caller must supply `phase_error_bound` explicitly. `components.to_virtual_layer_value(SignalPhasorValue)` bridges to the Virtual Layer Signal8 backend, which remains the source of truth for observer reframing, phasor arithmetic, and three-valued branch semantics.

## PSA-0.1 Cross-Modal Feature Layer

`rcpu.psa` provides a modality-neutral scalar contract alongside complex-IQ observation: `ChannelDescriptor` (source identity, units, nominal rate, freshness, affine calibration provenance), `TimedScalarSample` and `FeatureFrame` (monotonic timestamps, explicit missing samples, coverage, uncertainty bounds), scalar level/slope/mean-square energy encoder, bounded recurrent `StateBlock` updates, and both floating-point and saturating signed Q16.16 reference arithmetic. Unknown uncertainty is never silently treated as zero; partial frames require explicit opt-in.

## Triplet-0.1 Reversible Quaternion Language

`rcpu.triplet` implements a software reference machine with:

- Exact binary icosahedral group $2I$ (120 unit quaternions in $\mathbb{Z}[\phi]$) and exact multiplication table.
- `TwoIBranchProgram` evaluator whose Boolean-selected non-commutative group word serves as a lossy Feistel round function $F$ while preserving exact pair reversal.
- Continuous unit-quaternion arithmetic with distinct $S^3$ spinor and $\mathrm{SO}(3)$ orientation metrics, canonical IMU innovations, and two-complex-channel representation.
- Phase snapshot retention for exact reverse uncomputation of registers and phase clock, versioned JSON `TripletProgram` with SHA-256 identity and closed built-in opcodes, guarded hemisphere selection, and metric-aware drift contracts.

Example minimal serialized program:

```json
{
  "version": "triplet-0.1",
  "instructions": [
    {"address": 0, "opcode": "COLLAPSE", "phase_advance_rad": 0.25},
    {"address": 1, "opcode": "PHASE_RIGHT", "axis": [0, 0, 1], "gain_rad": 0.04}
  ]
}
```

A software round-trip inverse does not demonstrate physical wavefield time reversal or computation in a vibrating medium.
