# Triplet-0.1: reversible computation as a vibration interpreter

**Status:** software reference implementation and experiment contract  
**Module:** rcpu.triplet  
**Tests:** tests/test_triplet.py  
**Non-claims:** no cryptographic purpose, no demonstrated physical computation, no acoustic time-reversal implementation, and no hardware universality claim.

Triplet explores a language in which an instruction is a state transformation with a temporal address and an explicit physical error contract. The physical medium supplies a reference trajectory; measured deviations from that trajectory become candidate computational inputs.

The implementation has two software backends: a continuous quaternion interpreter with drift admission, and an exact finite binary-icosahedral interpreter. Neither claims that the medium itself has yet executed a quaternion instruction.

## 1. Machine configuration

The logical configuration is:

~~~text
C = (L, R, phase, program_counter, retained_history)
~~~

- L, R: unit-quaternion registers.
- phase: unwrapped oscillator phase, distinct from wall-clock time.
- program_counter: discrete instruction address.
- retained_history: instruction and phase snapshots needed to uncompute.

The wider physical machine also has an observed medium state and its uncertainty/provenance. Those physical records are not silently treated as exact logical registers.

## 2. Reversible instruction primitive

For a deterministic map F from a group G to itself:

~~~text
round(L, R, F) = (R, L * F(R))
inverse(L1, R1, F) = (R1 * inverse(F(L1)), L1)
~~~

No inverse of F is needed. F may be many-to-one or constant. The complete pair transition remains bijective because the original R is retained in the swapped register.

The return path must re-evaluate the same deterministic F with the same contextual inputs. A phase-dependent instruction therefore records its PhaseSnapshot. A changed phase, external state, random draw, or medium realization is a changed instruction unless that additional state is also retained.

This is a reversible embedding of an operation, not evidence that physical dissipation reverses. It also does not imply that the output of F can be recovered from F(R) alone.

## 3. Exact finite backend: binary icosahedral group

The finite backend constructs the 120 unit quaternions of the binary icosahedral group, represented by the vertices of the 600-cell. It uses exact coordinates in the quadratic integer ring:

~~~text
Z[phi], where phi = (1 + sqrt(5))/2 and phi^2 = phi + 1
~~~

Stored coordinates are twice the quaternion coordinates. Each coefficient is an integer pair (a,b) representing a + b*phi. This makes membership, multiplication, conjugation, inversion and the multiplication table exact; no floating-point normalization is used for group operations.

The implementation verifies at construction that:
- there are exactly 120 distinct coordinates;
- every coordinate has unit norm exactly;
- multiplication remains in the coordinate set.

TwoIElement.to_float() is an observation/convenience conversion only. Use TwoIElement.multiply(), inverse(), two_i_group() and two_i_multiplication_table() for exact operations.

This finite group is non-solvable: its quotient by the central subgroup {+1,-1} is A5, which is non-solvable. It is therefore a suitable group for Barrington-style branching programs, where an input-dependent ordered product over a fixed finite non-solvable group represents NC1 computations.

The repository now includes TwoIBranchProgram. Each serialized instruction reads one Boolean input coordinate and selects one of two exact 2I element indices. evaluate() multiplies the selected elements in program order; multiplication is non-commutative, so order is part of program meaning. The resulting group word is then available as a Feistel F:

~~~text
F_input(q) = group_word(input_bits)
round(L, R, F_input) = (R, L * group_word(input_bits))
~~~

F is deliberately constant with respect to R and therefore lossy as an individual map. The Feistel pair remains bijective. TwoIBranchProgram.execute_pair() records the selected input bits and exact group word; reverse_pair() verifies the program digest, recomputes that word from the retained bits, and uncomputes the pair exactly.

A minimal 2I branching program looks like:

~~~json
{
  "version": "triplet-0.1-2i",
  "instructions": [
    {"address": 0, "input_index": 0, "when_false_index": 2, "when_true_index": 7},
    {"address": 1, "input_index": 1, "when_false_index": 31, "when_true_index": 12}
  ]
}
~~~

Element indices refer to the deterministic ordering returned by two_i_group(). The JSON parser rejects unknown fields, duplicate keys, invalid group indices, duplicate addresses and unsupported versions. This is an exact branching-program evaluator, not a circuit-to-Barrington compiler: it does not yet synthesize a group program from an arbitrary Boolean circuit or establish an automatic NC1 compilation pipeline. It also does not provide unbounded storage or a complete general-purpose language.

TwoIInterpreter provides a separate phase-addressed exact Feistel instruction path. Its phase history is retained, and reverse() can restore the original phase clock as well as the two registers.

## 4. Continuous backend: S3 and SO(3)

Quaternion provides floating-point quaternion arithmetic, normalization, inverse, exponential/logarithmic rotation-vector conversion, and geodesic angular distance.

A unit quaternion represents an element of S3. Physical orientation is in SO(3), where q and -q denote the same orientation. The residual and angular-distance operations canonicalize this double-cover ambiguity.

For a rotation vector theta in R3, the exponential is:

~~~text
Exp_q(theta) = (cos(|theta|/2), sin(|theta|/2) * theta/|theta|)
~~~

The logarithm returns the shortest SO(3) rotation vector. At the 180-degree boundary the axis sign is canonicalized deterministically. angular_distance() intentionally identifies q and -q because they encode the same physical orientation.

The separate s3_distance() and s3_log_vector() preserve the spinor distinction: antipodal quaternions are pi apart on S3 even though their SO(3) orientation distance is zero. from_s3_tangent() is the corresponding S3 exponential map; from_rotation_vector() remains the SO(3)-angle convention with a half-angle quaternion exponential. Use the SO(3) metric for physical attitude residuals and the S3 metric when the sign/phase of a quaternion register is computationally meaningful.

## 5. Vibration as ground plus innovation

Given a previous orientation q[n-1], body-frame angular velocity omega[n], elapsed time dt, and observed orientation q[n]:

~~~text
predicted q[n] = q[n-1] * Exp_q(omega[n] * dt)
innovation q[n] = inverse(predicted q[n]) * observed q[n]
innovation vector = Log_SO3(innovation q[n])
~~~

The predicted orientation is the grounded continuation. The innovation is the measured deviation. derive_innovation() implements this operation and requires the caller to supply a calibrated absolute angular uncertainty bound. Floating-point precision is not substituted for sensor calibration.

The current function uses a body-frame **right increment** convention. Sensors using world-frame increments must transform their increment or choose a matching composition convention before calling it.

### PSA feature-frame bridge

derive_innovation_from_feature_frame() bridges a PSA FeatureFrame into this path. It requires calibrated angular-rate features in rad/s, validates channel freshness and missing-data policy, propagates per-axis rate uncertainty over the actual elapsed time, and retains frame digest, channel and timestamp provenance. Additional attitude uncertainty from the previous and observed orientations must be supplied by the caller.

The expected feature names are omega_x_rad_s, omega_y_rad_s and omega_z_rad_s. Callers can provide a different explicit three-name tuple. Because an IMU supplies SO(3) orientation rather than a signed spinor lift, derive_innovation() canonicalizes the local residual so q and -q encodings yield the same innovation. VibrationInnovation.uncertainty_bound_rad is an SO3 angle; s3_uncertainty_bound_rad exposes the half-angle bound for the canonical S3 lift. Direct IQ-to-quaternion ingestion remains able to preserve a signed S3 state.

## 6. Two complex channels

A quaternion has four real coordinates. The reference mapping is:

~~~text
q = (w, x, y, z)
first complex channel  = w + x*i
second complex channel = y + z*i
~~~

A unit quaternion satisfies:

~~~text
abs(first)^2 + abs(second)^2 = 1
~~~

This is a representation correspondence, not a claim that arbitrary physical modes will naturally satisfy the unit-energy constraint or implement quaternion multiplication. A capture path must preserve raw amplitude, calibration and provenance before any normalization step.

## 7. Phase-addressed instruction and uncomputation

PhaseClock stores an unwrapped phase. A PhaseSnapshot records:
- the discrete program counter;
- the integer phase epoch;
- the phase within the cycle.

A TripletInstruction maps its right register to another unit quaternion using both the register and recorded phase. A phase window can restrict when it is eligible. The continuous interpreter stores the phase snapshot for every executed round.

TwoIInstruction and TwoIInterpreter provide the corresponding exact finite-group path. Both interpreters reverse the trace in reverse instruction order and reuse each recorded phase. They do not ask the current oscillator what the old phase was.

The trace retains both initial and final unwrapped phase. Passing the matching clock to reverse() restores the complete register-and-phase configuration. If the caller omits the clock, reverse() restores the registers only; the trace still retains the phase needed for later restoration.

The interpreters are deterministic software references. TripletProgram adds a small straight-line JSON operator language with one guarded branch selector; loops, jumps, an allocator, unbounded memory and a scheduler for multiple physical channels remain future work.

## 8. Declarative Triplet language

TripletProgram is a versioned, deterministic JSON format for the continuous S3 interpreter. It compiles a closed set of built-in operators into the reference Feistel machine. Program files contain data, never Python callbacks or executable source.

The current built-in F operators are:

| Opcode | Operation |
|---|---|
| IDENTITY | Return the input quaternion unchanged |
| COLLAPSE | Return the identity quaternion, deliberately discarding the local input |
| CONSTANT | Return a declared unit quaternion |
| CONJUGATE | Return the quaternion conjugate |
| LEFT_MULTIPLY | Multiply a declared constant on the left |
| RIGHT_MULTIPLY | Multiply a declared constant on the right |
| PHASE_LEFT | Left-multiply a rotation about a declared axis, with angle gain times unwrapped phase |
| PHASE_RIGHT | Right-multiply the phase-addressed rotation |
| SCALAR_PHASE | Right-multiply a rotation whose angle is gain times the input quaternion's scalar coordinate |
| HEMISPHERE_SELECT | Select one of two constants according to the sign of the input scalar coordinate |

HEMISPHERE_SELECT is deliberately discontinuous at w=0 and requires an S3 DriftContract because it is sign-sensitive. Its branch_guard_abs_w defaults to the scalar-coordinate uncertainty implied by max_input_error_rad; for S3 geodesic uncertainty e, the exact worst-case scalar-coordinate shift is 2*sin(e/2). A caller may declare a larger guard, but not a smaller one. If the input falls inside that guard, execution returns DEFER without committing that round or advancing its phase clock. The guard is expressed in quaternion scalar-coordinate units, not radians.

A minimal program looks like:

~~~json
{
  "version": "triplet-0.1",
  "instructions": [
    {
      "address": 0,
      "opcode": "COLLAPSE",
      "phase_advance_rad": 0.25,
      "label": "lossy-but-reversible-round"
    },
    {
      "address": 1,
      "opcode": "PHASE_RIGHT",
      "axis": [0, 0, 1],
      "gain_rad": 0.04,
      "phase_advance_rad": 0.5,
      "label": "phase-addressed-rotation"
    }
  ]
}
~~~

The parser rejects unknown program and instruction fields, unknown opcodes, duplicate JSON keys, malformed quaternions, non-unit constants, unsupported versions, duplicate addresses, programs larger than 1 MB and programs with more than 4096 instructions. Serialization is canonical JSON; digest() returns SHA-256 over that canonical representation.

TripletProgram.execute() attaches the program digest to its ExecutionTrace. TripletProgram.reverse() checks that digest before uncomputing, preventing a trace from being accidentally replayed against a different program. The trace also retains phase snapshots so uncomputation restores the complete register-and-phase configuration.

This is a small straight-line operator language, not yet a complete programming language: no loops, jump instructions, unbounded allocator, external I/O opcodes or automatic memory management are implemented. The HEMISPHERE_SELECT operation is the only conditional selector in version 0.1. Branch boundaries are explicit execution-defer points rather than hidden threshold behavior.

## 9. Drift contract and return residual

Each continuous instruction has a DriftContract with a selected metric:

~~~text
error_next <= max_amplification * error_now + disturbance_bound
~~~

- max_amplification: declared maximum local error gain of the complete two-register Feistel map in the product-manifold metric, not merely F.
- disturbance_bound: additional disturbance allowance.
- max_input_error: maximum admitted input uncertainty.
- max_return_error: tolerated return error.
- rebase_threshold: local-rebase boundary.
- identity_tolerance: identity residual threshold.
- metric: SO3 treats q and -q as the same physical orientation; S3 treats them as distinct spinor/register states.

All angular bounds and local amplification estimates must use the same metric as the instruction's DriftContract. For physical IMU attitude, SO3 is the usual choice. For a computational register whose quaternion sign is meaningful, select S3.
For expected and received unit orientations:

~~~text
residual q = inverse(expected q) * received q
residual vector = Log_SO3(residual q) when metric=SO3
residual vector = Log_S3(residual q) when metric=S3
~~~

Both residual angle and direction are retained.

assess_return() reports:

| Status | Meaning |
|---|---|
| IDENTITY | measured residual is within identity tolerance |
| ACCEPT | residual and propagated error fit the instruction contract |
| REBASE | the local reference should be re-established |
| DEFER | quality or input uncertainty is insufficient |
| DIVERGE | residual exceeds the rebase envelope |

The error recurrence composes across instructions. Its parameters are declarations until calibrated. estimate_local_amplification() estimates the local gain of F alone. estimate_feistel_round_amplification() perturbs all six input tangent directions and measures the complete two-register round in the selected product-manifold metric; pass the same metric as the instruction contract. Both remain finite-difference estimates, not rigorous global Lipschitz bounds.

assess_pair_return() retains both register residuals and combines their angles with the product metric: sqrt(angle_L^2 + angle_R^2). This avoids accepting a round merely because each register residual looks small in isolation.

A reversible map may still be ill-conditioned. Reversibility guarantees exact algebraic reconstruction in the ideal model; it does not guarantee robustness to perturbations.

## 10. Logical return versus physical return

The software inverse recomputes the same deterministic map and applies the group inverse. Physical wavefield refocusing is a different experiment.

Reciprocity is not synonymous with exact time reversal. A real return path must account for:
- sensor and actuator noise;
- incomplete boundary capture;
- dissipation and dispersion;
- a changing or nonlinear medium;
- phase/address mismatch;
- unrecorded excitation or environmental state.

A measured physical residual is retained, not assumed to cancel. If an instruction depends on a fluctuating medium realization, that realization must be recorded as state or included in the disturbance bound before deterministic uncomputation can be claimed.

## 11. Software API

- TwoIElement, two_i_group(), two_i_multiplication_table(): exact finite backend.
- TwoIInstruction, TwoIInterpreter: phase-addressed exact finite execution.
- TwoIBranchProgram: serialized Boolean branching instructions, exact ordered 2I group products and lossy-Feistel embedding.
- Quaternion: continuous S3/SO(3) arithmetic, distinct spinor/orientation metrics, and two-complex-channel mapping.
- feistel_round(), feistel_inverse(): generic group-level reversible round.
- PhaseClock, PhaseSnapshot: retained temporal addressing.
- TripletInstruction, TripletInterpreter: callable reference execution and reverse trace.
- QuaternionOpcode, ProgramInstruction, TripletProgram: closed-opcode JSON language, canonical serialization and trace-bound replay.
- DriftContract, assess_return(), assess_pair_return(): error budgets and single-/two-register residual outcomes.
- BranchAmbiguityError: defer a discrete branch when the declared guard region is reached.
- derive_innovation(), derive_innovation_from_feature_frame(): grounded prediction versus measured vibration, including the PSA bridge.
- estimate_local_amplification(), estimate_feistel_round_amplification(): finite-difference F-only and complete-round sensitivity.

Run the regression suite and synthetic Triplet demonstration:

~~~bash
python -m unittest discover -s tests -v
python -m rcpu.triplet_demo
~~~

The console entry point `rcpu-triplet-demo` runs the same demonstration after package installation. The demo also reports the exact 2I branch program's group-word result and its Feistel round-trip.

## 12. Next falsifiable physical experiment

The first physical experiment should not claim computation. It should establish whether an observed two-channel signal can be represented repeatably as a bounded quaternion trajectory.

1. Capture two synchronized complex-baseband or equivalent complex-valued channels with calibrated timestamps.
2. Preserve raw amplitude, phase, sample clock, channel identity and calibration provenance.
3. Estimate a geodesic baseline from a training segment.
4. Compute innovation on a held-out segment.
5. Replay the same recorded segment through the software interpreter and verify deterministic output.
6. Apply controlled perturbations and compare measured residuals with the propagated drift envelope.
7. Only afterward attempt controlled physical re-emission/refocusing and measure whether the return path follows the expected trajectory.

A generated WAV, a simulator trace, or successful software replay is not evidence of physical computation in a vibrating medium.
