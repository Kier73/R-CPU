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

This finite group is useful as a discrete instruction alphabet. Its non-solvability makes it relevant to Barrington-style branching-program results, but this repository does not yet implement a compiler proving a program's NC1 representation, unbounded storage, or a complete general-purpose language.

TwoIInterpreter provides phase-addressed Feistel execution and exact reverse execution over this group. Its phase history is retained, and reverse() can restore the original phase clock as well as the two registers.

## 4. Continuous backend: S3 and SO(3)

Quaternion provides floating-point quaternion arithmetic, normalization, inverse, exponential/logarithmic rotation-vector conversion, and geodesic angular distance.

A unit quaternion represents an element of S3. Physical orientation is in SO(3), where q and -q denote the same orientation. The residual and angular-distance operations canonicalize this double-cover ambiguity.

For a rotation vector theta in R3, the exponential is:

~~~text
Exp_q(theta) = (cos(|theta|/2), sin(|theta|/2) * theta/|theta|)
~~~

The logarithm returns the shortest SO(3) rotation vector. At the 180-degree boundary the axis sign is canonicalized deterministically; applications requiring signed spinor phase must retain that information separately instead of quotienting by q ~ -q.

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

The expected feature names are omega_x_rad_s, omega_y_rad_s and omega_z_rad_s. Callers can provide a different explicit three-name tuple.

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

The interpreters are deterministic software references. They do not yet include branching bytecode, an allocator, an unbounded memory subsystem, or a scheduler for multiple physical channels.

## 8. Drift contract and return residual

Each continuous instruction has a DriftContract in radians:

~~~text
error_next <= max_amplification * error_now + disturbance_bound
~~~

- max_amplification: declared maximum local error gain of the complete two-register Feistel map in the product-manifold metric, not merely F.
- disturbance_bound: additional disturbance allowance.
- max_input_error: maximum admitted input uncertainty.
- max_return_error: tolerated return error.
- rebase_threshold: local-rebase boundary.
- identity_tolerance: identity residual threshold.

For expected and received unit orientations:

~~~text
residual q = inverse(expected q) * received q
residual vector = Log_SO3(residual q)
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

The error recurrence composes across instructions. Its parameters are declarations until calibrated. estimate_local_amplification() estimates the local gain of F alone. estimate_feistel_round_amplification() perturbs all six input tangent directions and measures the complete two-register round in the product-manifold metric; it remains a finite-difference estimate, not a rigorous global Lipschitz bound.

assess_pair_return() retains both register residuals and combines their angles with the product metric: sqrt(angle_L^2 + angle_R^2). This avoids accepting a round merely because each register residual looks small in isolation.

A reversible map may still be ill-conditioned. Reversibility guarantees exact algebraic reconstruction in the ideal model; it does not guarantee robustness to perturbations.

## 9. Logical return versus physical return

The software inverse recomputes the same deterministic map and applies the group inverse. Physical wavefield refocusing is a different experiment.

Reciprocity is not synonymous with exact time reversal. A real return path must account for:
- sensor and actuator noise;
- incomplete boundary capture;
- dissipation and dispersion;
- a changing or nonlinear medium;
- phase/address mismatch;
- unrecorded excitation or environmental state.

A measured physical residual is retained, not assumed to cancel. If an instruction depends on a fluctuating medium realization, that realization must be recorded as state or included in the disturbance bound before deterministic uncomputation can be claimed.

## 10. Software API

- TwoIElement, two_i_group(), two_i_multiplication_table(): exact finite backend.
- TwoIInstruction, TwoIInterpreter: phase-addressed exact finite execution.
- Quaternion: continuous S3/SO(3) arithmetic and two-complex-channel mapping.
- feistel_round(), feistel_inverse(): generic group-level reversible round.
- PhaseClock, PhaseSnapshot: retained temporal addressing.
- TripletInstruction, TripletInterpreter: phase-addressed execution and reverse trace.
- DriftContract, assess_return(), assess_pair_return(): error budgets and single-/two-register residual outcomes.
- derive_innovation(), derive_innovation_from_feature_frame(): grounded prediction versus measured vibration, including the PSA bridge.
- estimate_local_amplification(), estimate_feistel_round_amplification(): finite-difference F-only and complete-round sensitivity.

Run the regression suite:

~~~bash
python -m unittest discover -s tests -v
~~~

## 11. Next falsifiable physical experiment

The first physical experiment should not claim computation. It should establish whether an observed two-channel signal can be represented repeatably as a bounded quaternion trajectory.

1. Capture two synchronized complex-baseband or equivalent complex-valued channels with calibrated timestamps.
2. Preserve raw amplitude, phase, sample clock, channel identity and calibration provenance.
3. Estimate a geodesic baseline from a training segment.
4. Compute innovation on a held-out segment.
5. Replay the same recorded segment through the software interpreter and verify deterministic output.
6. Apply controlled perturbations and compare measured residuals with the propagated drift envelope.
7. Only afterward attempt controlled physical re-emission/refocusing and measure whether the return path follows the expected trajectory.

A generated WAV, a simulator trace, or successful software replay is not evidence of physical computation in a vibrating medium.
