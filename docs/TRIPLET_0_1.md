# Triplet-0.1: reversible computation as a vibration interpreter

**Status:** software reference implementation and experiment contract  
**Module:** `rcpu.triplet`  
**Tests:** `tests/test_triplet.py`  
**Non-claims:** no cryptographic purpose, no demonstrated physical computation, no acoustic time-reversal implementation, and no hardware universality claim.

Triplet explores a language in which an instruction is a state transformation with a temporal address and an explicit physical error contract. The physical medium supplies a reference trajectory; measured deviations from that trajectory become candidate computational inputs.

The current implementation is a software interpreter and mathematical test bed. It does not claim that the medium itself has yet executed a quaternion instruction.

## 1. Machine configuration

The logical configuration is:

```
C = (L, R, phase, program_counter, retained_history)
```

- `L`, `R`: unit-quaternion registers.
- `phase`: unwrapped oscillator phase, distinct from wall-clock time.
- `program_counter`: discrete instruction address.
- `retained_history`: instruction and phase snapshots needed to uncompute.

The wider physical machine also has an observed medium state and its uncertainty/provenance. Those physical records are not silently treated as exact logical registers.

## 2. Reversible instruction primitive

For a deterministic map `F: G -> G` on a group of unit quaternions:

```
round(L, R, F) = (R, L * F(R))
inverse(L1, R1, F) = (R1 * inverse(F(L1)), L1)
```

No inverse of `F` is needed. `F` may be many-to-one or constant. The complete pair transition remains bijective because the original `R` is retained in the swapped register.

The return path must re-evaluate the same deterministic `F` with the same contextual inputs. A phase-dependent instruction therefore records its `PhaseSnapshot`. A changed phase, external state, random draw, or medium realization is a changed instruction unless that additional state is also retained.

This is a reversible embedding of an operation, not evidence that physical dissipation reverses. It also does not imply that the output of `F` can be recovered from `F(R)` alone.

## 3. Exact finite backend: binary icosahedral group

The finite backend constructs the 120 unit quaternions of the binary icosahedral group (the vertices of the 600-cell). It uses exact coordinates in:

[
mathbb Z[phi],qquad phi=(1+sqrt5)/2,qquad phi^2=phi+1.
]

Stored coordinates are twice the quaternion coordinates. Each coefficient is an integer pair `(a,b)` representing `a + b*phi`. This makes membership, multiplication, conjugation, inversion and the multiplication table exact; no floating-point normalization is used for group operations.

The implementation verifies at construction that:
- there are exactly 120 distinct coordinates;
- every coordinate has unit norm exactly;
- multiplication remains in the coordinate set.

`TwoIElement.to_float()` is an observation/convenience conversion only. Use `TwoIElement.multiply()`, `inverse()`, `two_i_group()` and `two_i_multiplication_table()` for exact operations.

This finite group is useful as a discrete instruction alphabet. Its non-solvability makes it relevant to Barrington-style branching-program results, but this repository does not yet implement a compiler proving a program's NC¹ representation, unbounded storage, or a complete general-purpose language.

The exact 2I backend is deliberately distinct from the continuous floating-point backend.

## 4. Continuous backend: S3 and SO(3)

`Quaternion` provides finite floating-point quaternion arithmetic, normalization, inverse, exponential/logarithmic rotation-vector conversion, and a geodesic angular distance.

A unit quaternion represents an element of S³. Physical orientation is in SO(3), where `q` and `-q` denote the same orientation. The residual and angular-distance operations canonicalize this double-cover ambiguity.

For rotation vector (	hetainmathbb R^3):

[
operatorname{Exp}_q(	heta)=
left(cosrac{|	heta|}{2},
rac{	heta}{|	heta|}sinrac{|	heta|}{2}ight).
]

The logarithm returns the shortest SO(3) rotation vector. At the 180-degree boundary the axis sign is canonicalized deterministically; applications requiring signed spinor phase must retain that information separately instead of quotienting by `q ~ -q`.

## 5. Vibration as ground plus innovation

Given a previous orientation (q_{n-1}), body-frame angular velocity (omega_n), elapsed time (Delta t), and observed orientation (q_n):

[
hat q_n=q_{n-1}operatorname{Exp}_q(omega_nDelta t)
]

[
delta_n=operatorname{Log}_{SO(3)}(hat q_n^{-1}q_n).
]

The predicted orientation is the grounded continuation. The innovation is the measured deviation. `derive_innovation()` implements this operation and requires the caller to supply a calibrated absolute angular uncertainty bound. Floating-point precision is not substituted for sensor calibration.

The current function uses a body-frame **right increment** convention. Sensors using world-frame increments must transform their increment or choose a matching composition convention before calling it.

### Two complex channels

A quaternion has four real coordinates. The reference mapping:

[
q=(w,x,y,z)longleftrightarrow (w+xi, y+zi)
]

places those coordinates in two complex channels. A unit quaternion satisfies:

[
|z_1|^2+|z_2|^2=1.
]

This is a representation correspondence, not a claim that arbitrary physical modes will naturally satisfy the unit-energy constraint or implement quaternion multiplication. A capture path must preserve amplitude, calibration and provenance before any normalization step.

## 6. Phase-addressed instruction and uncomputation

`PhaseClock` stores an unwrapped phase. A `PhaseSnapshot` records:
- the discrete program counter;
- the integer phase epoch;
- the phase within the cycle.

A `TripletInstruction` maps its right register to another unit quaternion using both the register and recorded phase. A phase window can restrict when it is eligible. The interpreter stores the phase snapshot for every executed round.

The interpreter reverses the trace in reverse instruction order and reuses each recorded phase. It does not ask the current oscillator what the old phase was. This is the key history requirement for reversible phase-addressed execution.

The interpreter is a deterministic software reference. It does not yet include branching bytecode, an allocator, an unbounded memory subsystem, or a scheduler for multiple physical channels.

## 7. Drift contract and return residual

Each instruction has a `DriftContract` in radians:

[
e_{i+1}leq kappa_i e_i+eta_i
]

- (kappa_i): declared maximum amplification.
- (eta_i): additional disturbance allowance.
- `max_input_error_rad`: maximum admitted input uncertainty.
- `max_return_error_rad`: tolerated return error.
- `rebase_threshold_rad`: hard local-rebase boundary.
- `identity_tolerance_rad`: identity residual threshold.

For expected and received unit orientations:

[
r=q_{m expected}^{-1}q_{m received}
]

and the SO(3) residual is its shortest rotation vector. Both angle and direction are retained.

`assess_return()` reports:

| Status | Meaning |
|---|---|
| `IDENTITY` | measured residual is within identity tolerance |
| `ACCEPT` | residual and propagated error fit the instruction contract |
| `REBASE` | the local reference should be re-established |
| `DEFER` | quality or input uncertainty is insufficient |
| `DIVERGE` | residual exceeds the rebase envelope |

The error recurrence composes across instructions. Its parameters are declarations until calibrated. `estimate_local_amplification()` provides a finite-difference local estimate along three tangent directions; it is not a rigorous global Lipschitz bound.

A reversible map may still be ill-conditioned. Reversibility guarantees exact algebraic reconstruction in the ideal model; it does not guarantee robustness to perturbations.

## 8. Logical return versus physical return

The software inverse recomputes the same deterministic map and applies the group inverse. Physical wavefield refocusing is a different experiment.

Reciprocity is not synonymous with exact time reversal. A real return path must account for:
- sensor and actuator noise;
- incomplete boundary capture;
- dissipation and dispersion;
- a changing or nonlinear medium;
- phase/address mismatch;
- unrecorded excitation or environmental state.

A measured physical residual is retained, not assumed to cancel. If an instruction depends on a fluctuating medium realization, that realization must be recorded as state or included in the disturbance bound before deterministic uncomputation can be claimed.

## 9. Software API

Key entry points:

- `TwoIElement`, `two_i_group()`, `two_i_multiplication_table()`: exact finite backend.
- `Quaternion`: continuous S³/SO(3) arithmetic and two-IQ-channel mapping.
- `feistel_round()`, `feistel_inverse()`: generic group-level reversible round.
- `PhaseClock`, `PhaseSnapshot`: retained temporal addressing.
- `TripletInstruction`, `TripletInterpreter`: phase-addressed execution and reverse trace.
- `DriftContract`, `assess_return()`: error budgets and residual outcomes.
- `derive_innovation()`: grounded prediction versus measured vibration.
- `estimate_local_amplification()`: finite-difference instruction sensitivity.

Run the regression suite:

```bash
python -m unittest discover -s tests -v
```

## 10. Next falsifiable physical experiment

The first physical experiment should not claim computation. It should establish whether an observed two-channel signal can be represented repeatably as a bounded quaternion trajectory.

1. Capture two synchronized complex-baseband or equivalent complex-valued channels with calibrated timestamps.
2. Preserve raw amplitude, phase, sample clock, channel identity and calibration provenance.
3. Estimate a geodesic baseline from a training segment.
4. Compute innovation on a held-out segment.
5. Replay the same recorded segment through the software interpreter and verify deterministic output.
6. Apply controlled perturbations and compare measured residuals with the propagated drift envelope.
7. Only afterward attempt controlled physical re-emission/refocusing and measure whether the return path follows the expected trajectory.

A generated WAV, a simulator trace, or successful software replay is not evidence of physical computation in a vibrating medium.
