# PSA-0.1: Physical Signal Algebra for R-CPU

**Status:** reference specification and prototype contract  
**Scope:** scalar channel descriptors, timestamped scalar windows, bounded feature frames, deterministic state updates, and Q16.16 reference arithmetic.  
**Non-goals:** a second ISA, a replacement QPSK decoder, physical hardware capture, durable consensus, identity authentication, or receiver authority.

## 1. Architectural placement

PSA is a modality-neutral feature and state layer alongside R-CPU's existing complex-IQ path. It does not replace `PhysicalObservation`, `QAMRefusalGate`, the Signal8 adapter, or the Virtual Layer / E-CPU authority services.

The intended path is:

```text
physical process
  -> sensor / host telemetry
  -> modality-specific observation
  -> PSA ChannelDescriptor + FeatureFrame
  -> bounded PSA state operators
  -> existing Virtual Layer representation / receiver authority
```

The IQ/QPSK route remains:

```text
complex IQ observation -> QAMRefusalGate -> Signal8 bridge -> receiver-owned authority
```

A scalar temperature, timing or power measurement must not be forged into complex IQ merely to reuse the QPSK gate. The two observation families may share provenance and state-transition principles without sharing physical units or decoders.

## 2. Channel descriptor

`ChannelDescriptor` identifies the source and measurement contract for one scalar channel:

- `channel_id`: unsigned 16-bit local channel identifier;
- `source_kind`: sensor or telemetry source family;
- `unit`: physical or declared measurement unit;
- `nominal_rate_hz`: nominal observation cadence, not a promise of exact sampling;
- `max_age_ns`: maximum permitted age for a frame;
- `calibration_id`: human-readable calibration provenance identifier;
- `scale`, `offset`: affine conversion `calibrated = raw * scale + offset`;
- `latency_ns`: declared acquisition/interface latency;
- `minimum`, `maximum`: optional calibrated range.

The descriptor digest is stable over its canonical field representation. `calibration_id` is provenance metadata, not hardware attestation.

A scalar sample is represented by `TimedScalarSample(timestamp_ns, value, uncertainty)`. `value=None` means missing. Missing data is never silently substituted with zero. For a valid sample, `uncertainty` must be explicitly supplied as a finite, non-negative absolute error bound. An omitted bound means *unknown*, not zero, and the encoder refuses to process that sample.

## 3. Feature frame

PSA-0.1's reference scalar encoder emits three features:

\[
 f_k = \begin{bmatrix} \ell_k & \dot\ell_k & E_k \end{bmatrix}^{T}
\]

where:

- `level` is the latest valid calibrated sample;
- `slope_per_second` is the first-to-last valid change divided by actual elapsed seconds;
- `mean_square_energy` is the mean of squared valid calibrated samples in the window.

For calibrated sample values \(x_i\) with absolute error radii \(\epsilon_i\), the frame carries conservative bounds:

\[
\epsilon_{level}=\epsilon_{last}
\]

\[
\epsilon_{slope}=\frac{\epsilon_{first}+\epsilon_{last}}{t_{last}-t_{first}}
\]

(with time in seconds), and

\[
\epsilon_E=\frac{1}{N}\sum_i(2|x_i|\epsilon_i+\epsilon_i^2).
\]

These bounds follow from interval arithmetic and the triangle inequality. They do not include unknown calibration drift or unmodelled sensor error; those must be reflected in the supplied sample bounds or separately documented. In particular, a host thermal sysfs value is not treated as exact: the caller must establish and supply an appropriate measurement-error bound before using it for a PSA state update.

`FeatureFrame.confidence` is defined narrowly as sample coverage (`valid samples / supplied samples`). It is not a probability of correctness. `MISSING_SAMPLES` explicitly marks partial windows. A state transition rejects a partial frame unless the caller opts in with `allow_partial=True`.

Each frame carries a `source_digest` binding it to the descriptor and exact input sample sequence. It does not authenticate the physical sensor.

## 4. Freshness and multi-rate time

Every sample retains its own monotonic timestamp. Scalar-window slope uses actual first/last timestamps, not the nominal rate. `validate_frame_freshness` rejects a frame from the future, a mismatched channel, or a frame older than `max_age_ns`.

Different channels retain independent timestamps and nominal rates. This specification does not align or resample them automatically. A future scheduler may merge their feature frames by timestamp, but must preserve each source timestamp and missing interval.

## 5. State transition

A state block contains bounded values, absolute uncertainty bounds and non-negative component-wise decay rates. For state component \(i\), feature frame \(f\), input matrix \(B\), and sparse recurrent edges \(W\), the nominal update is:

\[
 h_i^+ = \operatorname{clip}_{[m_i,M_i]}\left(e^{-\gamma_i\Delta t}h_i + \sum_j B_{ij}f_j + \sum_{e:target(e)=i}w_eh_{source(e)}\right).
\]

Elapsed time is computed from the feature-frame timestamp and prior state timestamp. Out-of-order frames are rejected. A zero elapsed interval is permitted for same-timestamp updates from distinct events.

The conservative uncertainty update is:

\[
 \epsilon_i^+ = e^{-\gamma_i\Delta t}\epsilon_i
 + \sum_j |B_{ij}|\epsilon_{f_j}
 + \sum_{e:target(e)=i}|w_e|\epsilon_{source(e)}.
\]

Clamping the nominal state does not silently shrink its uncertainty. This may overestimate uncertainty near a saturation boundary, but it remains conservative without additional interval analysis.

The transition is a reference mathematical operation, not an authorization decision. It must not directly commit durable effects or bypass Virtual Layer / E-CPU receiver authority.

## 6. Deterministic scalar operators

The reference layer exposes:

- `diff(a, b) = a - b`;
- `energy(x) = sum(x_i^2)` (no implicit square root or normalization);
- `leak(h, u, lambda) = lambda*h + (1-lambda)*u`, with `lambda` in [0,1];
- `mac(a,b,c) = ab+c`;
- `dot(a,b) = sum(a_i*b_i)`.

Windowing, normalization, frequency filtering, phase features, correlation and more complex encoders are intentionally outside this first scalar reference.

## 7. Q16.16 reference arithmetic

Q16.16 uses signed 32-bit raw integers with scale \(2^{16}\), representing [-32768, 32767.99998474121]. Conversion rounds to nearest with ties to even and rejects unrepresentable inputs. Arithmetic operations saturate to the signed 32-bit range. Multiplication rescales by \(2^{16}\) with integer round-to-nearest/ties-to-even. Dot products accumulate full raw products and round once at the end.

This defines deterministic reference semantics. It does not yet specify a bytecode ABI, instruction encoding, SIMD layout, or hardware implementation.

## 8. Acceptance tests

PSA-0.1 must demonstrate:

1. Descriptor and sample validation, including finite values, explicit non-negative uncertainty bounds and calibrated range; unknown uncertainty is not silently treated as zero.
2. Missing values remain missing and lower sample coverage; at least two valid points are required for slope.
3. Feature uncertainty bounds are no smaller than the induced input uncertainty.
4. Stale, future, mismatched-channel and out-of-order frames are rejected.
5. A partial frame cannot update state without explicit opt-in.
6. State remains within declared bounds and uncertainty propagates conservatively through input and sparse recurrent edges.
7. Q16.16 arithmetic has defined conversion, rounding, saturation and overflow behaviour.
8. All existing R-CPU IQ, QAM refusal, Signal8 and coordinator regressions remain unchanged.

A physical channel is not considered validated by passing synthetic tests. Actual telemetry/capture requires calibration provenance, repeated trials, replayable logs, and comparison against a suitable baseline.

## 9. Next extensions

Only after this contract is exercised should the project add configurable low/high-pass filters, multi-band energy, phasors, selected-lag correlation, asynchronous queue scheduling and more advanced recurrent topologies. The first physical extension should be passive thermal telemetry; acoustic capture remains a separate driver task and must report actual microphone capture rather than generated WAV output.
