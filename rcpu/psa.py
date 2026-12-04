"""Physical Signal Algebra contracts and deterministic reference operators.

PSA is a modality-neutral feature/state layer. It does not replace R-CPU's
complex-IQ PhysicalObservation, QPSK refusal gate, Signal8 bridge, or authority path.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import IntFlag
from typing import Sequence

Q16_16_SCALE = 1 << 16
Q16_16_MIN = -(1 << 31)
Q16_16_MAX = (1 << 31) - 1


class FeatureFlag(IntFlag):
    NONE = 0
    MISSING_SAMPLES = 1 << 0


class StaleFrameError(ValueError):
    """Feature frame is outside its channel freshness bound."""


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _nonempty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _digest(value: object) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ChannelDescriptor:
    """Physical provenance and affine calibration for one scalar channel."""

    channel_id: int
    source_kind: str
    unit: str
    nominal_rate_hz: float
    max_age_ns: int
    calibration_id: str
    scale: float = 1.0
    offset: float = 0.0
    latency_ns: int = 0
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if type(self.channel_id) is not int or not 0 <= self.channel_id <= 0xFFFF:
            raise ValueError("channel_id must be an unsigned 16-bit integer")
        _nonempty(self.source_kind, "source_kind")
        _nonempty(self.unit, "unit")
        _nonempty(self.calibration_id, "calibration_id")
        rate, scale, offset = (
            _finite(self.nominal_rate_hz, "nominal_rate_hz"),
            _finite(self.scale, "scale"),
            _finite(self.offset, "offset"),
        )
        if rate <= 0 or scale == 0:
            raise ValueError("nominal rate must be positive and scale non-zero")
        if type(self.max_age_ns) is not int or self.max_age_ns <= 0:
            raise ValueError("max_age_ns must be a positive integer")
        if type(self.latency_ns) is not int or self.latency_ns < 0:
            raise ValueError("latency_ns must be a non-negative integer")
        lo = None if self.minimum is None else _finite(self.minimum, "minimum")
        hi = None if self.maximum is None else _finite(self.maximum, "maximum")
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError("minimum must be less than maximum")
        object.__setattr__(self, "nominal_rate_hz", rate)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "offset", offset)
        object.__setattr__(self, "minimum", lo)
        object.__setattr__(self, "maximum", hi)

    def calibrate(self, raw_value: float, raw_uncertainty: float | None = None) -> tuple[float, float]:
        """Convert value and absolute error bound; unknown error is not zero."""
        raw = _finite(raw_value, "raw_value")
        if raw_uncertainty is None:
            raise ValueError("raw_uncertainty must be supplied; unknown is not zero")
        epsilon = _finite(raw_uncertainty, "raw_uncertainty")
        if epsilon < 0:
            raise ValueError("raw_uncertainty must be non-negative")
        value, bound = raw * self.scale + self.offset, abs(self.scale) * epsilon
        if self.minimum is not None and value - bound < self.minimum:
            raise ValueError("calibrated uncertainty interval falls below channel minimum")
        if self.maximum is not None and value + bound > self.maximum:
            raise ValueError("calibrated uncertainty interval exceeds channel maximum")
        return _finite(value, "calibrated value"), _finite(bound, "calibrated uncertainty")

    def digest(self) -> str:
        return _digest({
            "channel_id": self.channel_id, "source_kind": self.source_kind,
            "unit": self.unit, "nominal_rate_hz": self.nominal_rate_hz,
            "max_age_ns": self.max_age_ns, "calibration_id": self.calibration_id,
            "scale": self.scale, "offset": self.offset, "latency_ns": self.latency_ns,
            "minimum": self.minimum, "maximum": self.maximum,
        })


@dataclass(frozen=True, slots=True)
class TimedScalarSample:
    """Timestamped scalar measurement; None value means missing, not zero."""

    timestamp_ns: int
    value: float | None
    uncertainty: float | None = None

    def __post_init__(self) -> None:
        if type(self.timestamp_ns) is not int or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        epsilon = None if self.uncertainty is None else _finite(self.uncertainty, "uncertainty")
        if epsilon is not None and epsilon < 0:
            raise ValueError("uncertainty must be non-negative")
        if self.value is not None:
            object.__setattr__(self, "value", _finite(self.value, "value"))
        object.__setattr__(self, "uncertainty", epsilon)


@dataclass(frozen=True, slots=True)
class FeatureFrame:
    """Immutable feature vector; confidence means sample coverage, not probability."""

    timestamp_ns: int
    channel_id: int
    source_digest: str
    feature_names: tuple[str, ...]
    values: tuple[float, ...]
    uncertainty: tuple[float, ...]
    confidence: float
    flags: FeatureFlag = FeatureFlag.NONE

    def __post_init__(self) -> None:
        if type(self.timestamp_ns) is not int or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        if type(self.channel_id) is not int or not 0 <= self.channel_id <= 0xFFFF:
            raise ValueError("channel_id must be an unsigned 16-bit integer")
        _nonempty(self.source_digest, "source_digest")
        names = tuple(self.feature_names)
        values = tuple(_finite(v, "feature value") for v in self.values)
        errors = tuple(_finite(v, "feature uncertainty") for v in self.uncertainty)
        if not names or len(names) != len(values) or len(values) != len(errors):
            raise ValueError("feature names, values and uncertainty need equal non-zero lengths")
        if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
            raise ValueError("feature names must be non-empty and unique")
        if any(e < 0 for e in errors):
            raise ValueError("feature uncertainty must be non-negative")
        confidence = _finite(self.confidence, "confidence")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence/coverage must be in [0, 1]")
        flags = FeatureFlag(self.flags)
        if int(flags) & ~int(FeatureFlag.MISSING_SAMPLES):
            raise ValueError("unknown feature flag bits")
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "uncertainty", errors)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "flags", flags)

    def feature(self, name: str) -> float:
        try:
            return self.values[self.feature_names.index(name)]
        except ValueError as exc:
            raise KeyError(name) from exc

    def digest(self) -> str:
        return _digest({
            "timestamp_ns": self.timestamp_ns, "channel_id": self.channel_id,
            "source_digest": self.source_digest, "feature_names": list(self.feature_names),
            "values": list(self.values), "uncertainty": list(self.uncertainty),
            "confidence": self.confidence, "flags": int(self.flags),
        })


def encode_scalar_window(
    samples: Sequence[TimedScalarSample], descriptor: ChannelDescriptor
) -> FeatureFrame:
    """Encode level, actual-time slope and mean-square energy with error bounds."""
    if not isinstance(descriptor, ChannelDescriptor):
        raise TypeError("descriptor must be ChannelDescriptor")
    samples = tuple(samples)
    if len(samples) < 2 or any(not isinstance(s, TimedScalarSample) for s in samples):
        raise ValueError("at least two TimedScalarSample values are required")
    times = [s.timestamp_ns for s in samples]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("sample timestamps must be strictly increasing")

    valid: list[tuple[int, float, float]] = []
    for sample in samples:
        if sample.value is None:
            continue
        if sample.uncertainty is None:
            raise ValueError("valid sample has unknown uncertainty; supply a calibrated error bound")
        value, epsilon = descriptor.calibrate(sample.value, sample.uncertainty)
        valid.append((sample.timestamp_ns, value, epsilon))
    if len(valid) < 2:
        raise ValueError("at least two valid samples are required; missing data is not zero")

    first_t, first_x, first_e = valid[0]
    last_t, last_x, last_e = valid[-1]
    elapsed_s = (last_t - first_t) / 1_000_000_000.0
    level = last_x
    slope = (last_x - first_x) / elapsed_s
    mean_energy = sum(x * x for _, x, _ in valid) / len(valid)
    slope_error = (first_e + last_e) / elapsed_s
    # |(x + d)^2 - x^2| <= 2|x|epsilon + epsilon^2.
    energy_error = sum(2 * abs(x) * e + e * e for _, x, e in valid) / len(valid)
    coverage = len(valid) / len(samples)
    flags = FeatureFlag.NONE if coverage == 1 else FeatureFlag.MISSING_SAMPLES
    source_digest = _digest({
        "descriptor_digest": descriptor.digest(),
        "samples": [
            {"timestamp_ns": s.timestamp_ns, "value": s.value, "uncertainty": s.uncertainty}
            for s in samples
        ],
    })
    return FeatureFrame(
        timestamp_ns=samples[-1].timestamp_ns,
        channel_id=descriptor.channel_id,
        source_digest=source_digest,
        feature_names=("level", "slope_per_second", "mean_square_energy"),
        values=(level, slope, mean_energy),
        uncertainty=(last_e, slope_error, energy_error),
        confidence=coverage,
        flags=flags,
    )


def validate_frame_freshness(frame: FeatureFrame, descriptor: ChannelDescriptor, now_ns: int) -> None:
    if not isinstance(frame, FeatureFrame) or not isinstance(descriptor, ChannelDescriptor):
        raise TypeError("frame and descriptor must use PSA contract types")
    if frame.channel_id != descriptor.channel_id:
        raise ValueError("feature frame channel_id does not match descriptor")
    if type(now_ns) is not int or now_ns < 0:
        raise ValueError("now_ns must be a non-negative integer")
    if frame.timestamp_ns > now_ns:
        raise StaleFrameError("feature frame timestamp is in the future")
    if now_ns - frame.timestamp_ns > descriptor.max_age_ns:
        raise StaleFrameError("feature frame exceeds channel max_age_ns")


def diff(current: float, previous: float) -> float:
    return _finite(_finite(current, "current") - _finite(previous, "previous"), "difference")


def energy(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("energy requires at least one value")
    return _finite(sum(_finite(v, "energy input") ** 2 for v in values), "energy result")


def leak(previous: float, input_value: float, retention: float) -> float:
    previous, input_value = _finite(previous, "previous"), _finite(input_value, "input_value")
    retention = _finite(retention, "retention")
    if not 0 <= retention <= 1:
        raise ValueError("retention must be in [0, 1]")
    return _finite(retention * previous + (1 - retention) * input_value, "leak result")


def mac(a: float, b: float, accumulator: float = 0.0) -> float:
    return _finite(_finite(a, "a") * _finite(b, "b") + _finite(accumulator, "accumulator"), "mac result")


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("dot operands must have equal length")
    return _finite(sum(_finite(a, "left operand") * _finite(b, "right operand")
                       for a, b in zip(left, right)), "dot result")


@dataclass(frozen=True, slots=True)
class SparseCoupling:
    """One recurrent edge from a source state component to a target component."""

    source: int
    target: int
    weight: float

    def __post_init__(self) -> None:
        if type(self.source) is not int or self.source < 0:
            raise ValueError("coupling source must be a non-negative integer")
        if type(self.target) is not int or self.target < 0:
            raise ValueError("coupling target must be a non-negative integer")
        object.__setattr__(self, "weight", _finite(self.weight, "coupling weight"))


@dataclass(frozen=True, slots=True)
class StateBlock:
    """Bounded recurrent state with component-wise uncertainty and decay."""

    state_id: int
    timestamp_ns: int
    values: tuple[float, ...]
    uncertainty: tuple[float, ...]
    decay_rates_s: tuple[float, ...]
    minimum: tuple[float, ...]
    maximum: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.state_id) is not int or not 0 <= self.state_id <= 0xFFFF:
            raise ValueError("state_id must be an unsigned 16-bit integer")
        if type(self.timestamp_ns) is not int or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        keys = ("values", "uncertainty", "decay_rates_s", "minimum", "maximum")
        arrays = {k: tuple(_finite(v, k) for v in getattr(self, k)) for k in keys}
        sizes = {len(v) for v in arrays.values()}
        if len(sizes) != 1 or not sizes or next(iter(sizes)) == 0:
            raise ValueError("state arrays must have equal non-zero lengths")
        if any(v < 0 for v in arrays["uncertainty"] + arrays["decay_rates_s"]):
            raise ValueError("state uncertainty and decay rates must be non-negative")
        if any(lo >= hi for lo, hi in zip(arrays["minimum"], arrays["maximum"])):
            raise ValueError("each state minimum must be less than its maximum")
        if any(not lo <= v <= hi for v, lo, hi in zip(
            arrays["values"], arrays["minimum"], arrays["maximum"]
        )):
            raise ValueError("initial state values must lie within declared bounds")
        for key, values in arrays.items():
            object.__setattr__(self, key, values)

    def transition(
        self,
        frame: FeatureFrame,
        descriptor: ChannelDescriptor,
        input_weights: Sequence[Sequence[float]],
        *,
        couplings: Sequence[SparseCoupling] = (),
        now_ns: int,
        allow_partial: bool = False,
    ) -> "StateBlock":
        """Apply exp(-gamma*dt)h + Bf + Wh; propagate errors by triangle bound."""
        validate_frame_freshness(frame, descriptor, now_ns)
        if frame.flags & FeatureFlag.MISSING_SAMPLES and not allow_partial:
            raise ValueError("partial feature frame requires explicit allow_partial=True")
        rows = tuple(tuple(_finite(w, "input weight") for w in row) for row in input_weights)
        if len(rows) != len(self.values) or any(len(row) != len(frame.values) for row in rows):
            raise ValueError("input_weights shape must be state_count x feature_count")
        edges = tuple(couplings)
        if any(not isinstance(edge, SparseCoupling) for edge in edges):
            raise TypeError("couplings must contain SparseCoupling values")
        if any(e.source >= len(self.values) or e.target >= len(self.values) for e in edges):
            raise ValueError("coupling index outside state block")
        elapsed_ns = frame.timestamp_ns - self.timestamp_ns
        if elapsed_ns < 0:
            raise ValueError("feature frame predates current state")
        elapsed_s = elapsed_ns / 1_000_000_000.0
        coupled = [0.0] * len(self.values)
        coupled_error = [0.0] * len(self.values)
        for edge in edges:
            coupled[edge.target] += edge.weight * self.values[edge.source]
            coupled_error[edge.target] += abs(edge.weight) * self.uncertainty[edge.source]

        next_values, next_error = [], []
        for i, (old, old_error, decay, lo, hi) in enumerate(zip(
            self.values, self.uncertainty, self.decay_rates_s, self.minimum, self.maximum
        )):
            retention = math.exp(-decay * elapsed_s)
            u = dot(rows[i], frame.values)
            u_error = dot(tuple(abs(w) for w in rows[i]), frame.uncertainty)
            candidate = _finite(retention * old + u + coupled[i], "state candidate")
            error = _finite(retention * old_error + u_error + coupled_error[i], "state uncertainty")
            next_values.append(min(hi, max(lo, candidate)))
            next_error.append(error)

        return StateBlock(
            state_id=self.state_id,
            timestamp_ns=max(self.timestamp_ns, frame.timestamp_ns),
            values=tuple(next_values), uncertainty=tuple(next_error),
            decay_rates_s=self.decay_rates_s, minimum=self.minimum, maximum=self.maximum,
        )


def _require_q16(value: int, name: str) -> int:
    if type(value) is not int or not Q16_16_MIN <= value <= Q16_16_MAX:
        raise ValueError(f"{name} must be a signed Q16.16 raw integer")
    return value


def _saturate_q16(value: int) -> int:
    return min(Q16_16_MAX, max(Q16_16_MIN, value))


def _round_ratio_ties_even(numerator: int, denominator: int) -> int:
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    if remainder * 2 > denominator or (remainder * 2 == denominator and quotient % 2):
        quotient += 1
    return sign * quotient


def q16_16_from_float(value: float) -> int:
    """Quantize to Q16.16, ties-to-even; reject values outside the signed range."""
    rounded = int(round(_finite(value, "value") * Q16_16_SCALE))
    if not Q16_16_MIN <= rounded <= Q16_16_MAX:
        raise OverflowError("value outside signed Q16.16 range")
    return rounded


def q16_16_to_float(value: int) -> float:
    return _require_q16(value, "value") / Q16_16_SCALE


def q16_16_add(left: int, right: int) -> int:
    return _saturate_q16(_require_q16(left, "left") + _require_q16(right, "right"))


def q16_16_sub(left: int, right: int) -> int:
    return _saturate_q16(_require_q16(left, "left") - _require_q16(right, "right"))


def q16_16_mul(left: int, right: int) -> int:
    product = _require_q16(left, "left") * _require_q16(right, "right")
    return _saturate_q16(_round_ratio_ties_even(product, Q16_16_SCALE))


def q16_16_mac(left: int, right: int, accumulator: int) -> int:
    product = _require_q16(left, "left") * _require_q16(right, "right")
    acc = _require_q16(accumulator, "accumulator")
    return _saturate_q16(_round_ratio_ties_even(product, Q16_16_SCALE) + acc)


def q16_16_dot(left: Sequence[int], right: Sequence[int]) -> int:
    if len(left) != len(right):
        raise ValueError("dot operands must have equal length")
    raw_sum = sum(_require_q16(a, "left operand") * _require_q16(b, "right operand")
                  for a, b in zip(left, right))
    return _saturate_q16(_round_ratio_ties_even(raw_sum, Q16_16_SCALE))
