"""Triplet-0.1: reversible quaternion instructions over continuous and finite S3.

The module deliberately separates:
- exact algebraic execution in the binary icosahedral group (2I);
- floating-point geometric execution on unit quaternions;
- phase-addressed Feistel instructions and explicit drift contracts;
- physical observation/return assessment.

It is a software reference model, not a claim that a physical medium currently
executes quaternion multiplication or performs exact time reversal.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from functools import lru_cache
from itertools import permutations, product
import math
from typing import Callable, Protocol, Sequence, TypeVar

from .psa import ChannelDescriptor, FeatureFlag, FeatureFrame, validate_frame_freshness

_TAU = 2.0 * math.pi
_SQRT5 = math.sqrt(5.0)
_PHI = (1.0 + _SQRT5) / 2.0

Surd = tuple[int, int]  # a + b*phi, with phi^2 = phi + 1
ExactQuaternion = tuple[Surd, Surd, Surd, Surd]


def _surd_add(x: Surd, y: Surd) -> Surd:
    return x[0] + y[0], x[1] + y[1]


def _surd_sub(x: Surd, y: Surd) -> Surd:
    return x[0] - y[0], x[1] - y[1]


def _surd_neg(x: Surd) -> Surd:
    return -x[0], -x[1]


def _surd_mul(x: Surd, y: Surd) -> Surd:
    a, b = x
    c, d = y
    return a * c + b * d, a * d + b * c + b * d


def _surd_square(x: Surd) -> Surd:
    a, b = x
    return a * a + b * b, 2 * a * b + b * b


def _q_mul_exact(left: ExactQuaternion, right: ExactQuaternion) -> ExactQuaternion:
    """Hamilton product in Q(sqrt(5)); coordinates encode twice the quaternion.

    If X=2q and Y=2r, then 2(qr) is the Hamilton product X*Y divided by
    two. Binary-icosahedral closure guarantees the resulting coefficients
    are even, so this division is exact in Z[phi].
    """
    a, b, c, d = left
    e, f, g, h = right

    raw = (
        _surd_sub(_surd_sub(_surd_sub(_surd_mul(a, e), _surd_mul(b, f)),
                            _surd_mul(c, g)), _surd_mul(d, h)),
        _surd_sub(_surd_add(_surd_add(_surd_mul(a, f), _surd_mul(b, e)),
                            _surd_mul(c, h)), _surd_mul(d, g)),
        _surd_add(_surd_sub(_surd_add(_surd_mul(a, g), _surd_mul(c, e)),
                            _surd_mul(b, h)), _surd_mul(d, f)),
        _surd_add(_surd_sub(_surd_add(_surd_mul(a, h), _surd_mul(b, g)),
                            _surd_mul(c, f)), _surd_mul(d, e)),
    )
    if any(coefficient % 2 for pair in raw for coefficient in pair):
        raise ArithmeticError("2I product left the exact Z[phi] coordinate lattice")
    return tuple((pair[0] // 2, pair[1] // 2) for pair in raw)  # type: ignore[return-value]


def _q_conjugate_exact(value: ExactQuaternion) -> ExactQuaternion:
    return value[0], _surd_neg(value[1]), _surd_neg(value[2]), _surd_neg(value[3])


def _build_two_i_coordinates() -> tuple[ExactQuaternion, ...]:
    """Construct the 120 vertices of the 600-cell / binary icosahedral group.

    The stored coordinate tuple is twice the unit quaternion. The three
    vertex families are the 8 coordinate units, 16 half-coordinate points,
    and 96 even permutations of (0, 1, phi, phi-1), with independent signs
    on the three nonzero entries.
    """
    zero: Surd = (0, 0)
    vertices: set[ExactQuaternion] = set()

    for axis in range(4):
        for sign in (-1, 1):
            coords: list[Surd] = [zero, zero, zero, zero]
            coords[axis] = (2 * sign, 0)
            vertices.add(tuple(coords))  # type: ignore[arg-type]

    for signs in product((-1, 1), repeat=4):
        vertices.add(tuple((sign, 0) for sign in signs))  # type: ignore[arg-type]

    base: tuple[Surd, ...] = (zero, (1, 0), (0, 1), (-1, 1))
    for perm in permutations(range(4)):
        inversions = sum(
            perm[i] > perm[j]
            for i in range(4) for j in range(i + 1, 4)
        )
        if inversions % 2:
            continue
        arranged = [base[index] for index in perm]
        nonzero = [index for index, value in enumerate(arranged) if value != zero]
        for signs in product((-1, 1), repeat=3):
            point = arranged.copy()
            for index, sign in zip(nonzero, signs):
                if sign < 0:
                    point[index] = _surd_neg(point[index])
            vertices.add(tuple(point))  # type: ignore[arg-type]

    ordered = tuple(sorted(vertices))
    if len(ordered) != 120:
        raise ArithmeticError(f"binary icosahedral construction produced {len(ordered)} elements")
    # Every stored point has norm one: sum((2*q_i)^2) = 4 exactly.
    for value in ordered:
        norm = (0, 0)
        for coordinate in value:
            norm = _surd_add(norm, _surd_square(coordinate))
        if norm != (4, 0):
            raise ArithmeticError("generated 2I coordinate is not a unit quaternion")
    return ordered


@lru_cache(maxsize=1)
def _two_i_data() -> tuple[tuple[ExactQuaternion, ...], dict[ExactQuaternion, int]]:
    coordinates = _build_two_i_coordinates()
    return coordinates, {value: index for index, value in enumerate(coordinates)}


@dataclass(frozen=True, slots=True)
class TwoIElement:
    """One exact binary-icosahedral unit quaternion over Q(sqrt(5)).

    Coordinates are represented internally as doubled values a+b*phi.
    This avoids floating-point normalization and gives exact group operations.
    """

    coordinates: ExactQuaternion

    def __post_init__(self) -> None:
        coords = tuple(tuple(pair) for pair in self.coordinates)
        if len(coords) != 4 or any(
            len(pair) != 2 or any(type(n) is not int for n in pair)
            for pair in coords
        ):
            raise ValueError("coordinates must be four integer pairs in Z[phi]")
        canonical: ExactQuaternion = coords  # type: ignore[assignment]
        if canonical not in _two_i_data()[1]:
            raise ValueError("coordinates are not an element of the binary icosahedral group")
        object.__setattr__(self, "coordinates", canonical)

    @classmethod
    def identity(cls) -> "TwoIElement":
        return cls(((2, 0), (0, 0), (0, 0), (0, 0)))

    @classmethod
    def from_index(cls, index: int) -> "TwoIElement":
        values, _ = _two_i_data()
        if type(index) is not int or not 0 <= index < len(values):
            raise IndexError("2I element index must be in [0, 120)")
        return cls(values[index])

    @property
    def index(self) -> int:
        return _two_i_data()[1][self.coordinates]

    def multiply(self, other: "TwoIElement") -> "TwoIElement":
        if not isinstance(other, TwoIElement):
            raise TypeError("2I multiplication requires another TwoIElement")
        return TwoIElement(_q_mul_exact(self.coordinates, other.coordinates))

    def conjugate(self) -> "TwoIElement":
        return TwoIElement(_q_conjugate_exact(self.coordinates))

    def inverse(self) -> "TwoIElement":
        return self.conjugate()

    def to_float(self) -> "Quaternion":
        """Return an approximate S3 view; exact operations remain in 2I."""
        values = tuple((a + b * _PHI) / 2.0 for a, b in self.coordinates)
        return Quaternion(*values)


@lru_cache(maxsize=1)
def two_i_group() -> tuple[TwoIElement, ...]:
    """Return all 120 exact elements in deterministic index order."""
    coordinates, _ = _two_i_data()
    return tuple(TwoIElement(value) for value in coordinates)


@lru_cache(maxsize=1)
def two_i_multiplication_table() -> tuple[tuple[int, ...], ...]:
    """Return the exact 120 x 120 multiplication table as element indices."""
    coordinates, indices = _two_i_data()
    rows = []
    for left in coordinates:
        row = tuple(indices[_q_mul_exact(left, right)] for right in coordinates)
        rows.append(row)
    return tuple(rows)


class QuaternionLike(Protocol):
    def multiply(self, other): ...
    def inverse(self): ...


_Q = TypeVar("_Q", bound=QuaternionLike)


def feistel_round(
    left: _Q, right: _Q, transform: Callable[[_Q], _Q]
) -> tuple[_Q, _Q]:
    """One reversible Feistel round; transform itself need not be invertible."""
    return right, left.multiply(transform(right))


def feistel_inverse(
    left_prime: _Q, right_prime: _Q, transform: Callable[[_Q], _Q]
) -> tuple[_Q, _Q]:
    """Invert a Feistel round using only transform evaluation and group inverse."""
    old_right = left_prime
    old_left = right_prime.multiply(transform(old_right).inverse())
    return old_left, old_right


@dataclass(frozen=True, slots=True)
class Quaternion:
    """Floating-point quaternion; unit instances represent points on S3."""

    w: float
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        for name in ("w", "x", "y", "z"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)

    @classmethod
    def identity(cls) -> "Quaternion":
        return cls(1.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_rotation_vector(cls, vector: Sequence[float]) -> "Quaternion":
        if len(vector) != 3:
            raise ValueError("rotation vector must have three components")
        vx, vy, vz = (float(v) for v in vector)
        if not all(math.isfinite(v) for v in (vx, vy, vz)):
            raise ValueError("rotation vector components must be finite")
        angle = math.sqrt(vx * vx + vy * vy + vz * vz)
        if angle < 1e-15:
            return cls(1.0, 0.5 * vx, 0.5 * vy, 0.5 * vz).normalized()
        scale = math.sin(0.5 * angle) / angle
        return cls(math.cos(0.5 * angle), vx * scale, vy * scale, vz * scale)

    @classmethod
    def from_iq_pair(
        cls, first: complex, second: complex, *, normalize: bool = True
    ) -> "Quaternion":
        """Map two complex channels to (w,x,y,z), optionally projecting to S3."""
        q = cls(complex(first).real, complex(first).imag,
                complex(second).real, complex(second).imag)
        return q.normalized() if normalize else q

    def to_iq_pair(self) -> tuple[complex, complex]:
        return complex(self.w, self.x), complex(self.y, self.z)

    @property
    def norm_squared(self) -> float:
        return self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z

    @property
    def norm(self) -> float:
        return math.sqrt(self.norm_squared)

    def normalized(self) -> "Quaternion":
        length = self.norm
        if length <= 1e-15:
            raise ValueError("zero quaternion cannot be normalized")
        return Quaternion(self.w / length, self.x / length, self.y / length, self.z / length)

    def is_unit(self, tolerance: float = 1e-9) -> bool:
        return abs(self.norm_squared - 1.0) <= tolerance

    def require_unit(self, tolerance: float = 1e-8) -> "Quaternion":
        if not self.is_unit(tolerance):
            raise ValueError("operation requires a unit quaternion")
        return self

    def conjugate(self) -> "Quaternion":
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def inverse(self) -> "Quaternion":
        norm_sq = self.norm_squared
        if norm_sq <= 1e-30:
            raise ValueError("zero quaternion has no inverse")
        conjugate = self.conjugate()
        return Quaternion(
            conjugate.w / norm_sq, conjugate.x / norm_sq,
            conjugate.y / norm_sq, conjugate.z / norm_sq,
        )

    def multiply(self, other: "Quaternion") -> "Quaternion":
        if not isinstance(other, Quaternion):
            raise TypeError("quaternion multiplication requires Quaternion")
        a, b, c, d = self.w, self.x, self.y, self.z
        e, f, g, h = other.w, other.x, other.y, other.z
        return Quaternion(
            a*e - b*f - c*g - d*h,
            a*f + b*e + c*h - d*g,
            a*g - b*h + c*e + d*f,
            a*h + b*g - c*f + d*e,
        )

    def __mul__(self, other: "Quaternion") -> "Quaternion":
        return self.multiply(other)

    def canonical_so3(self) -> "Quaternion":
        """Choose a deterministic lift of an SO(3) orientation to S3."""
        q = self.normalized()
        components = (q.x, q.y, q.z)
        first_nonzero = next((v for v in components if abs(v) > 1e-15), 0.0)
        if q.w < 0.0 or (abs(q.w) <= 1e-15 and first_nonzero < 0.0):
            q = Quaternion(-q.w, -q.x, -q.y, -q.z)
        return q

    def rotation_vector(self) -> tuple[float, float, float]:
        """Shortest SO(3) rotation vector; q and -q intentionally coincide."""
        q = self.canonical_so3()
        vector_norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z)
        if vector_norm < 1e-15:
            return (0.0, 0.0, 0.0)
        angle = 2.0 * math.atan2(vector_norm, max(0.0, q.w))
        scale = angle / vector_norm
        return q.x * scale, q.y * scale, q.z * scale

    def angular_distance(self, other: "Quaternion") -> float:
        """SO(3) orientation distance; q and -q intentionally coincide."""
        relative = self.inverse().multiply(other)
        rx, ry, rz = relative.rotation_vector()
        return math.sqrt(rx*rx + ry*ry + rz*rz)

    def s3_distance(self, other: "Quaternion") -> float:
        """Geodesic distance on S3; unlike angular_distance, q and -q differ."""
        self.require_unit()
        other.require_unit()
        dw = self.w - other.w
        dx = self.x - other.x
        dy = self.y - other.y
        dz = self.z - other.z
        sw = self.w + other.w
        sx = self.x + other.x
        sy = self.y + other.y
        sz = self.z + other.z
        return 2.0 * math.atan2(
            math.sqrt(dw * dw + dx * dx + dy * dy + dz * dz),
            math.sqrt(sw * sw + sx * sx + sy * sy + sz * sz),
        )

    def s3_log_vector(self) -> tuple[float, float, float]:
        """Geodesic logarithm at identity without quotienting q and -q."""
        q = self.normalized()
        vector_norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z)
        angle = math.atan2(vector_norm, q.w)
        if vector_norm < 1e-15:
            if q.w >= 0.0:
                return (0.0, 0.0, 0.0)
            # The antipode has no unique logarithm axis; choose +x deterministically.
            return (math.pi, 0.0, 0.0)
        scale = angle / vector_norm
        return q.x * scale, q.y * scale, q.z * scale

    @classmethod
    def from_s3_tangent(cls, tangent: Sequence[float]) -> "Quaternion":
        """Exponential map from the identity tangent space of S3 (not SO3)."""
        if len(tangent) != 3:
            raise ValueError("S3 tangent must have three components")
        vector = tuple(float(value) for value in tangent)
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("S3 tangent components must be finite")
        angle = math.sqrt(sum(value * value for value in vector))
        if angle < 1e-15:
            return cls(1.0, vector[0], vector[1], vector[2]).normalized()
        scale = math.sin(angle) / angle
        return cls(
            math.cos(angle), vector[0] * scale,
            vector[1] * scale, vector[2] * scale,
        )


@dataclass(frozen=True, slots=True)
class PhaseSnapshot:
    """Immutable instruction-time address retained for exact uncomputation."""

    program_counter: int
    epoch: int
    phase_rad: float


@dataclass(slots=True)
class PhaseClock:
    """Monotonic unwrapped phase clock; it does not read wall-clock time."""

    unwrapped_phase_rad: float = 0.0

    def __post_init__(self) -> None:
        self.unwrapped_phase_rad = float(self.unwrapped_phase_rad)
        if not math.isfinite(self.unwrapped_phase_rad):
            raise ValueError("phase must be finite")

    def snapshot(self, program_counter: int) -> PhaseSnapshot:
        if type(program_counter) is not int or program_counter < 0:
            raise ValueError("program_counter must be a non-negative integer")
        epoch = math.floor(self.unwrapped_phase_rad / _TAU)
        phase = self.unwrapped_phase_rad - epoch * _TAU
        # Guard a possible one-ulp boundary spill.
        if phase >= _TAU:
            epoch += 1
            phase = 0.0
        return PhaseSnapshot(program_counter, epoch, phase)

    def advance(self, delta_rad: float) -> None:
        delta = float(delta_rad)
        if not math.isfinite(delta) or delta < 0.0:
            raise ValueError("phase advance must be finite and non-negative")
        self.unwrapped_phase_rad += delta
        if not math.isfinite(self.unwrapped_phase_rad):
            raise OverflowError("phase clock exceeded finite range")


class ReturnStatus(str, Enum):
    IDENTITY = "IDENTITY"
    ACCEPT = "ACCEPT"
    REBASE = "REBASE"
    DEFER = "DEFER"
    DIVERGE = "DIVERGE"


class QuaternionMetric(str, Enum):
    """Metric used for continuous quaternion error contracts."""

    SO3 = "SO3"  # Physical orientation; q and -q are equivalent.
    S3 = "S3"    # Spinor/register state; q and -q are distinct.


@dataclass(frozen=True, slots=True)
class DriftContract:
    """Instruction-local error envelope in SO3 or S3 radians.

    The metric selects whether antipodal unit quaternions are equivalent.
    The recurrence is e_next <= max_amplification*e + disturbance_bound_rad.
    max_amplification describes the complete two-register Feistel transition
    in the product-manifold metric, not merely the nonlinear F map.
    It is an explicit contract, not a measured guarantee until calibrated
    against the actual medium.
    """

    max_input_error_rad: float = 0.05
    max_return_error_rad: float = 0.02
    max_amplification: float = 1.5
    disturbance_bound_rad: float = 0.0
    identity_tolerance_rad: float = 1e-6
    rebase_threshold_rad: float = 0.15
    metric: QuaternionMetric = QuaternionMetric.SO3

    def __post_init__(self) -> None:
        names = (
            "max_input_error_rad", "max_return_error_rad",
            "max_amplification", "disturbance_bound_rad",
            "identity_tolerance_rad", "rebase_threshold_rad",
        )
        for name in names:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        try:
            metric = QuaternionMetric(self.metric)
        except (TypeError, ValueError) as exc:
            raise ValueError("metric must be SO3 or S3") from exc
        object.__setattr__(self, "metric", metric)
        if self.identity_tolerance_rad > self.max_return_error_rad:
            raise ValueError("identity tolerance cannot exceed max return error")
        if self.max_return_error_rad > self.rebase_threshold_rad:
            raise ValueError("rebase threshold cannot be below max return error")
        if self.max_input_error_rad >= math.pi:
            raise ValueError("max_input_error_rad must be less than pi radians")
        for name in (
            "max_return_error_rad", "identity_tolerance_rad",
            "rebase_threshold_rad", "disturbance_bound_rad",
        ):
            if getattr(self, name) > math.pi:
                raise ValueError(f"{name} cannot exceed pi radians")

    def propagate(self, input_error_rad: float) -> float:
        error = float(input_error_rad)
        if not math.isfinite(error) or error < 0.0:
            raise ValueError("input error must be finite and non-negative")
        return self.max_amplification * error + self.disturbance_bound_rad


@dataclass(frozen=True, slots=True)
class ReturnAssessment:
    status: ReturnStatus
    residual: Quaternion
    residual_vector_rad: tuple[float, float, float]
    residual_angle_rad: float
    predicted_error_bound_rad: float


@dataclass(frozen=True, slots=True)
class PairReturnAssessment:
    """Return residual for the complete (L,R) machine state."""

    status: ReturnStatus
    residuals: tuple[Quaternion, Quaternion]
    residual_vectors_rad: tuple[tuple[float, float, float], tuple[float, float, float]]
    residual_angles_rad: tuple[float, float]
    residual_norm_rad: float
    predicted_error_bound_rad: float


def assess_return(
    expected: Quaternion,
    received: Quaternion,
    contract: DriftContract,
    *,
    input_error_bound_rad: float = 0.0,
    quality_sufficient: bool = True,
) -> ReturnAssessment:
    """Compare a return using the contract's SO3 or S3 quaternion metric."""
    expected.require_unit()
    received.require_unit()
    predicted = contract.propagate(input_error_bound_rad)
    residual = expected.inverse().multiply(received).normalized()
    if contract.metric is QuaternionMetric.SO3:
        residual = residual.canonical_so3()
        vector = residual.rotation_vector()
    else:
        vector = residual.s3_log_vector()
    angle = math.sqrt(sum(component * component for component in vector))

    if not quality_sufficient or input_error_bound_rad > contract.max_input_error_rad:
        status = ReturnStatus.DEFER
    elif angle <= contract.identity_tolerance_rad:
        status = ReturnStatus.IDENTITY
    elif angle <= contract.max_return_error_rad and predicted <= contract.max_return_error_rad:
        status = ReturnStatus.ACCEPT
    elif angle <= contract.rebase_threshold_rad:
        status = ReturnStatus.REBASE
    else:
        status = ReturnStatus.DIVERGE

    return ReturnAssessment(status, residual, vector, angle, predicted)


@dataclass(frozen=True, slots=True)
class VibrationInnovation:
    """Deviation from a geodesic orientation prediction, with optional provenance."""

    predicted: Quaternion
    observed: Quaternion
    innovation: Quaternion
    rotation_vector_rad: tuple[float, float, float]
    uncertainty_bound_rad: float
    elapsed_s: float
    source_digest: str | None = None
    channel_id: int | None = None
    timestamp_ns: int | None = None

    @property
    def s3_uncertainty_bound_rad(self) -> float:
        """Half-angle uncertainty for the canonical S3 lift of an SO3 innovation."""
        return 0.5 * self.uncertainty_bound_rad


def derive_innovation(
    previous_orientation: Quaternion,
    angular_velocity_rad_s: Sequence[float],
    elapsed_s: float,
    observed_orientation: Quaternion,
    *,
    uncertainty_bound_rad: float,
) -> VibrationInnovation:
    """Predict by a body-frame right increment, then extract the SO(3) residual.

    The caller supplies a calibrated absolute angular uncertainty bound.
    This function does not infer sensor accuracy from floating-point precision.
    """
    previous_orientation.require_unit()
    observed_orientation.require_unit()
    if len(angular_velocity_rad_s) != 3:
        raise ValueError("angular velocity must have three components")
    omega = tuple(float(v) for v in angular_velocity_rad_s)
    dt = float(elapsed_s)
    uncertainty = float(uncertainty_bound_rad)
    if not all(math.isfinite(v) for v in omega):
        raise ValueError("angular velocity components must be finite")
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError("elapsed_s must be finite and non-negative")
    if not math.isfinite(uncertainty) or uncertainty < 0.0:
        raise ValueError("uncertainty bound must be finite and non-negative")

    increment = Quaternion.from_rotation_vector(tuple(v * dt for v in omega))
    predicted = previous_orientation.multiply(increment).normalized()
    # An IMU supplies SO(3) orientation, not a signed spinor lift. Canonicalize
    # this local residual so q and -q sensor encodings yield the same innovation.
    innovation = (
        predicted.inverse().multiply(observed_orientation).normalized().canonical_so3()
    )
    vector = innovation.rotation_vector()
    return VibrationInnovation(
        predicted, observed_orientation, innovation, vector, uncertainty, dt
    )


def derive_innovation_from_feature_frame(
    previous_orientation: Quaternion,
    previous_timestamp_ns: int,
    frame: FeatureFrame,
    descriptor: ChannelDescriptor,
    observed_orientation: Quaternion,
    *,
    now_ns: int,
    orientation_uncertainty_bound_rad: float = 0.0,
    feature_names: tuple[str, str, str] = (
        "omega_x_rad_s", "omega_y_rad_s", "omega_z_rad_s"
    ),
    allow_partial: bool = False,
) -> VibrationInnovation:
    """Bridge a PSA angular-rate frame into the ground/innovation interpreter.

    Feature values must already be calibrated in rad/s. The frame's component
    uncertainty radii are combined conservatively in Euclidean norm and
    integrated over the actual elapsed interval. The caller supplies any
    additional orientation uncertainty from the previous/observed attitude.
    """
    if not isinstance(frame, FeatureFrame) or not isinstance(descriptor, ChannelDescriptor):
        raise TypeError("frame and descriptor must use PSA contract types")
    if descriptor.unit.strip().lower().replace(" ", "") not in {
        "rad/s", "radian/second", "radians/second"
    }:
        raise ValueError("angular-rate feature descriptor unit must be rad/s")
    validate_frame_freshness(frame, descriptor, now_ns)
    if (
        frame.flags & FeatureFlag.MISSING_SAMPLES or frame.confidence < 1.0
    ) and not allow_partial:
        raise ValueError("partial angular-rate frame requires explicit allow_partial=True")
    if type(previous_timestamp_ns) is not int or previous_timestamp_ns < 0:
        raise ValueError("previous_timestamp_ns must be a non-negative integer")
    if frame.timestamp_ns <= previous_timestamp_ns:
        raise ValueError("angular-rate frame must follow the previous orientation timestamp")
    if len(feature_names) != 3 or any(name not in frame.feature_names for name in feature_names):
        raise ValueError("frame must contain the three requested angular-rate features")

    indices = tuple(frame.feature_names.index(name) for name in feature_names)
    omega = tuple(frame.values[index] for index in indices)
    rate_error = math.sqrt(sum(frame.uncertainty[index] ** 2 for index in indices))
    elapsed_s = (frame.timestamp_ns - previous_timestamp_ns) / 1_000_000_000.0
    extra_error = float(orientation_uncertainty_bound_rad)
    if not math.isfinite(extra_error) or extra_error < 0.0:
        raise ValueError("orientation uncertainty must be finite and non-negative")
    total_error = elapsed_s * rate_error + extra_error
    result = derive_innovation(
        previous_orientation, omega, elapsed_s, observed_orientation,
        uncertainty_bound_rad=total_error,
    )
    return VibrationInnovation(
        result.predicted, result.observed, result.innovation,
        result.rotation_vector_rad, result.uncertainty_bound_rad,
        result.elapsed_s, frame.source_digest, frame.channel_id, frame.timestamp_ns,
    )


def assess_pair_return(
    expected: tuple[Quaternion, Quaternion],
    received: tuple[Quaternion, Quaternion],
    contract: DriftContract,
    *,
    input_error_bound_rad: float = 0.0,
    quality_sufficient: bool = True,
) -> PairReturnAssessment:
    """Assess both register residuals under the contract's product metric."""
    if len(expected) != 2 or len(received) != 2:
        raise ValueError("pair return assessment requires exactly two registers")
    for value in (*expected, *received):
        value.require_unit()
    predicted = contract.propagate(input_error_bound_rad)
    raw_residuals = tuple(
        expected[index].inverse().multiply(received[index]).normalized()
        for index in range(2)
    )
    if contract.metric is QuaternionMetric.SO3:
        residuals = tuple(value.canonical_so3() for value in raw_residuals)
        vectors = tuple(value.rotation_vector() for value in residuals)
    else:
        residuals = raw_residuals
        vectors = tuple(value.s3_log_vector() for value in residuals)
    angles = tuple(math.sqrt(sum(component * component for component in vector))
                   for vector in vectors)
    combined = math.sqrt(sum(angle * angle for angle in angles))

    if not quality_sufficient or input_error_bound_rad > contract.max_input_error_rad:
        status = ReturnStatus.DEFER
    elif combined <= contract.identity_tolerance_rad:
        status = ReturnStatus.IDENTITY
    elif combined <= contract.max_return_error_rad and predicted <= contract.max_return_error_rad:
        status = ReturnStatus.ACCEPT
    elif combined <= contract.rebase_threshold_rad:
        status = ReturnStatus.REBASE
    else:
        status = ReturnStatus.DIVERGE

    return PairReturnAssessment(
        status, residuals, vectors, angles, combined, predicted
    )


def _largest_singular_value(matrix: Sequence[Sequence[float]]) -> float:
    """Power-iterate the largest singular value of a small finite-difference Jacobian."""
    rows = tuple(tuple(float(value) for value in row) for row in matrix)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Jacobian must be a non-empty rectangular matrix")
    columns = len(rows[0])

    def multiply(vector: Sequence[float]) -> tuple[float, ...]:
        return tuple(sum(value * vector[j] for j, value in enumerate(row)) for row in rows)

    def transpose_multiply(vector: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            sum(rows[i][j] * vector[i] for i in range(len(rows)))
            for j in range(columns)
        )

    best = 0.0
    # Starting from every basis vector avoids relying on one lucky initial direction.
    for start in range(columns):
        vector = tuple(1.0 if index == start else 0.0 for index in range(columns))
        for _ in range(64):
            projected = transpose_multiply(multiply(vector))
            norm = math.sqrt(sum(value * value for value in projected))
            if norm <= 1e-30:
                vector = tuple(0.0 for _ in range(columns))
                break
            vector = tuple(value / norm for value in projected)
        image = multiply(vector)
        best = max(best, math.sqrt(sum(value * value for value in image)))
    return best


def _metric_exp(vector: Sequence[float], metric: QuaternionMetric) -> Quaternion:
    if metric is QuaternionMetric.SO3:
        return Quaternion.from_rotation_vector(vector)
    return Quaternion.from_s3_tangent(vector)


def _metric_log(value: Quaternion, metric: QuaternionMetric) -> tuple[float, float, float]:
    if metric is QuaternionMetric.SO3:
        return value.rotation_vector()
    return value.s3_log_vector()


def estimate_local_amplification(
    transform: Callable[[Quaternion, PhaseSnapshot], Quaternion],
    state: Quaternion,
    phase: PhaseSnapshot,
    *,
    step_rad: float = 1e-5,
    metric: QuaternionMetric = QuaternionMetric.SO3,
) -> float:
    """Estimate the largest local singular value of F in the selected metric.

    Three finite-difference columns form a 3x3 local Jacobian. A small power
    iteration estimates its largest singular value, including mixed directions.
    This is not a rigorous global Lipschitz bound.
    """
    state.require_unit()
    metric = QuaternionMetric(metric)
    step = float(step_rad)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step_rad must be finite and positive")
    base = transform(state, phase).require_unit()
    columns = []
    for axis in range(3):
        tangent = [0.0, 0.0, 0.0]
        tangent[axis] = step
        perturbed_state = state.multiply(_metric_exp(tangent, metric)).normalized()
        output = transform(perturbed_state, phase).require_unit()
        response = _metric_log(base.inverse().multiply(output).normalized(), metric)
        columns.append(tuple(component / step for component in response))
    jacobian = tuple(
        tuple(columns[column][row] for column in range(3))
        for row in range(3)
    )
    return _largest_singular_value(jacobian)


def estimate_feistel_round_amplification(
    left: Quaternion,
    right: Quaternion,
    transform: Callable[[Quaternion, PhaseSnapshot], Quaternion],
    phase: PhaseSnapshot,
    *,
    step_rad: float = 1e-5,
    metric: QuaternionMetric = QuaternionMetric.SO3,
) -> float:
    """Estimate the largest local singular value of the complete Feistel round.

    Six finite-difference columns form the Jacobian in the two-register tangent
    space. The output uses the same product-manifold metric as pair residuals.
    This is a local estimate, not a rigorous global Lipschitz bound.
    """
    left.require_unit()
    right.require_unit()
    metric = QuaternionMetric(metric)
    step = float(step_rad)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step_rad must be finite and positive")

    def apply(value: Quaternion) -> Quaternion:
        result = transform(value, phase)
        if not isinstance(result, Quaternion):
            raise TypeError("Triplet transform must return Quaternion")
        return result.require_unit()

    base = feistel_round(left, right, apply)
    columns = []
    for register in range(2):
        for axis in range(3):
            tangent = [0.0, 0.0, 0.0]
            tangent[axis] = step
            delta = _metric_exp(tangent, metric)
            perturbed_left = left.multiply(delta) if register == 0 else left
            perturbed_right = right.multiply(delta) if register == 1 else right
            changed = feistel_round(perturbed_left, perturbed_right, apply)
            left_response = _metric_log(
                base[0].inverse().multiply(changed[0]).normalized(), metric
            )
            right_response = _metric_log(
                base[1].inverse().multiply(changed[1]).normalized(), metric
            )
            columns.append(tuple(component / step for component in (*left_response, *right_response)))
    jacobian = tuple(
        tuple(columns[column][row] for column in range(6))
        for row in range(6)
    )
    return _largest_singular_value(jacobian)


@dataclass(frozen=True, slots=True)
class TripletInstruction:
    """One phase-addressed reversible instruction with an explicit drift budget."""

    address: int
    transform: Callable[[Quaternion, PhaseSnapshot], Quaternion]
    contract: DriftContract = DriftContract()
    phase_advance_rad: float = 0.0
    phase_window: tuple[float, float] | None = None
    label: str = "instruction"

    def __post_init__(self) -> None:
        if type(self.address) is not int or self.address < 0:
            raise ValueError("instruction address must be a non-negative integer")
        if not callable(self.transform):
            raise TypeError("transform must be callable")
        if not isinstance(self.contract, DriftContract):
            raise TypeError("contract must be a DriftContract")
        advance = float(self.phase_advance_rad)
        if not math.isfinite(advance) or advance < 0.0:
            raise ValueError("phase_advance_rad must be finite and non-negative")
        object.__setattr__(self, "phase_advance_rad", advance)
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("instruction label must be non-empty")
        if self.phase_window is not None:
            if len(self.phase_window) != 2:
                raise ValueError("phase_window must contain start and end")
            start, end = (float(v) for v in self.phase_window)
            if not all(math.isfinite(v) and 0.0 <= v < _TAU for v in (start, end)):
                raise ValueError("phase window endpoints must be in [0, 2*pi)")
            object.__setattr__(self, "phase_window", (start, end))

    def accepts_phase(self, phase_rad: float) -> bool:
        if self.phase_window is None:
            return True
        start, end = self.phase_window
        if start <= end:
            return start <= phase_rad <= end
        return phase_rad >= start or phase_rad <= end


class QuaternionOpcode(str, Enum):
    """Closed set of built-in operators accepted by TripletProgram bytecode."""

    IDENTITY = "IDENTITY"
    COLLAPSE = "COLLAPSE"
    CONSTANT = "CONSTANT"
    CONJUGATE = "CONJUGATE"
    LEFT_MULTIPLY = "LEFT_MULTIPLY"
    RIGHT_MULTIPLY = "RIGHT_MULTIPLY"
    PHASE_LEFT = "PHASE_LEFT"
    PHASE_RIGHT = "PHASE_RIGHT"
    SCALAR_PHASE = "SCALAR_PHASE"
    HEMISPHERE_SELECT = "HEMISPHERE_SELECT"


_PROGRAM_VERSION = "triplet-0.1"
_MAX_PROGRAM_BYTES = 1_000_000
_MAX_PROGRAM_INSTRUCTIONS = 4096
class BranchAmbiguityError(ValueError):
    """A discrete instruction boundary is too close for reliable selection."""


_PHASE_OPCODES = frozenset({
    QuaternionOpcode.PHASE_LEFT,
    QuaternionOpcode.PHASE_RIGHT,
    QuaternionOpcode.SCALAR_PHASE,
})


def _unit_tuple(values: Sequence[float], name: str, expected_length: int) -> tuple[float, ...]:
    if not isinstance(values, (tuple, list)) or len(values) != expected_length:
        raise ValueError(f"{name} must contain exactly {expected_length} numbers")
    converted = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in converted):
        raise ValueError(f"{name} values must be finite")
    norm = math.sqrt(sum(value * value for value in converted))
    if norm <= 1e-15:
        raise ValueError(f"{name} cannot be the zero vector")
    return tuple(value / norm for value in converted)


def _unit_quaternion_tuple(values: Sequence[float], name: str) -> tuple[float, float, float, float]:
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        raise ValueError(f"{name} must contain exactly four numbers")
    try:
        quaternion = Quaternion(*(float(value) for value in values)).require_unit()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite unit quaternion") from exc
    return quaternion.w, quaternion.x, quaternion.y, quaternion.z


def _json_no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class ProgramInstruction:
    """Declarative, serializable instruction; no embedded executable code."""

    address: int
    opcode: QuaternionOpcode
    constant: tuple[float, float, float, float] | None = None
    alternate: tuple[float, float, float, float] | None = None
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    gain_rad: float = 0.0
    branch_guard_abs_w: float | None = None
    contract: DriftContract = DriftContract()
    phase_advance_rad: float = 0.0
    phase_window: tuple[float, float] | None = None
    label: str = "instruction"

    def __post_init__(self) -> None:
        if type(self.address) is not int or self.address < 0:
            raise ValueError("instruction address must be a non-negative integer")
        try:
            opcode = QuaternionOpcode(self.opcode)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unknown Triplet opcode: {self.opcode!r}") from exc
        object.__setattr__(self, "opcode", opcode)

        needs_constant = opcode in {
            QuaternionOpcode.CONSTANT,
            QuaternionOpcode.LEFT_MULTIPLY,
            QuaternionOpcode.RIGHT_MULTIPLY,
            QuaternionOpcode.HEMISPHERE_SELECT,
        }
        needs_alternate = opcode is QuaternionOpcode.HEMISPHERE_SELECT
        if needs_constant and self.constant is None:
            raise ValueError(f"{opcode.value} requires a unit quaternion constant")
        if not needs_constant and self.constant is not None:
            raise ValueError(f"{opcode.value} does not accept a constant")
        if needs_alternate and self.alternate is None:
            raise ValueError("HEMISPHERE_SELECT requires an alternate quaternion")
        if not needs_alternate and self.alternate is not None:
            raise ValueError(f"{opcode.value} does not accept an alternate quaternion")

        if self.constant is not None:
            object.__setattr__(
                self, "constant", _unit_quaternion_tuple(self.constant, "constant")
            )
        if self.alternate is not None:
            object.__setattr__(
                self, "alternate", _unit_quaternion_tuple(self.alternate, "alternate")
            )

        axis_needed = opcode in _PHASE_OPCODES
        if axis_needed:
            axis = _unit_tuple(self.axis, "axis", 3)
            object.__setattr__(self, "axis", axis)
        else:
            if not isinstance(self.axis, (tuple, list)) or len(self.axis) != 3:
                raise ValueError("axis must contain exactly three numbers")
            axis = tuple(float(value) for value in self.axis)
            if not all(math.isfinite(value) for value in axis):
                raise ValueError("axis values must be finite")
            object.__setattr__(self, "axis", axis)
            if axis != (0.0, 0.0, 1.0) or float(self.gain_rad) != 0.0:
                raise ValueError(f"{opcode.value} does not accept axis or gain_rad")

        gain = float(self.gain_rad)
        if not math.isfinite(gain):
            raise ValueError("gain_rad must be finite")
        object.__setattr__(self, "gain_rad", gain)
        if not isinstance(self.contract, DriftContract):
            raise TypeError("contract must be a DriftContract")
        if (
            opcode is QuaternionOpcode.HEMISPHERE_SELECT
            and self.contract.metric is not QuaternionMetric.S3
        ):
            raise ValueError("HEMISPHERE_SELECT is sign-sensitive and requires an S3 drift contract")
        # For S3 geodesic uncertainty e, the exact worst-case change in any
        # quaternion coordinate is the chord length 2*sin(e/2).
        minimum_guard = 2.0 * math.sin(self.contract.max_input_error_rad / 2.0)
        no_branch_bound = math.pi / 3.0
        if opcode is QuaternionOpcode.HEMISPHERE_SELECT and minimum_guard >= 1.0:
            raise ValueError(
                f"hemisphere selection cannot be bounded for input error >= {no_branch_bound} radians"
            )
        if self.branch_guard_abs_w is None:
            guard = minimum_guard if opcode is QuaternionOpcode.HEMISPHERE_SELECT else 0.0
        else:
            guard = float(self.branch_guard_abs_w)
        if not math.isfinite(guard) or not 0.0 <= guard < 1.0:
            raise ValueError("branch_guard_abs_w must be finite and in [0, 1)")
        if opcode is not QuaternionOpcode.HEMISPHERE_SELECT and guard != 0.0:
            raise ValueError(f"{opcode.value} does not accept branch_guard_abs_w")
        if opcode is QuaternionOpcode.HEMISPHERE_SELECT and guard + 1e-15 < minimum_guard:
            raise ValueError(
                "branch guard must cover the quaternion scalar uncertainty implied by max_input_error_rad"
            )
        object.__setattr__(self, "branch_guard_abs_w", guard)

        advance = float(self.phase_advance_rad)
        if not math.isfinite(advance) or advance < 0.0:
            raise ValueError("phase_advance_rad must be finite and non-negative")
        object.__setattr__(self, "phase_advance_rad", advance)
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("label must be a non-empty string")

        if self.phase_window is not None:
            if not isinstance(self.phase_window, (tuple, list)) or len(self.phase_window) != 2:
                raise ValueError("phase_window must contain start and end")
            start, end = (float(value) for value in self.phase_window)
            if not all(math.isfinite(value) and 0.0 <= value < _TAU for value in (start, end)):
                raise ValueError("phase window endpoints must be in [0, 2*pi)")
            object.__setattr__(self, "phase_window", (start, end))

    def accepts_phase(self, phase_rad: float) -> bool:
        if self.phase_window is None:
            return True
        start, end = self.phase_window
        if start <= end:
            return start <= phase_rad <= end
        return phase_rad >= start or phase_rad <= end

    def apply(self, value: Quaternion, phase: PhaseSnapshot) -> Quaternion:
        """Apply this built-in F; every opcode returns a unit quaternion."""
        value.require_unit()
        opcode = self.opcode
        if opcode is QuaternionOpcode.IDENTITY:
            return value
        if opcode is QuaternionOpcode.COLLAPSE:
            return Quaternion.identity()
        if opcode is QuaternionOpcode.CONSTANT:
            return Quaternion(*self.constant)  # type: ignore[arg-type]
        if opcode is QuaternionOpcode.CONJUGATE:
            return value.conjugate()
        if opcode is QuaternionOpcode.LEFT_MULTIPLY:
            return Quaternion(*self.constant).multiply(value)  # type: ignore[arg-type]
        if opcode is QuaternionOpcode.RIGHT_MULTIPLY:
            return value.multiply(Quaternion(*self.constant))  # type: ignore[arg-type]
        if opcode in _PHASE_OPCODES:
            unwrapped_phase = phase.epoch * _TAU + phase.phase_rad
            if not math.isfinite(unwrapped_phase):
                raise OverflowError("unwrapped instruction phase exceeded finite range")
            rotation = Quaternion.from_rotation_vector(
                tuple(component * self.gain_rad * unwrapped_phase for component in self.axis)
            )
            if opcode is QuaternionOpcode.PHASE_LEFT:
                return rotation.multiply(value).normalized()
            if opcode is QuaternionOpcode.PHASE_RIGHT:
                return value.multiply(rotation).normalized()
            scalar_rotation = Quaternion.from_rotation_vector(
                tuple(component * self.gain_rad * value.w for component in self.axis)
            )
            return value.multiply(scalar_rotation).normalized()
        if opcode is QuaternionOpcode.HEMISPHERE_SELECT:
            if abs(value.w) <= self.branch_guard_abs_w and self.branch_guard_abs_w > 0.0:
                raise BranchAmbiguityError(
                    "hemisphere branch is inside its declared guard region"
                )
            selected = self.constant if value.w >= 0.0 else self.alternate
            return Quaternion(*selected)  # type: ignore[arg-type]
        raise AssertionError("unreachable Triplet opcode")

    def compile(self) -> TripletInstruction:
        """Compile to the callable reference interpreter with immutable context."""
        return TripletInstruction(
            address=self.address,
            transform=lambda value, phase: self.apply(value, phase),
            contract=self.contract,
            phase_advance_rad=self.phase_advance_rad,
            phase_window=self.phase_window,
            label=self.label,
        )

    def to_dict(self) -> dict:
        data = {
            "address": self.address,
            "opcode": self.opcode.value,
            "axis": list(self.axis),
            "gain_rad": self.gain_rad,
            "branch_guard_abs_w": self.branch_guard_abs_w,
            "phase_advance_rad": self.phase_advance_rad,
            "contract": {
                name: getattr(self.contract, name)
                for name in DriftContract.__dataclass_fields__
            },
            "label": self.label,
        }
        if self.constant is not None:
            data["constant"] = list(self.constant)
        if self.alternate is not None:
            data["alternate"] = list(self.alternate)
        if self.phase_window is not None:
            data["phase_window"] = list(self.phase_window)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ProgramInstruction":
        if not isinstance(data, dict):
            raise ValueError("each program instruction must be a JSON object")
        allowed = {
            "address", "opcode", "constant", "alternate", "axis", "gain_rad",
            "branch_guard_abs_w", "contract", "phase_advance_rad", "phase_window",
            "label",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown instruction fields: {sorted(unknown)}")
        required = {"address", "opcode"}
        missing = required - set(data)
        if missing:
            raise ValueError(f"missing instruction fields: {sorted(missing)}")
        contract_data = data.get("contract", {})
        if not isinstance(contract_data, dict):
            raise ValueError("contract must be a JSON object")
        contract_fields = set(DriftContract.__dataclass_fields__)
        extra_contract = set(contract_data) - contract_fields
        if extra_contract:
            raise ValueError(f"unknown drift-contract fields: {sorted(extra_contract)}")
        contract = DriftContract(**contract_data)
        kwargs = dict(data)
        kwargs["contract"] = contract
        for field, expected_length in (
            ("constant", 4), ("alternate", 4), ("axis", 3), ("phase_window", 2)
        ):
            if field in kwargs:
                value = kwargs[field]
                if not isinstance(value, (list, tuple)) or len(value) != expected_length:
                    raise ValueError(f"{field} must be an array of length {expected_length}")
                kwargs[field] = tuple(value)
        return cls(**kwargs)


@dataclass(frozen=True, slots=True)
class TripletProgram:
    """Versioned deterministic JSON program for the continuous Triplet backend."""

    instructions: tuple[ProgramInstruction, ...]
    version: str = _PROGRAM_VERSION

    def __post_init__(self) -> None:
        instructions = tuple(self.instructions)
        if len(instructions) > _MAX_PROGRAM_INSTRUCTIONS:
            raise ValueError(f"program exceeds {_MAX_PROGRAM_INSTRUCTIONS} instructions")
        if any(not isinstance(item, ProgramInstruction) for item in instructions):
            raise TypeError("instructions must contain ProgramInstruction values")
        addresses = [item.address for item in instructions]
        if len(addresses) != len(set(addresses)):
            raise ValueError("program instruction addresses must be unique")
        if self.version != _PROGRAM_VERSION:
            raise ValueError(f"unsupported Triplet program version: {self.version!r}")
        object.__setattr__(self, "instructions", instructions)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "instructions": [instruction.to_dict() for instruction in self.instructions],
        }

    def to_json(self) -> str:
        """Canonical JSON representation suitable for hashing and replay."""
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )

    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_json(cls, source: str) -> "TripletProgram":
        if not isinstance(source, str):
            raise TypeError("program source must be a string")
        if len(source.encode("utf-8")) > _MAX_PROGRAM_BYTES:
            raise ValueError("program JSON exceeds the size limit")
        try:
            data = json.loads(source, object_pairs_hook=_json_no_duplicate_keys)
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError("invalid Triplet program JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("Triplet program must be a JSON object")
        unknown = set(data) - {"version", "instructions"}
        if unknown:
            raise ValueError(f"unknown program fields: {sorted(unknown)}")
        if data.get("version") != _PROGRAM_VERSION:
            raise ValueError(f"unsupported Triplet program version: {data.get('version')!r}")
        instructions_data = data.get("instructions")
        if not isinstance(instructions_data, list):
            raise ValueError("program instructions must be a JSON array")
        instructions = tuple(ProgramInstruction.from_dict(item) for item in instructions_data)
        return cls(instructions=instructions, version=data["version"])

    def compile(self) -> TripletInterpreter:
        return TripletInterpreter(tuple(item.compile() for item in self.instructions))

    def execute(
        self,
        initial_state: tuple[Quaternion, Quaternion],
        clock: PhaseClock,
        *,
        initial_error_bound_rad: float = 0.0,
        quality_sufficient: bool = True,
    ) -> ExecutionTrace:
        trace = self.compile().execute(
            initial_state, clock,
            initial_error_bound_rad=initial_error_bound_rad,
            quality_sufficient=quality_sufficient,
        )
        return ExecutionTrace(
            trace.initial_state, trace.final_state, trace.steps, trace.status,
            trace.initial_unwrapped_phase_rad, trace.final_unwrapped_phase_rad,
            self.digest(),
        )

    def reverse(
        self, trace: ExecutionTrace, *, clock: PhaseClock | None = None
    ) -> tuple[Quaternion, Quaternion]:
        if trace.program_digest != self.digest():
            raise ValueError("execution trace does not belong to this program")
        expected_addresses = tuple(item.address for item in self.instructions)
        actual_addresses = tuple(step.instruction.address for step in trace.steps)
        if actual_addresses != expected_addresses[:len(actual_addresses)]:
            raise ValueError("execution trace does not belong to this program prefix")
        return TripletInterpreter.reverse(trace, clock=clock)


@dataclass(frozen=True, slots=True)
class ExecutionStep:
    instruction: TripletInstruction
    phase: PhaseSnapshot
    before: tuple[Quaternion, Quaternion]
    after: tuple[Quaternion, Quaternion]
    input_error_bound_rad: float
    predicted_error_bound_rad: float


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    initial_state: tuple[Quaternion, Quaternion]
    final_state: tuple[Quaternion, Quaternion]
    steps: tuple[ExecutionStep, ...]
    status: ReturnStatus
    initial_unwrapped_phase_rad: float
    final_unwrapped_phase_rad: float
    program_digest: str | None = None


class TripletInterpreter:
    """Reference interpreter for a sequence of phase-addressed Feistel rounds."""

    def __init__(self, instructions: Sequence[TripletInstruction]):
        self.instructions = tuple(instructions)
        addresses = [item.address for item in self.instructions]
        if len(addresses) != len(set(addresses)):
            raise ValueError("instruction addresses must be unique")

    def execute(
        self,
        initial_state: tuple[Quaternion, Quaternion],
        clock: PhaseClock,
        *,
        initial_error_bound_rad: float = 0.0,
        quality_sufficient: bool = True,
    ) -> ExecutionTrace:
        if len(initial_state) != 2:
            raise ValueError("Triplet state must contain exactly two registers")
        left, right = initial_state
        left.require_unit()
        right.require_unit()
        error = float(initial_error_bound_rad)
        if not math.isfinite(error) or error < 0.0:
            raise ValueError("initial error bound must be finite and non-negative")
        original = (left, right)
        initial_phase = clock.unwrapped_phase_rad
        steps: list[ExecutionStep] = []
        status = ReturnStatus.ACCEPT

        for instruction in self.instructions:
            phase = clock.snapshot(instruction.address)
            if (
                not quality_sufficient
                or error > instruction.contract.max_input_error_rad
                or not instruction.accepts_phase(phase.phase_rad)
            ):
                status = ReturnStatus.DEFER
                break
            input_error = error
            predicted = instruction.contract.propagate(input_error)
            if predicted > instruction.contract.max_return_error_rad:
                status = ReturnStatus.DEFER
                break

            before = (left, right)

            def apply(value: Quaternion) -> Quaternion:
                result = instruction.transform(value, phase)
                if not isinstance(result, Quaternion):
                    raise TypeError("Triplet transform must return Quaternion")
                return result.require_unit()

            try:
                next_state = feistel_round(left, right, apply)
            except BranchAmbiguityError:
                status = ReturnStatus.DEFER
                break
            left, right = next_state
            error = predicted
            steps.append(ExecutionStep(
                instruction, phase, before, (left, right), input_error, predicted
            ))
            clock.advance(instruction.phase_advance_rad)

        return ExecutionTrace(
            original, (left, right), tuple(steps), status,
            initial_phase, clock.unwrapped_phase_rad
        )

    @staticmethod
    def reverse(
        trace: ExecutionTrace, *, clock: PhaseClock | None = None
    ) -> tuple[Quaternion, Quaternion]:
        """Uncompute with recorded phases; optionally restore the phase clock too."""
        left, right = trace.final_state
        for step in reversed(trace.steps):
            instruction, phase = step.instruction, step.phase

            def apply(value: Quaternion) -> Quaternion:
                result = instruction.transform(value, phase)
                if not isinstance(result, Quaternion):
                    raise TypeError("Triplet transform must return Quaternion")
                return result.require_unit()

            left, right = feistel_inverse(left, right, apply)
        if clock is not None:
            if not math.isclose(
                clock.unwrapped_phase_rad, trace.final_unwrapped_phase_rad,
                rel_tol=0.0, abs_tol=1e-12,
            ):
                raise ValueError("phase clock does not match the trace's final phase")
            clock.unwrapped_phase_rad = trace.initial_unwrapped_phase_rad
        return left, right


@dataclass(frozen=True, slots=True)
class TwoIInstruction:
    """An exact finite-group instruction addressed by the same phase clock."""

    address: int
    transform: Callable[[TwoIElement, PhaseSnapshot], TwoIElement]
    phase_advance_rad: float = 0.0
    phase_window: tuple[float, float] | None = None
    label: str = "2I-instruction"

    def __post_init__(self) -> None:
        if type(self.address) is not int or self.address < 0:
            raise ValueError("instruction address must be a non-negative integer")
        if not callable(self.transform):
            raise TypeError("transform must be callable")
        advance = float(self.phase_advance_rad)
        if not math.isfinite(advance) or advance < 0.0:
            raise ValueError("phase advance must be finite and non-negative")
        object.__setattr__(self, "phase_advance_rad", advance)
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("instruction label must be non-empty")
        if self.phase_window is not None:
            if len(self.phase_window) != 2:
                raise ValueError("phase_window must contain start and end")
            start, end = (float(v) for v in self.phase_window)
            if not all(math.isfinite(v) and 0.0 <= v < _TAU for v in (start, end)):
                raise ValueError("phase window endpoints must be in [0, 2*pi)")
            object.__setattr__(self, "phase_window", (start, end))

    def accepts_phase(self, phase_rad: float) -> bool:
        if self.phase_window is None:
            return True
        start, end = self.phase_window
        if start <= end:
            return start <= phase_rad <= end
        return phase_rad >= start or phase_rad <= end


@dataclass(frozen=True, slots=True)
class TwoIExecutionStep:
    instruction: TwoIInstruction
    phase: PhaseSnapshot
    before: tuple[TwoIElement, TwoIElement]
    after: tuple[TwoIElement, TwoIElement]


@dataclass(frozen=True, slots=True)
class TwoIExecutionTrace:
    initial_state: tuple[TwoIElement, TwoIElement]
    final_state: tuple[TwoIElement, TwoIElement]
    steps: tuple[TwoIExecutionStep, ...]
    status: ReturnStatus
    initial_unwrapped_phase_rad: float
    final_unwrapped_phase_rad: float


class TwoIInterpreter:
    """Phase-addressed exact interpreter over the 120-element group."""

    def __init__(self, instructions: Sequence[TwoIInstruction]):
        self.instructions = tuple(instructions)
        addresses = [item.address for item in self.instructions]
        if len(addresses) != len(set(addresses)):
            raise ValueError("instruction addresses must be unique")

    def execute(
        self,
        initial_state: tuple[TwoIElement, TwoIElement],
        clock: PhaseClock,
    ) -> TwoIExecutionTrace:
        if (
            len(initial_state) != 2
            or not all(isinstance(value, TwoIElement) for value in initial_state)
        ):
            raise TypeError("2I machine state must contain exactly two TwoIElement registers")
        left, right = initial_state
        initial_phase = clock.unwrapped_phase_rad
        steps: list[TwoIExecutionStep] = []
        status = ReturnStatus.ACCEPT

        for instruction in self.instructions:
            phase = clock.snapshot(instruction.address)
            if not instruction.accepts_phase(phase.phase_rad):
                status = ReturnStatus.DEFER
                break
            before = (left, right)

            def apply(value: TwoIElement) -> TwoIElement:
                result = instruction.transform(value, phase)
                if not isinstance(result, TwoIElement):
                    raise TypeError("2I transform must return TwoIElement")
                return result

            left, right = feistel_round(left, right, apply)
            steps.append(TwoIExecutionStep(
                instruction, phase, before, (left, right)
            ))
            clock.advance(instruction.phase_advance_rad)

        return TwoIExecutionTrace(
            initial_state, (left, right), tuple(steps), status,
            initial_phase, clock.unwrapped_phase_rad,
        )

    @staticmethod
    def reverse(
        trace: TwoIExecutionTrace, *, clock: PhaseClock | None = None
    ) -> tuple[TwoIElement, TwoIElement]:
        """Exactly uncompute the finite trace and optionally restore phase."""
        left, right = trace.final_state
        for step in reversed(trace.steps):
            instruction, phase = step.instruction, step.phase

            def apply(value: TwoIElement) -> TwoIElement:
                result = instruction.transform(value, phase)
                if not isinstance(result, TwoIElement):
                    raise TypeError("2I transform must return TwoIElement")
                return result

            left, right = feistel_inverse(left, right, apply)
        if clock is not None:
            if not math.isclose(
                clock.unwrapped_phase_rad, trace.final_unwrapped_phase_rad,
                rel_tol=0.0, abs_tol=1e-12,
            ):
                raise ValueError("phase clock does not match the trace's final phase")
            clock.unwrapped_phase_rad = trace.initial_unwrapped_phase_rad
        return left, right


_TWO_I_BRANCH_VERSION = "triplet-0.1-2i"


@dataclass(frozen=True, slots=True)
class TwoIBranchInstruction:
    """Read one Boolean input and choose one exact 2I group element."""

    address: int
    input_index: int
    when_false_index: int
    when_true_index: int
    label: str = "group-branch"

    def __post_init__(self) -> None:
        for name in ("address", "input_index"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("when_false_index", "when_true_index"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 120:
                raise ValueError(f"{name} must identify a 2I element in [0, 120)")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("branch instruction label must be non-empty")

    def to_dict(self) -> dict:
        return {
            "address": self.address,
            "input_index": self.input_index,
            "when_false_index": self.when_false_index,
            "when_true_index": self.when_true_index,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TwoIBranchInstruction":
        if not isinstance(data, dict):
            raise ValueError("each 2I branch instruction must be a JSON object")
        allowed = {
            "address", "input_index", "when_false_index", "when_true_index", "label"
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown 2I branch fields: {sorted(unknown)}")
        required = {"address", "input_index", "when_false_index", "when_true_index"}
        missing = required - set(data)
        if missing:
            raise ValueError(f"missing 2I branch fields: {sorted(missing)}")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class TwoIBranchEvaluation:
    """Exact selected group factors and their ordered product for one input."""

    input_bits: tuple[bool, ...]
    selected_elements: tuple[TwoIElement, ...]
    group_word: TwoIElement
    program_digest: str


@dataclass(frozen=True, slots=True)
class TwoIBranchExecutionTrace:
    """A Feistel round driven by a retained exact 2I branching-program result."""

    initial_state: tuple[TwoIElement, TwoIElement]
    final_state: tuple[TwoIElement, TwoIElement]
    evaluation: TwoIBranchEvaluation


@dataclass(frozen=True, slots=True)
class TwoIBranchProgram:
    """Straight-line branching program over the non-solvable binary icosahedral group.

    Each instruction selects one of two exact group elements from one Boolean
    input coordinate. The program output is the ordered non-commutative group
    product. That product can itself become the F transform in a Feistel round.
    """

    instructions: tuple[TwoIBranchInstruction, ...]
    version: str = _TWO_I_BRANCH_VERSION

    def __post_init__(self) -> None:
        instructions = tuple(self.instructions)
        if len(instructions) > _MAX_PROGRAM_INSTRUCTIONS:
            raise ValueError(f"2I branching program exceeds {_MAX_PROGRAM_INSTRUCTIONS} instructions")
        if any(not isinstance(item, TwoIBranchInstruction) for item in instructions):
            raise TypeError("instructions must contain TwoIBranchInstruction values")
        addresses = [item.address for item in instructions]
        if len(addresses) != len(set(addresses)):
            raise ValueError("2I branching-program addresses must be unique")
        if self.version != _TWO_I_BRANCH_VERSION:
            raise ValueError(f"unsupported 2I branching-program version: {self.version!r}")
        object.__setattr__(self, "instructions", instructions)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "instructions": [instruction.to_dict() for instruction in self.instructions],
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )

    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_json(cls, source: str) -> "TwoIBranchProgram":
        if not isinstance(source, str):
            raise TypeError("2I branching-program source must be a string")
        if len(source.encode("utf-8")) > _MAX_PROGRAM_BYTES:
            raise ValueError("2I branching-program JSON exceeds the size limit")
        try:
            data = json.loads(source, object_pairs_hook=_json_no_duplicate_keys)
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError("invalid 2I branching-program JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("2I branching program must be a JSON object")
        unknown = set(data) - {"version", "instructions"}
        if unknown:
            raise ValueError(f"unknown 2I branching-program fields: {sorted(unknown)}")
        if data.get("version") != _TWO_I_BRANCH_VERSION:
            raise ValueError(f"unsupported 2I branching-program version: {data.get('version')!r}")
        raw_instructions = data.get("instructions")
        if not isinstance(raw_instructions, list):
            raise ValueError("2I branching-program instructions must be a JSON array")
        return cls(
            tuple(TwoIBranchInstruction.from_dict(item) for item in raw_instructions),
            version=data["version"],
        )

    def evaluate(self, input_bits: Sequence[bool | int]) -> TwoIBranchEvaluation:
        if isinstance(input_bits, (str, bytes)) or not isinstance(input_bits, Sequence):
            raise TypeError("input_bits must be a sequence of Boolean values")
        bits: list[bool] = []
        for index, bit in enumerate(input_bits):
            if type(bit) is bool:
                bits.append(bit)
            elif type(bit) is int and bit in (0, 1):
                bits.append(bool(bit))
            else:
                raise ValueError(f"input bit {index} must be bool, 0, or 1")
        group = two_i_group()
        selected: list[TwoIElement] = []
        word = TwoIElement.identity()
        for instruction in self.instructions:
            if instruction.input_index >= len(bits):
                raise ValueError(
                    f"input bit {instruction.input_index} is missing for instruction {instruction.address}"
                )
            element_index = (
                instruction.when_true_index if bits[instruction.input_index]
                else instruction.when_false_index
            )
            element = group[element_index]
            selected.append(element)
            word = word.multiply(element)
        return TwoIBranchEvaluation(
            tuple(bits), tuple(selected), word, self.digest()
        )

    def execute_pair(
        self,
        initial_state: tuple[TwoIElement, TwoIElement],
        input_bits: Sequence[bool | int],
    ) -> TwoIBranchExecutionTrace:
        if (
            len(initial_state) != 2
            or not all(isinstance(value, TwoIElement) for value in initial_state)
        ):
            raise TypeError("2I Feistel state must contain exactly two TwoIElement registers")
        evaluation = self.evaluate(input_bits)
        # F is deliberately constant with respect to the right register.
        # The group-word result is input-dependent, but lossy as F(q)=word.
        # Feistel's retained register pair still makes the complete round bijective.
        transform = lambda _value: evaluation.group_word
        final_state = feistel_round(*initial_state, transform)
        return TwoIBranchExecutionTrace(initial_state, final_state, evaluation)

    def reverse_pair(
        self, trace: TwoIBranchExecutionTrace
    ) -> tuple[TwoIElement, TwoIElement]:
        if not isinstance(trace, TwoIBranchExecutionTrace):
            raise TypeError("trace must be a TwoIBranchExecutionTrace")
        if trace.evaluation.program_digest != self.digest():
            raise ValueError("2I branch trace does not belong to this program")
        verified = self.evaluate(trace.evaluation.input_bits)
        if verified != trace.evaluation:
            raise ValueError("2I branch trace input/evaluation record is inconsistent")
        transform = lambda _value: verified.group_word
        return feistel_inverse(*trace.final_state, transform)


def quaternion_pair_to_iq(
    state: Quaternion, *, channels: tuple[int, int] = (0, 1)
) -> tuple[tuple[int, complex], tuple[int, complex]]:
    """Expose one quaternion as two indexed complex channels without rescaling."""
    state.require_unit()
    if (
        len(channels) != 2 or any(type(v) is not int or v < 0 for v in channels)
        or channels[0] == channels[1]
    ):
        raise ValueError("channels must be two distinct non-negative integer IDs")
    first, second = state.to_iq_pair()
    return (channels[0], first), (channels[1], second)


__all__ = [
    "DriftContract", "ExecutionStep", "ExecutionTrace", "PhaseClock",
    "PhaseSnapshot", "Quaternion", "QuaternionLike", "ReturnAssessment",
    "PairReturnAssessment",
    "ReturnStatus", "TripletInstruction", "TripletInterpreter",
    "TwoIElement", "TwoIInstruction", "TwoIExecutionStep", "TwoIExecutionTrace",
    "TwoIInterpreter", "QuaternionMetric", "TwoIBranchInstruction", "TwoIBranchEvaluation",
    "TwoIBranchExecutionTrace", "TwoIBranchProgram", "QuaternionOpcode",
    "ProgramInstruction", "TripletProgram", "BranchAmbiguityError",
    "VibrationInnovation", "assess_return", "assess_pair_return",
    "derive_innovation",
    "derive_innovation_from_feature_frame", "estimate_local_amplification",
    "estimate_feistel_round_amplification",
    "feistel_inverse", "feistel_round",
    "quaternion_pair_to_iq", "two_i_group", "two_i_multiplication_table",
]
