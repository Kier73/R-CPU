"""Addressable physical domains and immutable observation envelopes."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Protocol


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _finite_number(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class AddressDomain:
    """Identity and nominal sampling geometry of one physical signal domain."""

    name: str
    medium: str
    carrier_hz: float
    sample_rate_hz: float
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("domain name must be non-empty")
        if not isinstance(self.medium, str) or not self.medium.strip():
            raise ValueError("domain medium must be non-empty")
        carrier = _finite_number(self.carrier_hz, "carrier_hz")
        sample_rate = _finite_number(self.sample_rate_hz, "sample_rate_hz")
        if carrier < 0.0:
            raise ValueError("carrier_hz must be non-negative")
        if sample_rate <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        object.__setattr__(self, "carrier_hz", carrier)
        object.__setattr__(self, "sample_rate_hz", sample_rate)


@dataclass(frozen=True, slots=True)
class PhysicalObservation:
    """A returned measurement. It is evidence, never authorization or VM state."""

    domain: str
    symbol_tick: int
    monotonic_ns: int
    raw_i: float
    raw_q: float
    phase_rad: float
    magnitude: float
    contributing_sources: tuple[str, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    uncertainty_radius: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("observation domain must be non-empty")
        if type(self.symbol_tick) is not int or self.symbol_tick < 0:
            raise ValueError("symbol_tick must be a non-negative integer")
        if type(self.monotonic_ns) is not int or self.monotonic_ns < 0:
            raise ValueError("monotonic_ns must be a non-negative integer")

        values = {
            "raw_i": _finite_number(self.raw_i, "raw_i"),
            "raw_q": _finite_number(self.raw_q, "raw_q"),
            "phase_rad": _finite_number(self.phase_rad, "phase_rad"),
            "magnitude": _finite_number(self.magnitude, "magnitude"),
        }
        actual_magnitude = math.hypot(values["raw_i"], values["raw_q"])
        tolerance = 1e-7 * max(1.0, actual_magnitude)
        if values["magnitude"] < 0.0 or abs(values["magnitude"] - actual_magnitude) > tolerance:
            raise ValueError("magnitude must agree with raw_i/raw_q")
        expected_phase = math.atan2(values["raw_q"], values["raw_i"]) if actual_magnitude else 0.0
        phase_error = math.atan2(
            math.sin(values["phase_rad"] - expected_phase),
            math.cos(values["phase_rad"] - expected_phase),
        )
        if abs(phase_error) > 1e-7:
            raise ValueError("phase_rad must agree with raw_i/raw_q")
        uncertainty = _finite_number(self.uncertainty_radius, "uncertainty_radius")
        if uncertainty < 0.0:
            raise ValueError("uncertainty_radius must be non-negative")
        object.__setattr__(self, "uncertainty_radius", uncertainty)
        for name, value in values.items():
            object.__setattr__(self, name, value)

        if isinstance(self.contributing_sources, (str, bytes)):
            raise ValueError("contributing_sources must be a sequence of source labels")
        sources = tuple(self.contributing_sources)
        if any(not isinstance(source, str) or not source.strip() for source in sources):
            raise ValueError("contributing_sources must contain non-empty source labels")
        object.__setattr__(self, "contributing_sources", sources)

        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a JSON object")
        metadata_copy = json.loads(canonical_json(dict(self.metadata)))
        object.__setattr__(self, "metadata", _freeze_json(metadata_copy))

    @property
    def complex_sample(self) -> complex:
        return complex(self.raw_i, self.raw_q)

    @property
    def distinct_sources(self) -> tuple[str, ...]:
        """Distinct labels only; labels are not cryptographic identities."""
        return tuple(sorted(set(self.contributing_sources)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "symbol_tick": self.symbol_tick,
            "monotonic_ns": self.monotonic_ns,
            "raw_i": round(self.raw_i, 12),
            "raw_q": round(self.raw_q, 12),
            "phase_rad": round(self.phase_rad, 12),
            "magnitude": round(self.magnitude, 12),
            "uncertainty_radius": round(self.uncertainty_radius, 12),
            "contributing_sources": list(self.contributing_sources),
            "metadata": _thaw_json(self.metadata),
        }

    def digest(self) -> str:
        return sha256_digest(self.to_dict())


class PhysicalSubstrate(Protocol):
    """Interface implemented by each R-CPU physical-domain driver."""

    domain: AddressDomain

    def calibrate(self) -> dict[str, Any]: ...
    def observe(self, symbol_tick: int) -> PhysicalObservation: ...


class LocalhostAddressSpace:
    """Registry mapping physical signal domains to local virtual addresses."""

    def __init__(self) -> None:
        self._substrates: dict[str, PhysicalSubstrate] = {}

    def mount(self, substrate: PhysicalSubstrate) -> None:
        domain = getattr(substrate, "domain", None)
        if not isinstance(domain, AddressDomain):
            raise TypeError("substrate must expose an AddressDomain")
        if not callable(getattr(substrate, "calibrate", None)) or not callable(
            getattr(substrate, "observe", None)
        ):
            raise TypeError("substrate must implement calibrate() and observe()")
        if domain.name in self._substrates:
            raise ValueError(f"Address domain already mounted: {domain.name}")
        self._substrates[domain.name] = substrate

    def resolve(self, domain_name: str) -> PhysicalSubstrate:
        try:
            return self._substrates[domain_name]
        except KeyError as exc:
            raise KeyError(f"Unknown R-CPU address domain: {domain_name}") from exc

    def list_domains(self) -> tuple[AddressDomain, ...]:
        return tuple(substrate.domain for substrate in self._substrates.values())

    def calibrate_all(self) -> dict[str, dict[str, Any]]:
        return {
            name: substrate.calibrate()
            for name, substrate in sorted(self._substrates.items())
        }


def now_monotonic_ns() -> int:
    return time.monotonic_ns()
