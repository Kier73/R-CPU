"""Virtual localhost address space for physical compute substrates."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AddressDomain:
    """Identifies one addressable physical signal domain on localhost."""

    name: str
    medium: str
    carrier_hz: float
    sample_rate_hz: float
    description: str = ""


@dataclass(frozen=True)
class PhysicalObservation:
    """Raw observation captured from a physical substrate (stage: returned).

    A PhysicalObservation never implies authorization or VM state mutation.
    """

    domain: str
    symbol_tick: int
    monotonic_ns: int
    raw_i: float
    raw_q: float
    phase_rad: float
    magnitude: float
    contributing_sources: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def complex_sample(self) -> complex:
        return complex(self.raw_i, self.raw_q)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "symbol_tick": self.symbol_tick,
            "monotonic_ns": self.monotonic_ns,
            "raw_i": round(self.raw_i, 9),
            "raw_q": round(self.raw_q, 9),
            "phase_rad": round(self.phase_rad, 9),
            "magnitude": round(self.magnitude, 9),
            "contributing_sources": list(self.contributing_sources),
            "metadata": self.metadata,
        }

    def digest(self) -> str:
        return sha256_digest(self.to_dict())


class PhysicalSubstrate(Protocol):
    """Unified interface implemented by every R-CPU physical domain driver."""

    domain: AddressDomain

    def calibrate(self) -> dict[str, Any]: ...
    def observe(self, symbol_tick: int) -> PhysicalObservation: ...


class LocalhostAddressSpace:
    """Registry mapping physical signal domains to virtual localhost addresses."""

    def __init__(self) -> None:
        self._substrates: dict[str, PhysicalSubstrate] = {}

    def mount(self, substrate: PhysicalSubstrate) -> None:
        name = substrate.domain.name
        if name in self._substrates:
            raise ValueError(f"Address domain already mounted: {name}")
        self._substrates[name] = substrate

    def resolve(self, domain_name: str) -> PhysicalSubstrate:
        if domain_name not in self._substrates:
            raise KeyError(f"Unknown R-CPU address domain: {domain_name}")
        return self._substrates[domain_name]

    def list_domains(self) -> tuple[AddressDomain, ...]:
        return tuple(s.domain for s in self._substrates.values())

    def calibrate_all(self) -> dict[str, dict[str, Any]]:
        return {
            name: substrate.calibrate()
            for name, substrate in sorted(self._substrates.items())
        }


def now_monotonic_ns() -> int:
    return time.monotonic_ns()
