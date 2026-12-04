"""Tier 0 deterministic complex-baseband IQ localhost bus (sim.iq).

For each observed tick, the simulator applies direct paths, optional one-tick
echoes and complex additive Gaussian noise. This is a software model, not
physical hardware.
"""

from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass
from typing import Any

from .address_space import AddressDomain, PhysicalObservation, now_monotonic_ns


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True, slots=True)
class ChannelImpairments:
    """Per-emitter channel parameters."""

    gain: float = 1.0
    phase_offset_rad: float = 0.0
    multipath_echo_gain: float = 0.0
    multipath_echo_phase_rad: float = 0.0

    def __post_init__(self) -> None:
        for name in ("gain", "multipath_echo_gain"):
            value = _finite(getattr(self, name), name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)
        for name in ("phase_offset_rad", "multipath_echo_phase_rad"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class EmitterBurst:
    """One emitter's complex IQ excitation at a given symbol tick."""

    source_id: str
    symbol_tick: int
    sample: complex
    channel: ChannelImpairments = ChannelImpairments()

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id must be non-empty")
        if type(self.symbol_tick) is not int or self.symbol_tick < 0:
            raise ValueError("symbol_tick must be a non-negative integer")
        sample = complex(self.sample)
        if not (math.isfinite(sample.real) and math.isfinite(sample.imag)):
            raise ValueError("sample must have finite real and imaginary parts")
        object.__setattr__(self, "sample", sample)
        if not isinstance(self.channel, ChannelImpairments):
            raise TypeError("channel must be ChannelImpairments")


class SimIQBus:
    """Shared complex-baseband wave medium, suitable for Tier 0 testing."""

    def __init__(
        self,
        *,
        domain_name: str = "sim.iq",
        carrier_hz: float = 18_000.0,
        sample_rate_hz: float = 48_000.0,
        noise_std: float = 0.0,
        seed: int | None = 42,
    ) -> None:
        noise_std = _finite(noise_std, "noise_std")
        if noise_std < 0.0:
            raise ValueError("noise_std must be non-negative")
        self.domain = AddressDomain(
            name=domain_name,
            medium="software-complex-baseband",
            carrier_hz=carrier_hz,
            sample_rate_hz=sample_rate_hz,
            description="Deterministic localhost IQ superposition bus with AWGN and phase drift",
        )
        self.noise_std = noise_std
        self._rng = random.Random(seed)
        self._bursts: dict[int, list[EmitterBurst]] = {}
        self._previous_composite: complex = 0j
        self._last_observed_tick = -1

    @property
    def last_observed_tick(self) -> int:
        return self._last_observed_tick

    def excite(self, burst: EmitterBurst) -> None:
        """Stage an excitation; an already-observed tick cannot be changed."""
        if burst.symbol_tick <= self._last_observed_tick:
            raise ValueError("cannot add an excitation at or before the last observed tick")
        self._bursts.setdefault(burst.symbol_tick, []).append(burst)

    def calibrate(self, probes: int = 64) -> dict[str, Any]:
        """Return a reproducible empty-channel noise-floor estimate."""
        if type(probes) is not int or probes < 1:
            raise ValueError("probes must be a positive integer")
        cal_rng = random.Random(0)
        powers = []
        for _ in range(probes):
            ni = cal_rng.gauss(0.0, self.noise_std)
            nq = cal_rng.gauss(0.0, self.noise_std)
            powers.append(ni * ni + nq * nq)
        avg_power = sum(powers) / len(powers)
        return {
            "domain": self.domain.name,
            "carrier_hz": self.domain.carrier_hz,
            "sample_rate_hz": self.domain.sample_rate_hz,
            "configured_noise_std": self.noise_std,
            "estimated_noise_power": round(avg_power, 12),
            "probes": probes,
        }

    def observe(self, symbol_tick: int) -> PhysicalObservation:
        """Observe each tick exactly once and in increasing order."""
        if type(symbol_tick) is not int or symbol_tick < 0:
            raise ValueError("symbol_tick must be a non-negative integer")
        if symbol_tick <= self._last_observed_tick:
            raise ValueError("symbol ticks must be observed once in strictly increasing order")
        if any(staged_tick < symbol_tick for staged_tick in self._bursts):
            raise ValueError("cannot skip a tick that already has staged emitter bursts")
        if self._last_observed_tick >= 0 and symbol_tick != self._last_observed_tick + 1:
            raise ValueError("simulated symbol ticks must be contiguous; gaps need explicit samples")

        bursts = self._bursts.pop(symbol_tick, [])
        composite = 0j
        source_ids: set[str] = set()
        for burst in bursts:
            channel = burst.channel
            direct = channel.gain * cmath.exp(1j * channel.phase_offset_rad) * burst.sample
            echo = (
                channel.multipath_echo_gain
                * cmath.exp(1j * channel.multipath_echo_phase_rad)
                * self._previous_composite
            )
            composite += direct + echo
            source_ids.add(burst.source_id)

        if self.noise_std:
            composite += complex(
                self._rng.gauss(0.0, self.noise_std),
                self._rng.gauss(0.0, self.noise_std),
            )

        self._previous_composite = composite
        self._last_observed_tick = symbol_tick
        magnitude = abs(composite)
        phase = cmath.phase(composite) if magnitude else 0.0
        return PhysicalObservation(
            domain=self.domain.name,
            symbol_tick=symbol_tick,
            monotonic_ns=now_monotonic_ns(),
            raw_i=composite.real,
            raw_q=composite.imag,
            phase_rad=phase,
            magnitude=magnitude,
            contributing_sources=tuple(sorted(source_ids)),
            metadata={
                "burst_count": len(bursts),
                "distinct_source_count": len(source_ids),
                "noise_std": self.noise_std,
                "simulator": "sim.iq.v1",
            },
        )
