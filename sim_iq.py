"""Tier 0: Deterministic complex-baseband IQ localhost bus (sim.iq).

Simulates linear physical wave superposition across independent emitters:
    y[t] = sum_k (h_k * exp(j * phase_offset_k) * x_k[t]) + n[t]
where n[t] is complex additive white Gaussian noise (AWGN).
"""

from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass
from typing import Any

from .address_space import AddressDomain, PhysicalObservation, now_monotonic_ns


@dataclass(frozen=True)
class ChannelImpairments:
    """Physical channel parameters for one emitter-to-receiver path."""

    gain: float = 1.0
    phase_offset_rad: float = 0.0
    multipath_echo_gain: float = 0.0
    multipath_echo_phase_rad: float = 0.0


@dataclass(frozen=True)
class EmitterBurst:
    """One emitter's complex IQ excitation at a given symbol tick."""

    source_id: str
    symbol_tick: int
    sample: complex
    channel: ChannelImpairments = ChannelImpairments()


class SimIQBus:
    """Shared complex baseband wave medium on localhost (domain: sim.iq)."""

    def __init__(
        self,
        *,
        domain_name: str = "sim.iq",
        carrier_hz: float = 18_000.0,
        sample_rate_hz: float = 48_000.0,
        noise_std: float = 0.0,
        seed: int | None = 42,
    ) -> None:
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

    def excite(self, burst: EmitterBurst) -> None:
        """Stage a complex IQ burst into the physical medium (stage: dispatched)."""
        self._bursts.setdefault(burst.symbol_tick, []).append(burst)

    def calibrate(self, probes: int = 64) -> dict[str, Any]:
        """Measure empty-channel noise floor without altering staged bursts."""
        cal_rng = random.Random(0)
        if self.noise_std == 0.0:
            avg_power = 0.0
        else:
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
            "estimated_noise_power": round(avg_power, 9),
        }

    def observe(self, symbol_tick: int) -> PhysicalObservation:
        """Superpose all bursts at symbol_tick and return raw IQ observation."""
        bursts = self._bursts.get(symbol_tick, [])
        composite = 0j
        sources: list[str] = []

        for burst in bursts:
            ch = burst.channel
            direct = ch.gain * cmath.exp(1j * ch.phase_offset_rad) * burst.sample
            echo = (
                ch.multipath_echo_gain
                * cmath.exp(1j * ch.multipath_echo_phase_rad)
                * self._previous_composite
            )
            composite += direct + echo
            sources.append(burst.source_id)

        if self.noise_std > 0.0:
            noise = complex(
                self._rng.gauss(0.0, self.noise_std),
                self._rng.gauss(0.0, self.noise_std),
            )
            composite += noise

        self._previous_composite = composite
        mag = abs(composite)
        phase = math.atan2(composite.imag, composite.real) if mag > 0.0 else 0.0

        return PhysicalObservation(
            domain=self.domain.name,
            symbol_tick=symbol_tick,
            monotonic_ns=now_monotonic_ns(),
            raw_i=composite.real,
            raw_q=composite.imag,
            phase_rad=phase,
            magnitude=mag,
            contributing_sources=tuple(sorted(sources)),
            metadata={"burst_count": len(bursts), "noise_std": self.noise_std},
        )
