"""Tier 0 deterministic complex-baseband IQ localhost bus (sim.iq).

For each observed tick, the simulator applies medium gain/phase state (with
optional per-tick drift), direct emitter paths, one-tick multipath echoes
(both per-burst and medium-level, persisting across silent ticks), and complex
additive Gaussian noise. Observations report a conservative noise-derived
uncertainty radius. This is a software model, not physical hardware.
"""

from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass
from typing import Any

from .address_space import AddressDomain, PhysicalObservation, now_monotonic_ns


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _non_negative(value: float, name: str) -> float:
    number = _finite(value, name)
    if number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _positive(value: float, name: str) -> float:
    number = _finite(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    return number


_MAX_ABS_GAIN_DRIFT_PER_TICK = 50.0


def _wrap_phase(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True, slots=True)
class ChannelImpairments:
    """Per-emitter channel parameters."""

    gain: float = 1.0
    phase_offset_rad: float = 0.0
    multipath_echo_gain: float = 0.0
    multipath_echo_phase_rad: float = 0.0

    def __post_init__(self) -> None:
        for name in ("gain", "multipath_echo_gain"):
            object.__setattr__(self, name, _non_negative(getattr(self, name), name))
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
        uncertainty_sigma: float = 3.0,
        medium_gain: float = 1.0,
        medium_phase_rad: float = 0.0,
        phase_drift_rad_per_tick: float = 0.0,
        phase_drift_std: float = 0.0,
        gain_drift_per_tick: float = 0.0,
        gain_drift_std: float = 0.0,
        medium_echo_gain: float = 0.0,
        medium_echo_phase_rad: float = 0.0,
        seed: int | None = 42,
    ) -> None:
        noise_std = _non_negative(noise_std, "noise_std")
        uncertainty_sigma = _positive(uncertainty_sigma, "uncertainty_sigma")
        medium_gain = _non_negative(medium_gain, "medium_gain")
        medium_phase_rad = _wrap_phase(_finite(medium_phase_rad, "medium_phase_rad"))
        phase_drift_rad_per_tick = _finite(phase_drift_rad_per_tick, "phase_drift_rad_per_tick")
        phase_drift_std = _non_negative(phase_drift_std, "phase_drift_std")
        gain_drift_per_tick = _finite(gain_drift_per_tick, "gain_drift_per_tick")
        gain_drift_std = _non_negative(gain_drift_std, "gain_drift_std")
        if abs(gain_drift_per_tick) > _MAX_ABS_GAIN_DRIFT_PER_TICK:
            raise ValueError(
                f"gain_drift_per_tick must be within [-{_MAX_ABS_GAIN_DRIFT_PER_TICK}, "
                f"{_MAX_ABS_GAIN_DRIFT_PER_TICK}]"
            )
        if gain_drift_std > _MAX_ABS_GAIN_DRIFT_PER_TICK:
            raise ValueError(f"gain_drift_std must be <= {_MAX_ABS_GAIN_DRIFT_PER_TICK}")
        medium_echo_gain = _non_negative(medium_echo_gain, "medium_echo_gain")
        medium_echo_phase_rad = _finite(medium_echo_phase_rad, "medium_echo_phase_rad")

        self.domain = AddressDomain(
            name=domain_name,
            medium="software-complex-baseband",
            carrier_hz=carrier_hz,
            sample_rate_hz=sample_rate_hz,
            description=(
                "Deterministic localhost IQ superposition bus with AWGN, "
                "medium gain/phase drift, and persistent one-tick multipath echo"
            ),
        )
        self.noise_std = noise_std
        self.uncertainty_sigma = uncertainty_sigma
        self.phase_drift_rad_per_tick = phase_drift_rad_per_tick
        self.phase_drift_std = phase_drift_std
        self.gain_drift_per_tick = gain_drift_per_tick
        self.gain_drift_std = gain_drift_std
        self.medium_echo_gain = medium_echo_gain
        self.medium_echo_phase_rad = medium_echo_phase_rad

        self._medium_gain = medium_gain
        self._medium_phase_rad = medium_phase_rad
        self._rng = random.Random(seed)
        self._bursts: dict[int, list[EmitterBurst]] = {}
        self._pending_burst_echo: complex = 0j
        self._previous_signal: complex = 0j
        self._last_observed_tick = -1

    @property
    def last_observed_tick(self) -> int:
        return self._last_observed_tick

    @property
    def current_medium_gain(self) -> float:
        return self._medium_gain

    @property
    def current_medium_phase_rad(self) -> float:
        return self._medium_phase_rad

    @property
    def uncertainty_radius(self) -> float:
        """Rayleigh noise disk radius k * sigma (0.0 when noise_std == 0.0)."""
        return self.uncertainty_sigma * self.noise_std

    @property
    def rayleigh_coverage(self) -> float:
        """Probability P(|n| <= k * sigma) = 1 - exp(-k^2 / 2) for 2D AWGN."""
        if self.noise_std == 0.0:
            return 1.0
        return 1.0 - math.exp(-0.5 * self.uncertainty_sigma * self.uncertainty_sigma)

    def excite(self, burst: EmitterBurst) -> None:
        """Stage an excitation; an already-observed tick cannot be changed."""
        if burst.symbol_tick <= self._last_observed_tick:
            raise ValueError("cannot add an excitation at or before the last observed tick")
        self._bursts.setdefault(burst.symbol_tick, []).append(burst)

    def calibrate(self, probes: int = 64) -> dict[str, Any]:
        """Return a reproducible empty-channel noise-floor and channel-model report."""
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
            "uncertainty_sigma": self.uncertainty_sigma,
            "uncertainty_radius": round(self.uncertainty_radius, 12),
            "rayleigh_coverage": round(self.rayleigh_coverage, 12),
            "medium_gain": round(self._medium_gain, 12),
            "medium_phase_rad": round(self._medium_phase_rad, 12),
            "phase_drift_rad_per_tick": self.phase_drift_rad_per_tick,
            "gain_drift_per_tick": self.gain_drift_per_tick,
            "medium_echo_gain": self.medium_echo_gain,
            "probes": probes,
        }

    def _next_medium_state(self) -> tuple[float, float]:
        """Compute evolved medium gain and phase for one contiguous tick without mutating state."""
        next_phase = self._medium_phase_rad
        phase_step = self.phase_drift_rad_per_tick
        if self.phase_drift_std:
            phase_step += self._rng.gauss(0.0, self.phase_drift_std)
        if phase_step:
            next_phase = _wrap_phase(next_phase + phase_step)

        next_gain = self._medium_gain
        log_gain_step = self.gain_drift_per_tick
        if self.gain_drift_std:
            log_gain_step += self._rng.gauss(0.0, self.gain_drift_std)
        if log_gain_step:
            try:
                factor = math.exp(log_gain_step)
            except OverflowError as exc:
                raise ValueError("medium gain drift overflowed finite floating-point range") from exc
            next_gain = next_gain * factor
            if not math.isfinite(next_gain):
                raise ValueError("medium gain overflowed finite floating-point range")
        return next_gain, next_phase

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

        if self._last_observed_tick >= 0:
            next_gain, next_phase = self._next_medium_state()
        else:
            next_gain, next_phase = self._medium_gain, self._medium_phase_rad

        medium_factor = next_gain * cmath.exp(1j * next_phase)

        # Persistent echoes arrive on every tick, including silent ticks.
        medium_echo = (
            self.medium_echo_gain
            * cmath.exp(1j * self.medium_echo_phase_rad)
            * self._previous_signal
        )
        arriving_echo = self._pending_burst_echo + medium_echo
        signal = arriving_echo

        bursts = self._bursts.get(symbol_tick, [])
        next_pending_echo = 0j
        source_ids: set[str] = set()
        for burst in bursts:
            channel = burst.channel
            direct = (
                medium_factor
                * channel.gain
                * cmath.exp(1j * channel.phase_offset_rad)
                * burst.sample
            )
            signal += direct
            if channel.multipath_echo_gain:
                next_pending_echo += (
                    channel.multipath_echo_gain
                    * cmath.exp(1j * channel.multipath_echo_phase_rad)
                    * direct
                )
            source_ids.add(burst.source_id)

        composite = signal
        if self.noise_std:
            composite += complex(
                self._rng.gauss(0.0, self.noise_std),
                self._rng.gauss(0.0, self.noise_std),
            )

        if not (
            math.isfinite(composite.real)
            and math.isfinite(composite.imag)
            and math.isfinite(next_pending_echo.real)
            and math.isfinite(next_pending_echo.imag)
        ):
            raise ValueError("simulated composite IQ signal overflowed finite floating-point range")

        self._bursts.pop(symbol_tick, None)
        self._medium_gain = next_gain
        self._medium_phase_rad = next_phase
        self._pending_burst_echo = next_pending_echo
        self._previous_signal = signal
        self._last_observed_tick = symbol_tick

        magnitude = abs(composite)
        phase = cmath.phase(composite) if magnitude else 0.0
        uncertainty = self.uncertainty_radius
        return PhysicalObservation(
            domain=self.domain.name,
            symbol_tick=symbol_tick,
            monotonic_ns=now_monotonic_ns(),
            raw_i=composite.real,
            raw_q=composite.imag,
            phase_rad=phase,
            magnitude=magnitude,
            contributing_sources=tuple(sorted(source_ids)),
            uncertainty_radius=uncertainty,
            metadata={
                "burst_count": len(bursts),
                "distinct_source_count": len(source_ids),
                "noise_std": self.noise_std,
                "uncertainty_sigma": self.uncertainty_sigma,
                "rayleigh_coverage": round(self.rayleigh_coverage, 12),
                "medium_gain": round(self._medium_gain, 12),
                "medium_phase_rad": round(self._medium_phase_rad, 12),
                "echo_magnitude": round(abs(arriving_echo), 12),
                "simulator": "sim.iq.v2",
            },
        )
