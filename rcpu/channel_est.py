"""Pilot-based complex channel estimation, equalization, and residual uncertainty bounds.

Given known pilot targets x_k in C \\ {0} and corresponding complex observations
y_k = h * x_k + n_k, this module computes the least-squares complex channel
estimate:

    h_hat = (sum_k conj(x_k) * y_k) / (sum_k |x_k|^2)

and derives a conservative post-equalization Euclidean uncertainty radius from
the pilot residuals r_k = y_k - h_hat * x_k:

    sigma_hat = sqrt(sum_k |r_k|^2 / (2 * (M - 1)))          (M >= 2 pilots)
    eps_n     = max(obs.uncertainty_radius, k * sigma_hat, max_k |r_k|)
    eps_h     = k * max(sigma_hat, sigma_obs) / sqrt(E_p / 2)
    eps_eq    = (eps_n + eps_h_eff * |z_hat|) / (|h_hat| - eps_h_eff)

Equalized observations retain full provenance in metadata (raw observation
digest, channel estimate digest, estimated gain/phase, residual statistics)
and never claim authentication of contributing source labels.
"""

from __future__ import annotations

import cmath
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

from .address_space import PhysicalObservation, sha256_digest


class ChannelEstimationError(ValueError):
    """Raised when pilot observations cannot identify a usable complex channel."""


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


@dataclass(frozen=True, slots=True)
class PilotSample:
    """One known pilot reference paired with its measured physical observation."""

    expected: complex
    observation: PhysicalObservation

    def __post_init__(self) -> None:
        expected = complex(self.expected)
        if not (math.isfinite(expected.real) and math.isfinite(expected.imag)):
            raise ValueError("expected pilot symbol must be finite")
        if abs(expected) == 0.0:
            raise ValueError("expected pilot symbol must be non-zero")
        if not isinstance(self.observation, PhysicalObservation):
            raise TypeError("observation must be a PhysicalObservation")
        object.__setattr__(self, "expected", expected)


@dataclass(frozen=True, slots=True)
class ChannelEstimate:
    """Complex flat-fading channel estimate and conservative error parameters."""

    gain: float
    phase_rad: float
    pilot_count: int
    pilot_energy: float
    residual_rms: float
    noise_std_estimate: float
    max_residual: float
    channel_uncertainty: float
    uncertainty_sigma: float
    reference_tick: int
    pilot_digests: tuple[str, ...]
    domain: str | None = None

    def __post_init__(self) -> None:
        gain = _finite(self.gain, "gain")
        if gain <= 0.0:
            raise ChannelEstimationError("estimated channel gain must be strictly positive")
        phase_rad = _finite(self.phase_rad, "phase_rad")
        if type(self.pilot_count) is not int or self.pilot_count < 1:
            raise ValueError("pilot_count must be a positive integer")
        pilot_energy = _finite(self.pilot_energy, "pilot_energy")
        if pilot_energy <= 0.0:
            raise ValueError("pilot_energy must be strictly positive")
        for name in (
            "residual_rms",
            "noise_std_estimate",
            "max_residual",
            "channel_uncertainty",
        ):
            object.__setattr__(self, name, _non_negative(getattr(self, name), name))
        object.__setattr__(
            self, "uncertainty_sigma", _positive(self.uncertainty_sigma, "uncertainty_sigma")
        )
        if type(self.reference_tick) is not int or self.reference_tick < 0:
            raise ValueError("reference_tick must be a non-negative integer")
        if self.domain is not None and (not isinstance(self.domain, str) or not self.domain.strip()):
            raise ValueError("domain must be None or a non-empty string")
        object.__setattr__(self, "gain", gain)
        object.__setattr__(self, "phase_rad", phase_rad)
        object.__setattr__(self, "pilot_energy", pilot_energy)
        object.__setattr__(self, "pilot_digests", tuple(self.pilot_digests))

    @property
    def complex_gain(self) -> complex:
        return cmath.rect(self.gain, self.phase_rad)

    @property
    def is_identifiable(self) -> bool:
        """True when channel uncertainty disk strictly excludes the origin."""
        return self.channel_uncertainty < self.gain

    def to_dict(self) -> dict[str, Any]:
        return {
            "gain": round(self.gain, 12),
            "phase_rad": round(self.phase_rad, 12),
            "pilot_count": self.pilot_count,
            "pilot_energy": round(self.pilot_energy, 12),
            "residual_rms": round(self.residual_rms, 12),
            "noise_std_estimate": round(self.noise_std_estimate, 12),
            "max_residual": round(self.max_residual, 12),
            "channel_uncertainty": round(self.channel_uncertainty, 12),
            "uncertainty_sigma": round(self.uncertainty_sigma, 12),
            "reference_tick": self.reference_tick,
            "pilot_digests": list(self.pilot_digests),
            "domain": self.domain,
        }

    def digest(self) -> str:
        return sha256_digest(self.to_dict())

    def equalize(
        self,
        observation: PhysicalObservation,
        *,
        drift_margin_per_tick: float = 0.0,
        strict: bool = False,
    ) -> PhysicalObservation:
        """Equalize an incoming observation and propagate conservative uncertainty.

        If channel uncertainty plus elapsed-tick drift margin reaches |h_hat|,
        the channel phase/gain is unidentifiable: when strict=True this raises
        ChannelEstimationError; when strict=False it returns an observation
        whose conservative uncertainty radius exceeds |z_hat| + 1.0 so downstream
        refusal gates reject it safely without guessing.
        """
        if not isinstance(observation, PhysicalObservation):
            raise TypeError("observation must be a PhysicalObservation")
        if self.domain is not None and observation.domain != self.domain:
            raise ChannelEstimationError(
                f"cannot equalize observation from domain {observation.domain!r} "
                f"with channel estimate calibrated for domain {self.domain!r}"
            )
        drift_rate = _non_negative(drift_margin_per_tick, "drift_margin_per_tick")

        h_hat = self.complex_gain
        z_hat = observation.complex_sample / h_hat
        z_mag = abs(z_hat)
        z_phase = cmath.phase(z_hat) if z_mag else 0.0

        elapsed_ticks = abs(observation.symbol_tick - self.reference_tick)
        effective_h_unc = self.channel_uncertainty + drift_rate * elapsed_ticks * self.gain

        pre_eq_noise = max(
            observation.uncertainty_radius,
            self.uncertainty_sigma * self.noise_std_estimate,
            self.max_residual,
        )

        if effective_h_unc >= self.gain:
            if strict:
                raise ChannelEstimationError(
                    "effective channel uncertainty reaches origin; equalization is unidentifiable"
                )
            unidentifiable = True
            eq_uncertainty = max(z_mag + 1.0, pre_eq_noise / self.gain + z_mag + 1.0)
        else:
            unidentifiable = False
            eq_uncertainty = (pre_eq_noise + effective_h_unc * z_mag) / (
                self.gain - effective_h_unc
            )

        raw_metadata = dict(observation.to_dict()["metadata"])
        raw_metadata.update(
            {
                "equalized": True,
                "raw_observation_digest": observation.digest(),
                "channel_estimate_digest": self.digest(),
                "estimated_gain": round(self.gain, 12),
                "estimated_phase_rad": round(self.phase_rad, 12),
                "pilot_count": self.pilot_count,
                "pilot_reference_tick": self.reference_tick,
                "pilot_residual_rms": round(self.residual_rms, 12),
                "channel_unidentifiable": unidentifiable,
                "pre_equalization_uncertainty": round(pre_eq_noise, 12),
                "effective_channel_uncertainty": round(effective_h_unc, 12),
            }
        )
        return PhysicalObservation(
            domain=observation.domain,
            symbol_tick=observation.symbol_tick,
            monotonic_ns=observation.monotonic_ns,
            raw_i=z_hat.real,
            raw_q=z_hat.imag,
            phase_rad=z_phase,
            magnitude=z_mag,
            contributing_sources=observation.contributing_sources,
            uncertainty_radius=eq_uncertainty,
            metadata=raw_metadata,
        )


def estimate_channel(
    pilots: Sequence[PilotSample],
    *,
    uncertainty_sigma: float = 3.0,
    min_pilots: int = 2,
    min_channel_gain: float = 1e-6,
) -> ChannelEstimate:
    """Estimate complex channel gain/phase and residual noise bounds from pilots.

    Requires at least ``min_pilots`` (default 2) so residual variance has at
    least 2 real degrees of freedom and cannot silently report zero noise from
    an exact 1-pilot fit.
    """
    if type(min_pilots) is not int or min_pilots < 1:
        raise ValueError("min_pilots must be a positive integer")
    sigma_mult = _positive(uncertainty_sigma, "uncertainty_sigma")
    min_gain = _positive(min_channel_gain, "min_channel_gain")

    pilot_list = tuple(pilots)
    if len(pilot_list) < min_pilots:
        raise ChannelEstimationError(
            f"need at least {min_pilots} pilot observations, got {len(pilot_list)}"
        )
    for sample in pilot_list:
        if not isinstance(sample, PilotSample):
            raise TypeError("every pilot entry must be a PilotSample")

    domains = {sample.observation.domain for sample in pilot_list}
    if len(domains) != 1:
        raise ChannelEstimationError(
            f"pilot observations must belong to a single domain, got {sorted(domains)}"
        )
    pilot_domain = next(iter(domains))

    numerator = 0j
    pilot_energy = 0.0
    for sample in pilot_list:
        x = sample.expected
        y = sample.observation.complex_sample
        numerator += x.conjugate() * y
        pilot_energy += x.real * x.real + x.imag * x.imag

    if pilot_energy <= 0.0:
        raise ChannelEstimationError("pilot energy must be strictly positive")

    h_hat = numerator / pilot_energy
    gain = abs(h_hat)
    if not math.isfinite(gain) or gain < min_gain:
        raise ChannelEstimationError(
            f"estimated channel gain {gain:.3e} is below usable threshold {min_gain:.3e}"
        )
    phase_rad = cmath.phase(h_hat)

    residual_mags: list[float] = []
    sum_sq_residual = 0.0
    for sample in pilot_list:
        r = sample.observation.complex_sample - h_hat * sample.expected
        mag = abs(r)
        residual_mags.append(mag)
        sum_sq_residual += mag * mag

    count = len(pilot_list)
    residual_rms = math.sqrt(sum_sq_residual / count)
    max_residual = max(residual_mags)

    # Unbiased per-real-axis noise std from 2*(M - 1) real residual DoF.
    if count >= 2:
        noise_std_est = math.sqrt(sum_sq_residual / (2.0 * (count - 1)))
    else:
        # Single pilot has zero residual DoF; fall back to observation radius.
        max_obs_radius = max(sample.observation.uncertainty_radius for sample in pilot_list)
        if max_obs_radius <= 0.0:
            raise ChannelEstimationError(
                "single-pilot estimation with zero observation uncertainty has no residual degrees of freedom"
            )
        noise_std_est = max_obs_radius / sigma_mult if sigma_mult > 0.0 else max_obs_radius

    max_obs_sigma = 0.0
    if sigma_mult > 0.0:
        max_obs_sigma = max(
            sample.observation.uncertainty_radius / sigma_mult for sample in pilot_list
        )
    effective_sigma = max(noise_std_est, max_obs_sigma)
    channel_uncertainty = sigma_mult * effective_sigma / math.sqrt(pilot_energy / 2.0)

    reference_tick = max(sample.observation.symbol_tick for sample in pilot_list)
    pilot_digests = tuple(sample.observation.digest() for sample in pilot_list)

    return ChannelEstimate(
        gain=gain,
        phase_rad=phase_rad,
        pilot_count=count,
        pilot_energy=pilot_energy,
        residual_rms=residual_rms,
        noise_std_estimate=noise_std_est,
        max_residual=max_residual,
        channel_uncertainty=channel_uncertainty,
        uncertainty_sigma=sigma_mult,
        reference_tick=reference_tick,
        pilot_digests=pilot_digests,
        domain=pilot_domain,
    )


class PilotChannelTracker:
    """Sliding-window pilot tracker for slowly drifting channels."""

    def __init__(
        self,
        *,
        window_size: int = 8,
        min_pilots: int = 2,
        uncertainty_sigma: float = 3.0,
        drift_margin_per_tick: float = 0.0,
        min_channel_gain: float = 1e-6,
    ) -> None:
        if type(window_size) is not int or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        if type(min_pilots) is not int or min_pilots < 1 or min_pilots > window_size:
            raise ValueError("min_pilots must be an integer in [1, window_size]")
        self.window_size = window_size
        self.min_pilots = min_pilots
        self.uncertainty_sigma = _positive(uncertainty_sigma, "uncertainty_sigma")
        self.drift_margin_per_tick = _non_negative(drift_margin_per_tick, "drift_margin_per_tick")
        self.min_channel_gain = _positive(min_channel_gain, "min_channel_gain")
        self._pilots: deque[PilotSample] = deque(maxlen=window_size)
        self._estimate: ChannelEstimate | None = None

    @property
    def current_estimate(self) -> ChannelEstimate | None:
        return self._estimate

    @property
    def pilot_count(self) -> int:
        return len(self._pilots)

    def add_pilot(self, expected: complex, observation: PhysicalObservation) -> ChannelEstimate | None:
        """Record a pilot sample and recompute the channel estimate once enough pilots exist."""
        self._pilots.append(PilotSample(expected=expected, observation=observation))
        if len(self._pilots) >= self.min_pilots:
            try:
                self._estimate = estimate_channel(
                    tuple(self._pilots),
                    uncertainty_sigma=self.uncertainty_sigma,
                    min_pilots=self.min_pilots,
                    min_channel_gain=self.min_channel_gain,
                )
            except ChannelEstimationError:
                # Never retain a stale pre-outage channel estimate after estimation fails.
                self._estimate = None
                raise
        return self._estimate

    def reset(self) -> None:
        self._pilots.clear()
        self._estimate = None

    def equalize(
        self,
        observation: PhysicalObservation,
        *,
        strict: bool = False,
    ) -> PhysicalObservation:
        if self._estimate is None:
            raise ChannelEstimationError(
                f"channel estimate unavailable: collected {len(self._pilots)}/{self.min_pilots} pilots"
            )
        return self._estimate.equalize(
            observation,
            drift_margin_per_tick=self.drift_margin_per_tick,
            strict=strict,
        )
