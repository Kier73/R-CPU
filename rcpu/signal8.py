"""Thin R-CPU to Virtual Layer Signal8 representation bridge.

This module deliberately does not reimplement Signal8 arithmetic or observer
reframing. It preserves the coordinate mapping and constructs the existing
Virtual Layer SignalPhasorValue only when the caller supplies that type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Type

from .address_space import PhysicalObservation

QPSK_TO_SIGNAL8: dict[str, int] = {"Q0": 1, "Q1": 3, "Q2": 5, "Q3": 7}
_SIGNAL8_TO_QPSK = {coordinate: label for label, coordinate in QPSK_TO_SIGNAL8.items()}
_VALID_OBSERVERS = frozenset({1, 3, 5, 7})


def qpsk_symbol_to_signal8_coordinate(label: str) -> int:
    try:
        return QPSK_TO_SIGNAL8[label]
    except KeyError as exc:
        raise ValueError(f"unknown QPSK symbol: {label!r}") from exc


def signal8_coordinate_to_qpsk_symbol(coordinate: int) -> str | None:
    if type(coordinate) is not int or not 0 <= coordinate < 8:
        raise ValueError("Signal8 coordinate must be an integer in Z/8Z")
    return _SIGNAL8_TO_QPSK.get(coordinate)


@dataclass(frozen=True, slots=True)
class Signal8Components:
    """Measured unit phasor plus preserved amplitude and source evidence."""

    phasor: complex
    observer: int
    phase_error_bound: float
    amplitude: float
    domain: str
    symbol_tick: int
    observation_digest: str

    def __post_init__(self) -> None:
        phasor = complex(self.phasor)
        if not (math.isfinite(phasor.real) and math.isfinite(phasor.imag)):
            raise ValueError("phasor must be finite")
        if abs(abs(phasor) - 1.0) > 1e-7:
            raise ValueError("phasor must have unit magnitude")
        if type(self.observer) is not int or self.observer not in _VALID_OBSERVERS:
            raise ValueError("observer must be one of 1, 3, 5, 7")
        if isinstance(self.phase_error_bound, bool):
            raise ValueError("phase_error_bound must be a finite number in [0, pi], not bool")
        if isinstance(self.amplitude, bool):
            raise ValueError("amplitude must be a finite positive number, not bool")
        error = float(self.phase_error_bound)
        amplitude = float(self.amplitude)
        if not math.isfinite(error) or not 0.0 <= error <= math.pi:
            raise ValueError("phase_error_bound must be finite and within [0, pi]")
        if not math.isfinite(amplitude) or amplitude <= 0.0:
            raise ValueError("amplitude must be finite and positive")
        object.__setattr__(self, "phasor", phasor)
        object.__setattr__(self, "phase_error_bound", error)
        object.__setattr__(self, "amplitude", amplitude)

    def to_virtual_layer_value(self, signal_phasor_type: Type[Any]) -> Any:
        """Construct The-Virtual-Layer's SignalPhasorValue without vendoring it."""
        return signal_phasor_type(
            phasor=self.phasor,
            observer=self.observer,
            phase_error_bound=self.phase_error_bound,
        )


def signal8_components(
    observation: PhysicalObservation,
    *,
    phase_error_bound: float | None = None,
    observer: int = 1,
) -> Signal8Components:
    """Normalize IQ into Signal8 shape without snapping measured phase.

    The Euclidean IQ error radius induces a conservative angular bound
    asin(radius / magnitude) while the uncertainty disk excludes the origin
    (or pi radians when the disk reaches the origin). A caller may supply a
    larger calibration bound, but not a smaller one. When the observation
    carries zero IQ uncertainty radius, the caller must explicitly supply
    ``phase_error_bound`` so unknown phase error is never silently treated as
    zero. Amplitude and observation provenance remain separate; measured phase
    is never snapped to an accepted QPSK symbol by this adapter.
    """
    if observation.magnitude <= 0.0:
        raise ValueError("zero-magnitude observation has no defined phasor")
    ratio = observation.uncertainty_radius / observation.magnitude
    derived_bound = math.pi if ratio >= 1.0 else math.asin(ratio)
    if phase_error_bound is None:
        if observation.uncertainty_radius == 0.0:
            raise ValueError(
                "phase_error_bound must be supplied when observation.uncertainty_radius is zero"
            )
        phase_error_bound = derived_bound
    else:
        if isinstance(phase_error_bound, bool):
            raise ValueError("phase_error_bound must be a finite number in [0, pi], not bool")
        phase_error_bound = float(phase_error_bound)
        if not math.isfinite(phase_error_bound) or not 0.0 <= phase_error_bound <= math.pi:
            raise ValueError("phase_error_bound must be finite and within [0, pi]")
        if phase_error_bound + 1e-12 < derived_bound:
            raise ValueError("phase_error_bound is smaller than the bound implied by IQ uncertainty")
    phasor = observation.complex_sample / observation.magnitude
    return Signal8Components(
        phasor=phasor,
        observer=observer,
        phase_error_bound=phase_error_bound,
        amplitude=observation.magnitude,
        domain=observation.domain,
        symbol_tick=observation.symbol_tick,
        observation_digest=observation.digest(),
    )
