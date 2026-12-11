from __future__ import annotations

import cmath
import math
import unittest

from rcpu.address_space import PhysicalObservation
from rcpu.signal8 import (
    QPSK_TO_SIGNAL8,
    qpsk_symbol_to_signal8_coordinate,
    signal8_components,
    signal8_coordinate_to_qpsk_symbol,
)


def observation(
    phase: float, amplitude: float = 2.0, uncertainty_radius: float = 0.0
) -> PhysicalObservation:
    sample = cmath.rect(amplitude, phase)
    return PhysicalObservation(
        domain="test.iq",
        symbol_tick=1,
        monotonic_ns=1,
        raw_i=sample.real,
        raw_q=sample.imag,
        phase_rad=phase,
        magnitude=amplitude,
        contributing_sources=("a", "b"),
        uncertainty_radius=uncertainty_radius,
    )


class Signal8BridgeTests(unittest.TestCase):
    def test_qpsk_uses_odd_signal8_coordinates(self) -> None:
        self.assertEqual(QPSK_TO_SIGNAL8, {"Q0": 1, "Q1": 3, "Q2": 5, "Q3": 7})
        for label, coordinate in QPSK_TO_SIGNAL8.items():
            self.assertEqual(qpsk_symbol_to_signal8_coordinate(label), coordinate)
            self.assertEqual(signal8_coordinate_to_qpsk_symbol(coordinate), label)
        self.assertIsNone(signal8_coordinate_to_qpsk_symbol(0))

    def test_measurement_is_normalized_without_phase_snapping(self) -> None:
        phase = math.pi / 4 + 0.01
        components = signal8_components(
            observation(phase, amplitude=1.75),
            phase_error_bound=0.02,
            observer=3,
        )
        self.assertAlmostEqual(abs(components.phasor), 1.0)
        self.assertAlmostEqual(cmath.phase(components.phasor), phase)
        self.assertAlmostEqual(components.amplitude, 1.75)
        self.assertEqual(components.observer, 3)

    def test_virtual_layer_value_factory_receives_existing_schema(self) -> None:
        components = signal8_components(
            observation(math.pi / 4), phase_error_bound=0.01
        )

        class FakeSignalPhasorValue:
            def __init__(self, *, phasor, observer, phase_error_bound):
                self.phasor = phasor
                self.observer = observer
                self.phase_error_bound = phase_error_bound

        value = components.to_virtual_layer_value(FakeSignalPhasorValue)
        self.assertEqual(value.observer, 1)
        self.assertAlmostEqual(value.phase_error_bound, 0.01)

    def test_iq_error_radius_induces_conservative_phase_bound(self) -> None:
        obs = observation(math.pi / 4, amplitude=2.0, uncertainty_radius=0.2)
        components = signal8_components(obs)
        self.assertAlmostEqual(components.phase_error_bound, math.asin(0.1))
        with self.assertRaises(ValueError):
            signal8_components(obs, phase_error_bound=0.01)

    def test_uncertainty_reaching_origin_yields_pi_phase_bound(self) -> None:
        obs = observation(math.pi / 4, amplitude=1.0, uncertainty_radius=1.0)
        components = signal8_components(obs)
        self.assertAlmostEqual(components.phase_error_bound, math.pi)
        with self.assertRaises(ValueError):
            signal8_components(obs, phase_error_bound=math.pi / 2)

    def test_zero_iq_uncertainty_requires_explicit_phase_error_bound(self) -> None:
        obs = observation(math.pi / 4, amplitude=2.0, uncertainty_radius=0.0)
        with self.assertRaises(ValueError):
            signal8_components(obs)
        explicit = signal8_components(obs, phase_error_bound=0.0)
        self.assertEqual(explicit.phase_error_bound, 0.0)
        with self.assertRaises(ValueError):
            signal8_components(obs, phase_error_bound=True)  # type: ignore[arg-type]

    def test_zero_sample_has_no_signal8_phase(self) -> None:
        zero = PhysicalObservation(
            domain="test.iq",
            symbol_tick=2,
            monotonic_ns=2,
            raw_i=0.0,
            raw_q=0.0,
            phase_rad=0.0,
            magnitude=0.0,
            contributing_sources=("a", "b"),
        )
        with self.assertRaises(ValueError):
            signal8_components(zero, phase_error_bound=0.0)


if __name__ == "__main__":
    unittest.main()
