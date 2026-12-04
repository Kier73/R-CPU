from __future__ import annotations

import math
import unittest

from rcpu.address_space import PhysicalObservation
from rcpu.qam_gate import DecisionStatus, QAMRefusalGate, QPSK_SYMBOLS
from rcpu.sim_iq import EmitterBurst, SimIQBus


def observation(
    sample: complex,
    sources: tuple[str, ...],
    tick: int = 1,
    uncertainty_radius: float = 0.0,
) -> PhysicalObservation:
    return PhysicalObservation(
        domain="test.iq",
        symbol_tick=tick,
        monotonic_ns=tick,
        raw_i=sample.real,
        raw_q=sample.imag,
        phase_rad=math.atan2(sample.imag, sample.real) if abs(sample) else 0.0,
        magnitude=abs(sample),
        contributing_sources=sources,
        uncertainty_radius=uncertainty_radius,
    )


class QAMGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = QAMRefusalGate(expected_quorum=2)

    def test_constructive_matching_symbols_authorize(self) -> None:
        decision = self.gate.evaluate(observation(2 * QPSK_SYMBOLS["Q0"], ("a", "b")))
        self.assertEqual(decision.status, DecisionStatus.AUTHORIZED)
        self.assertEqual(decision.decoded_symbol, "Q0")

    def test_destructive_interference_is_refused(self) -> None:
        sample = QPSK_SYMBOLS["Q0"] + QPSK_SYMBOLS["Q2"]
        decision = self.gate.evaluate(observation(sample, ("a", "b")))
        self.assertEqual(decision.status, DecisionStatus.CONFLICT)
        self.assertEqual(decision.reason, "destructive_interference_null_zone")

    def test_off_lattice_superposition_is_refused(self) -> None:
        sample = QPSK_SYMBOLS["Q0"] + QPSK_SYMBOLS["Q1"]
        decision = self.gate.evaluate(observation(sample, ("a", "b")))
        self.assertEqual(decision.status, DecisionStatus.CONFLICT)
        self.assertEqual(decision.reason, "guard_band_off_lattice_refusal")

    def test_duplicate_source_labels_do_not_satisfy_quorum(self) -> None:
        decision = self.gate.evaluate(
            observation(2 * QPSK_SYMBOLS["Q0"], ("same", "same"))
        )
        self.assertEqual(decision.status, DecisionStatus.INSUFFICIENT_QUORUM)

    def test_more_sources_than_constellation_scale_are_refused(self) -> None:
        decision = self.gate.evaluate(
            observation(3 * QPSK_SYMBOLS["Q0"], ("a", "b", "c"))
        )
        self.assertEqual(decision.status, DecisionStatus.CONFLICT)
        self.assertIn("expects exactly 2", decision.reason)

    def test_open_acceptance_boundary_refuses_outside_sample(self) -> None:
        target = 2 * QPSK_SYMBOLS["Q0"]
        boundary_plus = math.nextafter(0.45, math.inf)
        sample = target + complex(boundary_plus, 0.0)
        decision = self.gate.evaluate(observation(sample, ("a", "b")))
        self.assertEqual(decision.status, DecisionStatus.CONFLICT)

    def test_uncertainty_crossing_target_boundary_is_refused(self) -> None:
        target = 2 * QPSK_SYMBOLS["Q0"]
        sample = target + complex(0.30, 0.0)
        decision = self.gate.evaluate(
            observation(sample, ("a", "b"), uncertainty_radius=0.20)
        )
        self.assertEqual(decision.status, DecisionStatus.CONFLICT)
        self.assertEqual(decision.reason, "uncertainty_crosses_acceptance_boundary")

    def test_uncertainty_intersecting_null_zone_is_refused(self) -> None:
        sample = complex(0.60, 0.0)
        decision = self.gate.evaluate(
            observation(sample, ("a", "b"), uncertainty_radius=0.10)
        )
        self.assertEqual(decision.status, DecisionStatus.CONFLICT)
        self.assertEqual(decision.reason, "uncertainty_intersects_null_zone")

    def test_overlapping_acceptance_disks_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            QAMRefusalGate(
                expected_quorum=1,
                base_constellation={"A": 1 + 0j, "B": 1.5 + 0j},
                acceptance_radius=0.3,
                null_conflict_radius=0.0,
            )


class SimIQBusTests(unittest.TestCase):
    def test_source_labels_are_deduplicated_and_ticks_are_single_use(self) -> None:
        bus = SimIQBus()
        bus.excite(EmitterBurst("a", 1, QPSK_SYMBOLS["Q0"]))
        bus.excite(EmitterBurst("a", 1, QPSK_SYMBOLS["Q0"]))
        bus.excite(EmitterBurst("b", 1, QPSK_SYMBOLS["Q0"]))
        obs = bus.observe(1)
        self.assertEqual(obs.contributing_sources, ("a", "b"))
        with self.assertRaises(ValueError):
            bus.observe(1)
        with self.assertRaises(ValueError):
            bus.excite(EmitterBurst("c", 1, QPSK_SYMBOLS["Q0"]))

    def test_ticks_must_be_observed_contiguously(self) -> None:
        bus = SimIQBus()
        bus.observe(2)
        with self.assertRaises(ValueError):
            bus.observe(1)
        with self.assertRaises(ValueError):
            bus.observe(4)

    def test_staged_earlier_tick_cannot_be_silently_skipped(self) -> None:
        bus = SimIQBus()
        bus.excite(EmitterBurst("a", 1, QPSK_SYMBOLS["Q0"]))
        with self.assertRaises(ValueError):
            bus.observe(2)


if __name__ == "__main__":
    unittest.main()
