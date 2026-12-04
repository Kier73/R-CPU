from __future__ import annotations

import math
import unittest

from rcpu.address_space import PhysicalObservation
from rcpu.coordinator import (
    CommitReceipt,
    RCPUCoordinator,
    ReplayRejectedError,
    RollbackRejectedError,
)
from rcpu.qam_gate import QAMRefusalGate, QPSK_SYMBOLS


def observation(sample: complex, sources: tuple[str, ...], tick: int) -> PhysicalObservation:
    return PhysicalObservation(
        domain="test.iq",
        symbol_tick=tick,
        monotonic_ns=tick,
        raw_i=sample.real,
        raw_q=sample.imag,
        phase_rad=math.atan2(sample.imag, sample.real) if abs(sample) else 0.0,
        magnitude=abs(sample),
        contributing_sources=sources,
    )


class CoordinatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.coordinator = RCPUCoordinator(QAMRefusalGate(expected_quorum=2))

    def test_authorized_observation_commits_lineage(self) -> None:
        obs = observation(2 * QPSK_SYMBOLS["Q0"], ("a", "b"), 1)
        receipt = self.coordinator.process_observation(
            obs,
            target_register="phase",
            expected_predecessor=self.coordinator.high_water_digest,
            expected_generation=0,
        )
        self.assertIsInstance(receipt, CommitReceipt)
        self.assertEqual(self.coordinator.generation, 1)
        self.assertEqual(self.coordinator.registers["phase"], "Q0")
        self.assertEqual(receipt.lineage.predecessor_digest, RCPUCoordinator.GENESIS_DIGEST)

    def test_refusal_does_not_mutate_state(self) -> None:
        before_digest = self.coordinator.high_water_digest
        receipt = self.coordinator.process_observation(
            observation(0j, ("a", "b"), 1), target_register="phase"
        )
        self.assertEqual(receipt.stage, "evidence_refused")
        self.assertEqual(self.coordinator.generation, 0)
        self.assertEqual(self.coordinator.high_water_digest, before_digest)
        self.assertEqual(self.coordinator.registers, {})

    def test_duplicate_observation_is_idempotent_within_process(self) -> None:
        obs = observation(2 * QPSK_SYMBOLS["Q0"], ("a", "b"), 1)
        first = self.coordinator.process_observation(obs, target_register="phase")
        second = self.coordinator.process_observation(obs, target_register="phase")
        self.assertIs(first, second)
        self.assertEqual(self.coordinator.generation, 1)

    def test_duplicate_observation_cannot_target_another_register(self) -> None:
        obs = observation(2 * QPSK_SYMBOLS["Q0"], ("a", "b"), 1)
        self.coordinator.process_observation(obs, target_register="phase")
        with self.assertRaises(ReplayRejectedError):
            self.coordinator.process_observation(obs, target_register="other")

    def test_stale_predecessor_is_rejected(self) -> None:
        obs = observation(2 * QPSK_SYMBOLS["Q0"], ("a", "b"), 1)
        with self.assertRaises(RollbackRejectedError):
            self.coordinator.process_observation(
                obs, target_register="phase", expected_predecessor="stale"
            )


if __name__ == "__main__":
    unittest.main()
