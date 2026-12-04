from __future__ import annotations

import math
import unittest

from rcpu.address_space import AddressDomain, PhysicalObservation


class ObservationContractTests(unittest.TestCase):
    def test_iq_metadata_is_detached_and_deeply_immutable(self) -> None:
        metadata = {"nested": {"labels": ["a", "b"]}}
        obs = PhysicalObservation(
            domain="test.iq",
            symbol_tick=1,
            monotonic_ns=1,
            raw_i=1.0,
            raw_q=0.0,
            phase_rad=0.0,
            magnitude=1.0,
            contributing_sources=("a",),
            metadata=metadata,
        )
        metadata["nested"]["labels"].append("changed")
        self.assertEqual(obs.to_dict()["metadata"]["nested"]["labels"], ["a", "b"])
        with self.assertRaises(TypeError):
            obs.metadata["nested"]["new"] = True

    def test_observation_rejects_inconsistent_geometry(self) -> None:
        with self.assertRaises(ValueError):
            PhysicalObservation(
                domain="test.iq",
                symbol_tick=1,
                monotonic_ns=1,
                raw_i=1.0,
                raw_q=0.0,
                phase_rad=math.pi,
                magnitude=1.0,
                contributing_sources=("a",),
            )

    def test_negative_uncertainty_radius_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PhysicalObservation(
                domain="test.iq",
                symbol_tick=1,
                monotonic_ns=1,
                raw_i=1.0,
                raw_q=0.0,
                phase_rad=0.0,
                magnitude=1.0,
                contributing_sources=("a",),
                uncertainty_radius=-0.01,
            )

    def test_domain_rejects_invalid_sampling_geometry(self) -> None:
        with self.assertRaises(ValueError):
            AddressDomain("bad", "test", 100.0, 0.0)


if __name__ == "__main__":
    unittest.main()
