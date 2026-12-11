from __future__ import annotations

import cmath
import math
import unittest

from rcpu.address_space import PhysicalObservation
from rcpu.channel_est import (
    ChannelEstimationError,
    PilotChannelTracker,
    PilotSample,
    estimate_channel,
)
from rcpu.qam_gate import DecisionStatus, QAMRefusalGate, QPSK_SYMBOLS
from rcpu.sim_iq import ChannelImpairments, EmitterBurst, SimIQBus


class HonestSimIQBusTests(unittest.TestCase):
    def test_noise_derives_rayleigh_uncertainty_radius(self) -> None:
        quiet_bus = SimIQBus(noise_std=0.0)
        quiet_bus.excite(EmitterBurst("a", 0, QPSK_SYMBOLS["Q0"]))
        quiet_obs = quiet_bus.observe(0)
        self.assertEqual(quiet_obs.uncertainty_radius, 0.0)

        noisy_bus = SimIQBus(noise_std=0.05, uncertainty_sigma=3.0, seed=11)
        noisy_bus.excite(EmitterBurst("a", 0, QPSK_SYMBOLS["Q0"]))
        noisy_obs = noisy_bus.observe(0)
        self.assertAlmostEqual(noisy_obs.uncertainty_radius, 0.15)
        self.assertAlmostEqual(
            noisy_obs.metadata["rayleigh_coverage"],
            1.0 - math.exp(-4.5),
            places=9,
        )

    def test_high_noise_causes_gate_refusal_via_uncertainty_radius(self) -> None:
        bus = SimIQBus(noise_std=0.20, uncertainty_sigma=3.0, seed=5)
        bus.excite(EmitterBurst("a", 1, QPSK_SYMBOLS["Q0"]))
        bus.excite(EmitterBurst("b", 1, QPSK_SYMBOLS["Q0"]))
        obs = bus.observe(1)
        self.assertAlmostEqual(obs.uncertainty_radius, 0.60)
        gate = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45)
        decision = gate.evaluate(obs)
        self.assertEqual(decision.status, DecisionStatus.CONFLICT)

    def test_medium_phase_and_gain_drift_evolve_deterministically(self) -> None:
        bus = SimIQBus(
            medium_gain=0.8,
            medium_phase_rad=0.25,
            phase_drift_rad_per_tick=0.10,
            gain_drift_per_tick=math.log(0.95),
            noise_std=0.0,
        )
        for tick in range(4):
            bus.excite(EmitterBurst("a", tick, 1.0 + 0.0j))
            obs = bus.observe(tick)
            expected_gain = 0.8 * (0.95 ** tick)
            expected_phase = 0.25 + 0.10 * tick
            self.assertAlmostEqual(obs.magnitude, expected_gain, places=9)
            self.assertAlmostEqual(obs.phase_rad, expected_phase, places=9)
            self.assertAlmostEqual(bus.current_medium_gain, expected_gain, places=9)
            self.assertAlmostEqual(bus.current_medium_phase_rad, expected_phase, places=9)

    def test_stochastic_drift_is_reproducible_and_gain_stays_positive(self) -> None:
        bus1 = SimIQBus(phase_drift_std=0.05, gain_drift_std=0.05, seed=99)
        bus2 = SimIQBus(phase_drift_std=0.05, gain_drift_std=0.05, seed=99)
        for tick in range(10):
            bus1.excite(EmitterBurst("a", tick, QPSK_SYMBOLS["Q0"]))
            bus2.excite(EmitterBurst("a", tick, QPSK_SYMBOLS["Q0"]))
            o1 = bus1.observe(tick)
            o2 = bus2.observe(tick)
            self.assertAlmostEqual(o1.raw_i, o2.raw_i, places=12)
            self.assertAlmostEqual(o1.raw_q, o2.raw_q, places=12)
            self.assertGreater(bus1.current_medium_gain, 0.0)

    def test_burst_multipath_echo_persists_on_silent_tick(self) -> None:
        bus = SimIQBus(noise_std=0.0)
        bus.excite(
            EmitterBurst(
                "a",
                1,
                QPSK_SYMBOLS["Q0"],
                ChannelImpairments(multipath_echo_gain=0.30, multipath_echo_phase_rad=0.5),
            )
        )
        obs1 = bus.observe(1)
        self.assertAlmostEqual(abs(obs1.complex_sample - QPSK_SYMBOLS["Q0"]), 0.0, places=12)

        # Tick 2 has NO bursts (silent), yet the 1-tick echo from tick 1 must arrive!
        obs2 = bus.observe(2)
        expected_echo = 0.30 * cmath.exp(1j * 0.5) * QPSK_SYMBOLS["Q0"]
        self.assertEqual(obs2.contributing_sources, ())
        self.assertAlmostEqual(abs(obs2.complex_sample - expected_echo), 0.0, places=12)
        self.assertAlmostEqual(obs2.metadata["echo_magnitude"], 0.30, places=9)

        # Tick 3 is also silent and has no remaining burst echo.
        obs3 = bus.observe(3)
        self.assertAlmostEqual(obs3.magnitude, 0.0, places=12)

    def test_medium_iir_echo_decays_across_multiple_silent_ticks(self) -> None:
        bus = SimIQBus(medium_echo_gain=0.5, medium_echo_phase_rad=0.0, noise_std=0.0)
        bus.excite(EmitterBurst("a", 0, 1.0 + 0.0j))
        self.assertAlmostEqual(bus.observe(0).raw_i, 1.0, places=12)
        self.assertAlmostEqual(bus.observe(1).raw_i, 0.5, places=12)
        self.assertAlmostEqual(bus.observe(2).raw_i, 0.25, places=12)
        self.assertAlmostEqual(bus.observe(3).raw_i, 0.125, places=12)

    def test_invalid_sim_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SimIQBus(uncertainty_sigma=-1.0)
        with self.assertRaises(ValueError):
            SimIQBus(uncertainty_sigma=0.0)
        with self.assertRaises(ValueError):
            SimIQBus(uncertainty_sigma=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SimIQBus(medium_gain=-0.1)
        with self.assertRaises(ValueError):
            SimIQBus(phase_drift_std=-0.01)
        with self.assertRaises(ValueError):
            SimIQBus(gain_drift_std=-0.01)
        with self.assertRaises(ValueError):
            SimIQBus(gain_drift_per_tick=1000.0)
        with self.assertRaises(ValueError):
            SimIQBus(gain_drift_std=1000.0)
        with self.assertRaises(ValueError):
            SimIQBus(medium_echo_gain=-0.2)

    def test_cumulative_gain_overflow_raises_clean_value_error_without_corrupting_tick(self) -> None:
        bus = SimIQBus(medium_gain=1e300, gain_drift_per_tick=40.0, noise_std=0.0)
        bus.observe(0)
        with self.assertRaises(ValueError):
            bus.observe(1)
        self.assertEqual(bus.last_observed_tick, 0)
        self.assertEqual(bus.current_medium_gain, 1e300)


class PilotChannelEstimationTests(unittest.TestCase):
    def test_pilot_equalization_recovers_unknown_channel_gain_and_phase(self) -> None:
        true_gain = 0.65
        true_phase = 1.15
        bus = SimIQBus(
            medium_gain=true_gain,
            medium_phase_rad=true_phase,
            noise_std=0.015,
            uncertainty_sigma=3.0,
            seed=123,
        )
        gate = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45)

        pilot_labels = ("Q0", "Q1", "Q2", "Q3")
        pilots: list[PilotSample] = []
        for tick, label in enumerate(pilot_labels):
            sym = QPSK_SYMBOLS[label]
            bus.excite(EmitterBurst("a", tick, sym))
            bus.excite(EmitterBurst("b", tick, sym))
            obs = bus.observe(tick)
            pilots.append(PilotSample(expected=2.0 * sym, observation=obs))

        est = estimate_channel(pilots, uncertainty_sigma=3.0)
        self.assertAlmostEqual(est.gain, true_gain, delta=0.03)
        self.assertAlmostEqual(est.phase_rad, true_phase, delta=0.05)
        self.assertTrue(est.is_identifiable)
        self.assertGreater(est.noise_std_estimate, 0.0)

        # Data tick: raw observation is rotated & attenuated so raw gate refuses,
        # while equalized observation authorizes with honest non-zero uncertainty.
        data_tick = len(pilot_labels)
        bus.excite(EmitterBurst("a", data_tick, QPSK_SYMBOLS["Q2"]))
        bus.excite(EmitterBurst("b", data_tick, QPSK_SYMBOLS["Q2"]))
        raw_obs = bus.observe(data_tick)
        self.assertEqual(gate.evaluate(raw_obs).status, DecisionStatus.CONFLICT)

        eq_obs = est.equalize(raw_obs)
        self.assertGreater(eq_obs.uncertainty_radius, raw_obs.uncertainty_radius)
        self.assertTrue(eq_obs.metadata["equalized"])
        self.assertEqual(eq_obs.metadata["raw_observation_digest"], raw_obs.digest())

        decision = gate.evaluate(eq_obs)
        self.assertEqual(decision.status, DecisionStatus.AUTHORIZED)
        self.assertEqual(decision.decoded_symbol, "Q2")

    def test_destructive_and_off_lattice_remain_refused_after_equalization(self) -> None:
        bus = SimIQBus(medium_gain=0.7, medium_phase_rad=-0.9, noise_std=0.01, seed=77)
        gate = QAMRefusalGate(expected_quorum=2)

        pilots = []
        for tick, label in enumerate(("Q0", "Q1", "Q2", "Q3")):
            sym = QPSK_SYMBOLS[label]
            bus.excite(EmitterBurst("a", tick, sym))
            bus.excite(EmitterBurst("b", tick, sym))
            pilots.append(PilotSample(2.0 * sym, bus.observe(tick)))
        est = estimate_channel(pilots)

        # Destructive interference
        bus.excite(EmitterBurst("a", 4, QPSK_SYMBOLS["Q0"]))
        bus.excite(EmitterBurst("b", 4, QPSK_SYMBOLS["Q2"]))
        d_dest = gate.evaluate(est.equalize(bus.observe(4)))
        self.assertEqual(d_dest.status, DecisionStatus.CONFLICT)

        # Off-lattice conflict
        bus.excite(EmitterBurst("a", 5, QPSK_SYMBOLS["Q0"]))
        bus.excite(EmitterBurst("b", 5, QPSK_SYMBOLS["Q1"]))
        d_off = gate.evaluate(est.equalize(bus.observe(5)))
        self.assertEqual(d_off.status, DecisionStatus.CONFLICT)

    def test_high_noise_inflates_pilot_residuals_and_triggers_refusal(self) -> None:
        bus = SimIQBus(medium_gain=0.7, medium_phase_rad=0.6, noise_std=0.12, seed=42)
        gate = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45)

        pilots = []
        for tick, label in enumerate(("Q0", "Q1", "Q2", "Q3")):
            sym = QPSK_SYMBOLS[label]
            bus.excite(EmitterBurst("a", tick, sym))
            bus.excite(EmitterBurst("b", tick, sym))
            pilots.append(PilotSample(2.0 * sym, bus.observe(tick)))
        est = estimate_channel(pilots)

        bus.excite(EmitterBurst("a", 4, QPSK_SYMBOLS["Q0"]))
        bus.excite(EmitterBurst("b", 4, QPSK_SYMBOLS["Q0"]))
        eq_obs = est.equalize(bus.observe(4))
        self.assertGreater(eq_obs.uncertainty_radius, 0.45)
        decision = gate.evaluate(eq_obs)
        self.assertEqual(decision.status, DecisionStatus.CONFLICT)

    def test_single_pilot_without_uncertainty_is_rejected(self) -> None:
        obs = PhysicalObservation(
            domain="test.iq",
            symbol_tick=0,
            monotonic_ns=1,
            raw_i=2.0,
            raw_q=0.0,
            phase_rad=0.0,
            magnitude=2.0,
            contributing_sources=("a", "b"),
            uncertainty_radius=0.0,
        )
        with self.assertRaises(ChannelEstimationError):
            estimate_channel([PilotSample(2.0 + 0.0j, obs)])
        with self.assertRaises(ChannelEstimationError):
            estimate_channel([PilotSample(2.0 + 0.0j, obs)], min_pilots=1)

    def test_zero_gain_channel_is_rejected(self) -> None:
        zero_obs = PhysicalObservation(
            domain="test.iq",
            symbol_tick=0,
            monotonic_ns=1,
            raw_i=0.0,
            raw_q=0.0,
            phase_rad=0.0,
            magnitude=0.0,
            contributing_sources=("a",),
        )
        with self.assertRaises(ChannelEstimationError):
            estimate_channel(
                [
                    PilotSample(QPSK_SYMBOLS["Q0"], zero_obs),
                    PilotSample(QPSK_SYMBOLS["Q1"], zero_obs),
                ]
            )

    def test_sliding_pilot_tracker_tracks_drifting_channel_and_ages_uncertainty(self) -> None:
        bus = SimIQBus(
            medium_gain=0.85,
            medium_phase_rad=0.3,
            phase_drift_rad_per_tick=0.018,
            gain_drift_per_tick=-0.003,
            noise_std=0.008,
            seed=314,
        )
        gate = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45)
        tracker = PilotChannelTracker(
            window_size=2,
            min_pilots=2,
            uncertainty_sigma=3.0,
            drift_margin_per_tick=0.02,
        )

        # Interleave 2 fresh pilots before each 2-tick data burst across 24 ticks
        # (total phase drift ~0.43 rad, so raw un-equalized observations fail).
        authorized_data = 0
        payload_cycle = ("Q0", "Q1", "Q2", "Q3")
        tick = 0
        last_raw = None
        for block in range(6):
            for p_idx in range(2):
                p_label = payload_cycle[(block * 2 + p_idx) % 4]
                sym = QPSK_SYMBOLS[p_label]
                bus.excite(EmitterBurst("a", tick, sym))
                bus.excite(EmitterBurst("b", tick, sym))
                tracker.add_pilot(2.0 * sym, bus.observe(tick))
                tick += 1

            for d_idx in range(2):
                d_label = payload_cycle[(block + d_idx) % 4]
                sym = QPSK_SYMBOLS[d_label]
                bus.excite(EmitterBurst("a", tick, sym))
                bus.excite(EmitterBurst("b", tick, sym))
                raw_obs = bus.observe(tick)
                last_raw = raw_obs
                eq_obs = tracker.equalize(raw_obs)
                dec = gate.evaluate(eq_obs)
                self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
                self.assertEqual(dec.decoded_symbol, d_label)
                authorized_data += 1
                tick += 1
        self.assertEqual(authorized_data, 12)
        assert last_raw is not None
        self.assertEqual(gate.evaluate(last_raw).status, DecisionStatus.CONFLICT)

        # Stop sending pilots for many ticks: drift_margin_per_tick eventually
        # makes channel uncertainty unidentifiable -> strict raises, non-strict refuses.
        for _ in range(55):
            bus.excite(EmitterBurst("a", tick, QPSK_SYMBOLS["Q0"]))
            bus.excite(EmitterBurst("b", tick, QPSK_SYMBOLS["Q0"]))
            stale_obs = bus.observe(tick)
            tick += 1
        with self.assertRaises(ChannelEstimationError):
            tracker.equalize(stale_obs, strict=True)
        non_strict = tracker.equalize(stale_obs, strict=False)
        self.assertTrue(non_strict.metadata["channel_unidentifiable"])
        self.assertEqual(gate.evaluate(non_strict).status, DecisionStatus.CONFLICT)

    def test_stale_wide_pilot_window_under_fast_drift_triggers_refusal(self) -> None:
        bus = SimIQBus(
            medium_gain=0.85,
            medium_phase_rad=0.3,
            phase_drift_rad_per_tick=0.05,
            noise_std=0.005,
            seed=9,
        )
        gate = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45)
        pilots = []
        for tick in range(6):
            label = ("Q0", "Q1", "Q2", "Q3")[tick % 4]
            sym = QPSK_SYMBOLS[label]
            bus.excite(EmitterBurst("a", tick, sym))
            bus.excite(EmitterBurst("b", tick, sym))
            pilots.append(PilotSample(2.0 * sym, bus.observe(tick)))
        est = estimate_channel(pilots)
        bus.excite(EmitterBurst("a", 6, QPSK_SYMBOLS["Q0"]))
        bus.excite(EmitterBurst("b", 6, QPSK_SYMBOLS["Q0"]))
        eq_obs = est.equalize(bus.observe(6))
        self.assertEqual(gate.evaluate(eq_obs).status, DecisionStatus.CONFLICT)

    def test_tracker_clears_stale_estimate_on_channel_outage(self) -> None:
        bus = SimIQBus(medium_gain=0.8, noise_std=0.01, seed=1)
        tracker = PilotChannelTracker(window_size=2, min_pilots=2)
        for tick, label in enumerate(("Q0", "Q1")):
            bus.excite(EmitterBurst("a", tick, QPSK_SYMBOLS[label]))
            tracker.add_pilot(QPSK_SYMBOLS[label], bus.observe(tick))
        self.assertIsNotNone(tracker.current_estimate)

        # Channel fades completely to zero across both window slots.
        dead_bus = SimIQBus(medium_gain=0.0, noise_std=0.0, seed=1)
        tracker.add_pilot(QPSK_SYMBOLS["Q2"], dead_bus.observe(0))
        with self.assertRaises(ChannelEstimationError):
            tracker.add_pilot(QPSK_SYMBOLS["Q3"], dead_bus.observe(1))
        self.assertIsNone(tracker.current_estimate)
        with self.assertRaises(ChannelEstimationError):
            tracker.equalize(dead_bus.observe(2))

    def test_channel_est_rejects_zero_sigma_and_domain_mismatch(self) -> None:
        bus_a = SimIQBus(domain_name="dom.a", medium_gain=0.8, noise_std=0.01, seed=1)
        bus_b = SimIQBus(domain_name="dom.b", medium_gain=0.8, noise_std=0.01, seed=2)
        bus_a.excite(EmitterBurst("a", 0, QPSK_SYMBOLS["Q0"]))
        bus_a.excite(EmitterBurst("a", 1, QPSK_SYMBOLS["Q1"]))
        bus_b.excite(EmitterBurst("b", 0, QPSK_SYMBOLS["Q0"]))
        obs_a0 = bus_a.observe(0)
        obs_a1 = bus_a.observe(1)
        obs_b0 = bus_b.observe(0)

        with self.assertRaises(ValueError):
            estimate_channel(
                [PilotSample(QPSK_SYMBOLS["Q0"], obs_a0), PilotSample(QPSK_SYMBOLS["Q1"], obs_a1)],
                uncertainty_sigma=0.0,
            )
        with self.assertRaises(ChannelEstimationError):
            estimate_channel(
                [PilotSample(QPSK_SYMBOLS["Q0"], obs_a0), PilotSample(QPSK_SYMBOLS["Q0"], obs_b0)]
            )

        est_a = estimate_channel(
            [PilotSample(QPSK_SYMBOLS["Q0"], obs_a0), PilotSample(QPSK_SYMBOLS["Q1"], obs_a1)]
        )
        self.assertEqual(est_a.domain, "dom.a")
        with self.assertRaises(ChannelEstimationError):
            est_a.equalize(obs_b0)


if __name__ == "__main__":
    unittest.main()
