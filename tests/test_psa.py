from __future__ import annotations

import math
import unittest

from rcpu.psa import (
    ChannelDescriptor, FeatureFlag, FeatureFrame, SparseCoupling,
    StaleFrameError, StateBlock, TimedScalarSample, diff, dot,
    encode_scalar_window, energy, leak, q16_16_add, q16_16_dot,
    q16_16_from_float, q16_16_mac, q16_16_mul, q16_16_to_float,
    validate_frame_freshness,
)


class PSAContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.descriptor = ChannelDescriptor(
            channel_id=7, source_kind="linux-thermal-zone", unit="degC",
            nominal_rate_hz=1.0, max_age_ns=5_000_000_000,
            calibration_id="sysfs-reported-v1", scale=1.0, offset=0.0,
            minimum=-20.0, maximum=150.0,
        )

    def test_descriptor_calibration_propagates_uncertainty(self) -> None:
        descriptor = ChannelDescriptor(
            channel_id=1, source_kind="test", unit="scaled",
            nominal_rate_hz=2.0, max_age_ns=10, calibration_id="linear-v1",
            scale=2.0, offset=3.0,
        )
        self.assertEqual(descriptor.calibrate(4.0, 0.25), (11.0, 0.5))

    def test_descriptor_rejects_invalid_identity_and_range(self) -> None:
        with self.assertRaises(ValueError):
            ChannelDescriptor(65536, "test", "x", 1.0, 10, "cal")
        with self.assertRaises(ValueError):
            ChannelDescriptor(1, "test", "x", 1.0, 10, "cal", minimum=2, maximum=1)

    def test_scalar_encoder_produces_level_slope_and_energy(self) -> None:
        frame = encode_scalar_window((
            TimedScalarSample(0, 20.0, 0.1),
            TimedScalarSample(1_000_000_000, 22.0, 0.1),
            TimedScalarSample(2_000_000_000, 24.0, 0.2),
        ), self.descriptor)
        self.assertEqual(frame.feature_names, ("level", "slope_per_second", "mean_square_energy"))
        self.assertEqual(frame.values, (24.0, 2.0, (400.0 + 484.0 + 576.0) / 3.0))
        self.assertEqual(frame.uncertainty[0], 0.2)
        self.assertAlmostEqual(frame.uncertainty[1], 0.15)
        expected = (2*20*0.1 + 0.1**2 + 2*22*0.1 + 0.1**2 + 2*24*0.2 + 0.2**2) / 3
        self.assertAlmostEqual(frame.uncertainty[2], expected)
        self.assertEqual(frame.confidence, 1.0)
        self.assertEqual(frame.flags, FeatureFlag.NONE)

    def test_missing_sample_is_flagged_not_silently_zero_filled(self) -> None:
        frame = encode_scalar_window((
            TimedScalarSample(0, 20.0, 0.0),
            TimedScalarSample(1_000_000_000, None),
            TimedScalarSample(2_000_000_000, 24.0, 0.0),
        ), self.descriptor)
        self.assertEqual(frame.confidence, 2 / 3)
        self.assertTrue(frame.flags & FeatureFlag.MISSING_SAMPLES)
        self.assertEqual(frame.feature("level"), 24.0)
        state = StateBlock(1, 0, (0.0,), (0.0,), (0.1,), (-100.0,), (100.0,))
        with self.assertRaises(ValueError):
            state.transition(frame, self.descriptor, ((1.0, 0.0, 0.0),), now_ns=2_000_000_000)

    def test_unknown_measurement_uncertainty_is_not_treated_as_zero(self) -> None:
        with self.assertRaises(ValueError):
            encode_scalar_window((
                TimedScalarSample(0, 20.0),
                TimedScalarSample(1_000_000_000, 21.0, 0.0),
            ), self.descriptor)
        with self.assertRaises(ValueError):
            self.descriptor.calibrate(20.0)

    def test_encoder_requires_two_valid_samples_and_strict_time(self) -> None:
        with self.assertRaises(ValueError):
            encode_scalar_window((TimedScalarSample(0, 1.0, 0.0),
                                  TimedScalarSample(1, None)), self.descriptor)
        with self.assertRaises(ValueError):
            encode_scalar_window((TimedScalarSample(1, 1.0, 0.0),
                                  TimedScalarSample(1, 2.0, 0.0)), self.descriptor)

    def test_freshness_checks_channel_and_age(self) -> None:
        frame = encode_scalar_window((
            TimedScalarSample(0, 20.0, 0.0),
            TimedScalarSample(1_000_000_000, 21.0, 0.0),
        ), self.descriptor)
        validate_frame_freshness(frame, self.descriptor, 2_000_000_000)
        with self.assertRaises(StaleFrameError):
            validate_frame_freshness(frame, self.descriptor, 7_000_000_001)
        other = ChannelDescriptor(8, "test", "x", 1.0, 10, "cal")
        with self.assertRaises(ValueError):
            validate_frame_freshness(frame, other, 2_000_000_000)
        with self.assertRaises(StaleFrameError):
            validate_frame_freshness(frame, self.descriptor, 999_999_999)

    def test_state_transition_handles_elapsed_time_sparse_edges_and_error(self) -> None:
        frame = FeatureFrame(1_000_000_000, 7, "source-digest", ("x",), (2.0,), (0.1,), 1.0)
        state = StateBlock(
            2, 0, (1.0, 0.5), (0.2, 0.1),
            (math.log(2.0), 0.0), (-10.0, -10.0), (10.0, 10.0),
        )
        updated = state.transition(
            frame, self.descriptor, ((3.0,), (0.0,)),
            couplings=(SparseCoupling(0, 1, 0.5),), now_ns=1_000_000_000,
        )
        self.assertEqual(updated.values, (6.5, 1.0))
        self.assertAlmostEqual(updated.uncertainty[0], 0.5*0.2 + 3.0*0.1)
        self.assertAlmostEqual(updated.uncertainty[1], 0.2)

    def test_state_transition_rejects_stale_future_and_out_of_order_frames(self) -> None:
        frame = FeatureFrame(2, 7, "d", ("x",), (1.0,), (0.0,), 1.0)
        state = StateBlock(1, 0, (0.0,), (0.0,), (0.0,), (-2.0,), (2.0,))
        with self.assertRaises(StaleFrameError):
            state.transition(frame, self.descriptor, ((1.0,),), now_ns=5_000_000_003)
        self.assertEqual(state.transition(frame, self.descriptor, ((1.0,),), now_ns=2).values, (1.0,))
        old_state = StateBlock(1, 3, (0.0,), (0.0,), (0.0,), (-2.0,), (2.0,))
        with self.assertRaises(ValueError):
            old_state.transition(frame, self.descriptor, ((1.0,),), now_ns=2)

    def test_state_transition_clamps_nominal_state_without_shrinking_error(self) -> None:
        frame = FeatureFrame(1, 7, "d", ("x",), (10.0,), (2.0,), 1.0)
        state = StateBlock(1, 0, (0.0,), (0.5,), (0.0,), (-1.0,), (1.0,))
        updated = state.transition(frame, self.descriptor, ((1.0,),), now_ns=1)
        self.assertEqual(updated.values, (1.0,))
        self.assertEqual(updated.uncertainty, (2.5,))


class PSAOperatorTests(unittest.TestCase):
    def test_scalar_operators(self) -> None:
        self.assertEqual(diff(4.0, 1.5), 2.5)
        self.assertEqual(energy((1.0, -2.0, 3.0)), 14.0)
        self.assertEqual(leak(10.0, 2.0, 0.75), 8.0)
        self.assertEqual(dot((1.0, 2.0), (3.0, 4.0)), 11.0)
        with self.assertRaises(ValueError):
            dot((1.0,), (1.0, 2.0))

    def test_q16_16_conversion_and_arithmetic(self) -> None:
        one, two = q16_16_from_float(1.0), q16_16_from_float(2.0)
        self.assertEqual(q16_16_to_float(q16_16_mul(one, two)), 2.0)
        self.assertEqual(q16_16_to_float(q16_16_mac(one, two, one)), 3.0)
        self.assertEqual(q16_16_to_float(q16_16_dot((one, two), (two, one))), 4.0)
        self.assertEqual(q16_16_add((1 << 31) - 1, one), (1 << 31) - 1)
        with self.assertRaises(OverflowError):
            q16_16_from_float(32768.0)
        with self.assertRaises(ValueError):
            q16_16_to_float(1 << 40)


if __name__ == "__main__":
    unittest.main()
