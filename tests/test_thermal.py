from __future__ import annotations

import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rcpu.thermal import (
    CaptureSample,
    ThermalCapture,
    ThermalPoint,
    ThermalZoneReading,
    capture_passive_session,
    cpu_busy_fraction,
    encode_thermal_windows,
    fit_thermal_rc_baseline,
    read_capture,
    thermal_points,
    write_capture,
)


def synthetic_capture() -> ThermalCapture:
    base_time = datetime(2026, 12, 4, tzinfo=timezone.utc)
    samples = []
    for index, temperature in enumerate((35.0, 35.5, 36.0, 36.5, 37.0)):
        timestamp = (index + 1) * 1_000_000_000
        samples.append(CaptureSample(
            sequence=index,
            timestamp_ns=timestamp,
            wall_time_utc=(base_time + timedelta(seconds=index)).isoformat(),
            thermal_zones=(
                ThermalZoneReading(
                    "thermal_zone0", "x86_pkg_temp", temperature, timestamp - 1
                ),
            ),
            cpu_busy_fraction=None if index == 0 else 0.25 + 0.1 * (index % 2),
        ))
    return ThermalCapture(
        capture_id="test-session",
        created_at_utc=base_time.isoformat(),
        requested_interval_s=1.0,
        host=(("machine", "test"), ("system", "test")),
        samples=tuple(samples),
    )


class CaptureIntegrityTests(unittest.TestCase):
    def test_jsonl_round_trip_preserves_records_and_chain(self) -> None:
        capture = synthetic_capture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "capture.jsonl"
            digest = write_capture(path, capture)
            restored = read_capture(path)
        self.assertEqual(restored, capture)
        self.assertEqual(len(digest), 64)

    def test_tampering_with_sample_is_detected(self) -> None:
        capture = synthetic_capture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "capture.jsonl"
            write_capture(path, capture)
            lines = path.read_text(encoding="utf-8").splitlines()
            sample = json.loads(lines[1])
            sample["payload"]["thermal_zones"][0]["temperature_c"] = 99.0
            lines[1] = json.dumps(sample, sort_keys=True, separators=(",", ":"))
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest"):
                read_capture(path)

    def test_missing_footer_is_rejected(self) -> None:
        capture = synthetic_capture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "capture.jsonl"
            write_capture(path, capture)
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "footer"):
                read_capture(path)

    def test_capture_records_validate_time_and_sensor_identity(self) -> None:
        with self.assertRaises(ValueError):
            ThermalZoneReading("", "sensor", 30.0, 1)
        with self.assertRaises(ValueError):
            CaptureSample(
                0, 1, "2026-12-04T00:00:00", (), None
            )


class PassiveCaptureTests(unittest.TestCase):
    def test_cpu_busy_fraction_uses_idle_plus_iowait(self) -> None:
        previous = (100, 0, 50, 100, 10)
        current = (120, 0, 60, 105, 15)
        self.assertAlmostEqual(cpu_busy_fraction(previous, current), 0.75)
        # Guest fields are already included in user/nice and must not be counted twice.
        previous_guest = (100, 0, 50, 100, 10, 0, 0, 0, 0, 0)
        current_guest = (120, 0, 60, 105, 15, 0, 0, 0, 50, 0)
        self.assertAlmostEqual(cpu_busy_fraction(previous_guest, current_guest), 0.75)
        self.assertIsNone(cpu_busy_fraction(previous, previous))

    def test_capture_session_is_passive_and_timestamps_interval_workload(self) -> None:
        clock_values = iter((10, 20, 30))
        counter_values = iter((
            (100, 0, 50, 100, 10),
            (120, 0, 60, 105, 15),
            (140, 0, 70, 110, 20),
        ))
        probe_index = 0

        def probe():
            nonlocal probe_index
            probe_index += 1
            timestamp = probe_index * 10 - 1
            return [{
                "zone": "thermal_zone0",
                "type": "mock",
                "temp_c": 30.0 + probe_index,
                "timestamp_ns": timestamp,
            }]

        capture = capture_passive_session(
            sample_count=3,
            interval_s=0.1,
            zone_probe=probe,
            cpu_counter_reader=lambda: next(counter_values),
            sleep_fn=lambda _: None,
            monotonic_ns_fn=lambda: next(clock_values),
            wall_clock_fn=lambda: datetime(2026, 12, 4, tzinfo=timezone.utc),
        )
        self.assertEqual(len(capture.samples), 3)
        self.assertIsNone(capture.samples[0].cpu_busy_fraction)
        self.assertAlmostEqual(capture.samples[1].cpu_busy_fraction, 0.75)
        self.assertAlmostEqual(capture.samples[2].cpu_busy_fraction, 0.75)
        self.assertEqual(capture.samples[2].thermal_zones[0].temperature_c, 33.0)

    def test_thermal_series_preserves_sensor_gaps(self) -> None:
        capture = synthetic_capture()
        modified = list(capture.samples)
        modified[2] = CaptureSample(
            sequence=2,
            timestamp_ns=3_000_000_000,
            wall_time_utc=modified[2].wall_time_utc,
            thermal_zones=(),
            cpu_busy_fraction=modified[2].cpu_busy_fraction,
        )
        missing_capture = ThermalCapture(
            capture.capture_id, capture.created_at_utc, capture.requested_interval_s,
            capture.host, tuple(modified),
        )
        points = thermal_points(missing_capture, "thermal_zone0")
        self.assertIsNone(points[2].temperature_c)
        self.assertEqual(points[2].cpu_busy_fraction, modified[2].cpu_busy_fraction)


class ThermalPSAIntegrationTests(unittest.TestCase):
    def test_thermal_windows_require_explicit_uncertainty(self) -> None:
        points = thermal_points(synthetic_capture(), "thermal_zone0")
        with self.assertRaises(TypeError):
            encode_thermal_windows(points, zone_name="thermal_zone0", channel_id=1)  # type: ignore[call-arg]
        batch = encode_thermal_windows(
            points, zone_name="thermal_zone0", channel_id=1, uncertainty_c=0.25,
            window_size=3, stride=1,
        )
        self.assertEqual(batch.descriptor.unit, "degC")
        self.assertEqual(batch.descriptor.calibration_id, "operator-supplied-absolute-error-bound")
        self.assertEqual(len(batch.frames), 3)
        self.assertAlmostEqual(batch.frames[0].uncertainty[0], 0.25)

    def test_missing_thermal_sample_is_a_gap_not_zero(self) -> None:
        points = (
            ThermalPoint(0, 30.0, None),
            ThermalPoint(1_000_000_000, None, 0.2),
            ThermalPoint(2_000_000_000, 32.0, 0.3),
            ThermalPoint(3_000_000_000, None, 0.4),
            ThermalPoint(4_000_000_000, 33.0, 0.5),
        )
        batch = encode_thermal_windows(
            points, zone_name="thermal_zone0", channel_id=1, uncertainty_c=0.1,
            window_size=3,
        )
        self.assertEqual(batch.skipped_windows, 1)
        self.assertEqual(len(batch.frames), 2)
        self.assertTrue(all(abs(frame.confidence - 2 / 3) < 1e-12 for frame in batch.frames))

    def test_thermal_rc_model_beats_persistence_on_held_out_synthetic_data(self) -> None:
        tau, beta0, beta1, dt = 7.0, 32.0, 15.0, 1.0
        loads = (0.1, 0.9, 0.2, 0.7, 0.35, 0.8, 0.05, 0.6, 0.4, 0.95)
        retention = math.exp(-dt / tau)
        temperature = 33.0
        points = [ThermalPoint(0, temperature, None)]
        for index in range(1, 181):
            load = loads[(index - 1) % len(loads)]
            temperature = retention * temperature + (1 - retention) * (beta0 + beta1 * load)
            points.append(ThermalPoint(index * 1_000_000_000, temperature, load))

        result = fit_thermal_rc_baseline(points, train_fraction=0.7, candidate_count=160)
        self.assertGreater(result.tau_seconds, 4.0)
        self.assertLess(result.tau_seconds, 11.0)
        self.assertLess(result.test_rmse_c, 0.05)
        self.assertLess(result.test_rmse_c, result.persistence_test_rmse_c)
        self.assertGreater(result.train_transitions, result.test_transitions)

    def test_model_rejects_insufficient_or_constant_workload(self) -> None:
        points = tuple(
            ThermalPoint(i * 1_000_000_000, 30.0 + i * 0.1, 0.5 if i else None)
            for i in range(10)
        )
        with self.assertRaisesRegex(ValueError, "variation"):
            fit_thermal_rc_baseline(points)


if __name__ == "__main__":
    unittest.main()
