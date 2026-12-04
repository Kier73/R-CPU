"""Passive thermal capture, integrity-checked replay and RC baseline evaluation.

This module is observational only: it never creates a workload or controls fans,
clocks, power limits, or other hardware. Captured sensor values are not presumed
calibrated; PSA conversion requires an explicitly supplied absolute error bound.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .psa import (
    ChannelDescriptor,
    FeatureFrame,
    TimedScalarSample,
    encode_scalar_window,
)

SCHEMA = "rcpu.thermal.capture.v1"


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _validate_utc(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{name} must include a UTC timezone")


@dataclass(frozen=True, slots=True)
class ThermalZoneReading:
    zone: str
    sensor_type: str
    temperature_c: float
    timestamp_ns: int

    def __post_init__(self) -> None:
        if not isinstance(self.zone, str) or not self.zone.strip():
            raise ValueError("thermal zone name must be non-empty")
        if not isinstance(self.sensor_type, str) or not self.sensor_type.strip():
            raise ValueError("thermal sensor type must be non-empty")
        object.__setattr__(self, "temperature_c", _finite(self.temperature_c, "temperature_c"))
        if type(self.timestamp_ns) is not int or self.timestamp_ns < 0:
            raise ValueError("thermal reading timestamp must be a non-negative integer")

    def to_dict(self) -> dict[str, object]:
        return {
            "zone": self.zone,
            "sensor_type": self.sensor_type,
            "temperature_c": self.temperature_c,
            "timestamp_ns": self.timestamp_ns,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "ThermalZoneReading":
        return cls(
            zone=str(value["zone"]),
            sensor_type=str(value["sensor_type"]),
            temperature_c=float(value["temperature_c"]),
            timestamp_ns=int(value["timestamp_ns"]),
        )


@dataclass(frozen=True, slots=True)
class CaptureSample:
    sequence: int
    timestamp_ns: int
    wall_time_utc: str
    thermal_zones: tuple[ThermalZoneReading, ...]
    cpu_busy_fraction: float | None

    def __post_init__(self) -> None:
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if type(self.timestamp_ns) is not int or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        _validate_utc(self.wall_time_utc, "wall_time_utc")
        zones = tuple(self.thermal_zones)
        if any(not isinstance(z, ThermalZoneReading) for z in zones):
            raise TypeError("thermal_zones must contain ThermalZoneReading values")
        if len({z.zone for z in zones}) != len(zones):
            raise ValueError("a capture sample cannot contain duplicate thermal zones")
        if any(z.timestamp_ns > self.timestamp_ns for z in zones):
            raise ValueError("thermal reading timestamp cannot exceed sample timestamp")
        object.__setattr__(self, "thermal_zones", zones)
        if self.cpu_busy_fraction is not None:
            busy = _finite(self.cpu_busy_fraction, "cpu_busy_fraction")
            if not 0.0 <= busy <= 1.0:
                raise ValueError("cpu_busy_fraction must be in [0, 1]")
            object.__setattr__(self, "cpu_busy_fraction", busy)

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "timestamp_ns": self.timestamp_ns,
            "wall_time_utc": self.wall_time_utc,
            "thermal_zones": [z.to_dict() for z in self.thermal_zones],
            "cpu_busy_fraction": self.cpu_busy_fraction,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "CaptureSample":
        raw_zones = value["thermal_zones"]
        if not isinstance(raw_zones, list):
            raise ValueError("thermal_zones must be a JSON array")
        return cls(
            sequence=int(value["sequence"]),
            timestamp_ns=int(value["timestamp_ns"]),
            wall_time_utc=str(value["wall_time_utc"]),
            thermal_zones=tuple(ThermalZoneReading.from_dict(z) for z in raw_zones),
            cpu_busy_fraction=(
                None if value.get("cpu_busy_fraction") is None
                else float(value["cpu_busy_fraction"])
            ),
        )


@dataclass(frozen=True, slots=True)
class ThermalCapture:
    capture_id: str
    created_at_utc: str
    requested_interval_s: float
    host: tuple[tuple[str, str], ...]
    samples: tuple[CaptureSample, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.capture_id, str) or not self.capture_id.strip():
            raise ValueError("capture_id must be non-empty")
        _validate_utc(self.created_at_utc, "created_at_utc")
        interval = _finite(self.requested_interval_s, "requested_interval_s")
        if interval <= 0.0:
            raise ValueError("requested_interval_s must be positive")
        host = tuple(sorted((str(k), str(v)) for k, v in self.host))
        if len({k for k, _ in host}) != len(host):
            raise ValueError("host metadata keys must be unique")
        samples = tuple(self.samples)
        if not samples:
            raise ValueError("capture must contain at least one sample")
        if any(not isinstance(s, CaptureSample) for s in samples):
            raise TypeError("samples must contain CaptureSample values")
        if any(s.sequence != i for i, s in enumerate(samples)):
            raise ValueError("sample sequence must be contiguous from zero")
        if any(b.timestamp_ns <= a.timestamp_ns for a, b in zip(samples, samples[1:])):
            raise ValueError("capture sample timestamps must be strictly increasing")
        object.__setattr__(self, "requested_interval_s", interval)
        object.__setattr__(self, "host", host)
        object.__setattr__(self, "samples", samples)

    def header_dict(self) -> dict[str, object]:
        return {
            "schema": SCHEMA,
            "capture_id": self.capture_id,
            "created_at_utc": self.created_at_utc,
            "requested_interval_s": self.requested_interval_s,
            "host": {key: value for key, value in self.host},
            "cpu_metric": (
                "aggregate /proc/stat busy fraction; system-wide; "
                "each value summarizes the interval ending at that sample"
            ),
            "sensor_time_note": (
                "timestamps are host monotonic read times, not sensor-internal conversion times"
            ),
            "calibration_note": (
                "temperature readings are host-reported values; no sensor accuracy is asserted"
            ),
        }


@dataclass(frozen=True, slots=True)
class ThermalPoint:
    timestamp_ns: int
    temperature_c: float | None
    cpu_busy_fraction: float | None
    sensor_timestamp_ns: int | None = None

    def __post_init__(self) -> None:
        if type(self.timestamp_ns) is not int or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        if self.temperature_c is not None:
            object.__setattr__(self, "temperature_c", _finite(self.temperature_c, "temperature_c"))
        if self.cpu_busy_fraction is not None:
            busy = _finite(self.cpu_busy_fraction, "cpu_busy_fraction")
            if not 0.0 <= busy <= 1.0:
                raise ValueError("cpu_busy_fraction must be in [0, 1]")
            object.__setattr__(self, "cpu_busy_fraction", busy)
        if self.sensor_timestamp_ns is not None:
            if type(self.sensor_timestamp_ns) is not int or self.sensor_timestamp_ns < 0:
                raise ValueError("sensor_timestamp_ns must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class ThermalWindowBatch:
    descriptor: ChannelDescriptor
    frames: tuple[FeatureFrame, ...]
    skipped_windows: int


@dataclass(frozen=True, slots=True)
class ThermalRCEvaluation:
    tau_seconds: float
    equilibrium_at_zero_load_c: float
    equilibrium_load_gain_c: float
    train_rmse_c: float
    test_rmse_c: float
    persistence_test_rmse_c: float
    train_transitions: int
    test_transitions: int
    tau_search_boundary: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "model": "first_order_thermal_rc",
            "tau_seconds": self.tau_seconds,
            "equilibrium_at_zero_load_c": self.equilibrium_at_zero_load_c,
            "equilibrium_load_gain_c": self.equilibrium_load_gain_c,
            "train_rmse_c": self.train_rmse_c,
            "test_rmse_c": self.test_rmse_c,
            "persistence_test_rmse_c": self.persistence_test_rmse_c,
            "train_transitions": self.train_transitions,
            "test_transitions": self.test_transitions,
            "tau_search_boundary": self.tau_search_boundary,
            "input_semantics": "interval-ending system-wide CPU busy fraction",
        }


def read_cpu_counters(path: Path = Path("/proc/stat")) -> tuple[int, ...] | None:
    """Read aggregate Linux CPU counters; unavailable on non-Linux hosts."""
    try:
        first = path.read_text(encoding="ascii").splitlines()[0].split()
    except (OSError, IndexError):
        return None
    if not first or first[0] != "cpu" or len(first) < 5:
        return None
    try:
        counters = tuple(int(value) for value in first[1:])
    except ValueError:
        return None
    if any(value < 0 for value in counters):
        return None
    return counters


def cpu_busy_fraction(
    previous: Sequence[int] | None, current: Sequence[int] | None
) -> float | None:
    """Compute interval CPU busy fraction; unavailable/reset counters yield None."""
    if previous is None or current is None or len(previous) < 4 or len(current) < 4:
        return None
    if len(previous) != len(current):
        return None
    # Linux guest and guest_nice are already included in user and nice.
    # Count only the first eight aggregate fields to avoid double counting.
    delta_total = sum(current[:8]) - sum(previous[:8])
    delta_idle = (current[3] - previous[3])
    if len(current) > 4:
        delta_idle += current[4] - previous[4]  # iowait is treated as idle
    if delta_total <= 0 or delta_idle < 0 or delta_idle > delta_total:
        return None
    return min(1.0, max(0.0, 1.0 - delta_idle / delta_total))


def capture_passive_session(
    *,
    sample_count: int = 60,
    interval_s: float = 1.0,
    zone_probe: Callable[[], Sequence[Mapping[str, object]]] | None = None,
    cpu_counter_reader: Callable[[], Sequence[int] | None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_ns_fn: Callable[[], int] = time.monotonic_ns,
    wall_clock_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> ThermalCapture:
    """Collect passive thermal + system CPU observations; performs no excitation."""
    if type(sample_count) is not int or not 2 <= sample_count <= 100_000:
        raise ValueError("sample_count must be an integer in [2, 100000]")
    interval = _finite(interval_s, "interval_s")
    if not 0.1 <= interval <= 3600.0:
        raise ValueError("interval_s must be in [0.1, 3600]")
    if zone_probe is None:
        from .tier1_probe import probe_thermal_zones
        zone_probe = probe_thermal_zones
    if cpu_counter_reader is None:
        cpu_counter_reader = read_cpu_counters

    created = wall_clock_fn().astimezone(timezone.utc).isoformat()
    samples: list[CaptureSample] = []
    previous_counters: Sequence[int] | None = None
    for sequence in range(sample_count):
        raw_zones = tuple(zone_probe())
        current_counters = cpu_counter_reader()
        busy = cpu_busy_fraction(previous_counters, current_counters)
        previous_counters = current_counters

        read_time = monotonic_ns_fn()
        zones = tuple(
            ThermalZoneReading(
                zone=str(item["zone"]),
                sensor_type=str(item.get("type", "unknown") or "unknown"),
                temperature_c=float(item["temp_c"]),
                timestamp_ns=int(item.get("timestamp_ns", read_time)),
            )
            for item in raw_zones
        )
        sample_time = max([read_time, *(z.timestamp_ns for z in zones)])
        wall_time = wall_clock_fn().astimezone(timezone.utc).isoformat()
        samples.append(CaptureSample(
            sequence=sequence,
            timestamp_ns=sample_time,
            wall_time_utc=wall_time,
            thermal_zones=zones,
            cpu_busy_fraction=busy,
        ))
        if sequence + 1 < sample_count:
            sleep_fn(interval)

    host = tuple(sorted({
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }.items()))
    return ThermalCapture(
        capture_id=str(uuid.uuid4()),
        created_at_utc=created,
        requested_interval_s=interval,
        host=host,
        samples=tuple(samples),
    )


def write_capture(path: Path, capture: ThermalCapture) -> str:
    """Atomically write JSONL with a SHA-256 integrity chain and terminal footer."""
    if not isinstance(capture, ThermalCapture):
        raise TypeError("capture must be ThermalCapture")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = capture.header_dict()
    previous = _digest(header)
    lines = [_canonical({"record_type": "header", "payload": header, "digest": previous})]
    for sample in capture.samples:
        core = {
            "record_type": "sample",
            "payload": sample.to_dict(),
            "previous_digest": previous,
        }
        current = _digest(core)
        lines.append(_canonical({**core, "digest": current}))
        previous = current
    footer_core = {
        "record_type": "footer",
        "sample_count": len(capture.samples),
        "previous_digest": previous,
    }
    lines.append(_canonical({**footer_core, "digest": _digest(footer_core)}))

    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as stream:
            temporary = stream.name
            stream.write("\n".join(lines) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    return previous


def read_capture(path: Path) -> ThermalCapture:
    """Load and verify schema, ordering, footer and every hash-chain link."""
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 3:
        raise ValueError("capture must contain header, at least one sample and footer")
    try:
        envelopes = [json.loads(line) for line in lines]
    except json.JSONDecodeError as exc:
        raise ValueError("capture contains invalid JSONL") from exc
    header_env = envelopes[0]
    if header_env.get("record_type") != "header" or not isinstance(header_env.get("payload"), dict):
        raise ValueError("capture header missing or invalid")
    header = header_env["payload"]
    if header.get("schema") != SCHEMA:
        raise ValueError("unsupported thermal capture schema")
    previous = _digest(header)
    if header_env.get("digest") != previous:
        raise ValueError("capture header digest mismatch")

    footer = envelopes[-1]
    if footer.get("record_type") != "footer":
        raise ValueError("capture footer missing")
    footer_core = {
        "record_type": "footer",
        "sample_count": footer.get("sample_count"),
        "previous_digest": footer.get("previous_digest"),
    }
    if footer.get("digest") != _digest(footer_core):
        raise ValueError("capture footer digest mismatch")

    samples: list[CaptureSample] = []
    for envelope in envelopes[1:-1]:
        if envelope.get("record_type") != "sample" or not isinstance(envelope.get("payload"), dict):
            raise ValueError("unexpected record in capture body")
        if envelope.get("previous_digest") != previous:
            raise ValueError("capture hash chain predecessor mismatch")
        core = {
            "record_type": "sample",
            "payload": envelope["payload"],
            "previous_digest": previous,
        }
        current = _digest(core)
        if envelope.get("digest") != current:
            raise ValueError("capture sample digest mismatch")
        sample = CaptureSample.from_dict(envelope["payload"])
        if sample.sequence != len(samples):
            raise ValueError("capture sample sequence mismatch")
        samples.append(sample)
        previous = current
    if footer_core["previous_digest"] != previous:
        raise ValueError("capture footer does not reference final sample digest")
    if footer_core["sample_count"] != len(samples):
        raise ValueError("capture footer sample count mismatch")
    host = header.get("host")
    if not isinstance(host, dict):
        raise ValueError("capture host metadata missing")
    return ThermalCapture(
        capture_id=str(header["capture_id"]),
        created_at_utc=str(header["created_at_utc"]),
        requested_interval_s=float(header["requested_interval_s"]),
        host=tuple((str(k), str(v)) for k, v in host.items()),
        samples=tuple(samples),
    )


def thermal_points(capture: ThermalCapture, zone_name: str) -> tuple[ThermalPoint, ...]:
    if not isinstance(capture, ThermalCapture):
        raise TypeError("capture must be ThermalCapture")
    if not isinstance(zone_name, str) or not zone_name.strip():
        raise ValueError("zone_name must be non-empty")
    points: list[ThermalPoint] = []
    for sample in capture.samples:
        reading = next((z for z in sample.thermal_zones if z.zone == zone_name), None)
        points.append(ThermalPoint(
            timestamp_ns=sample.timestamp_ns,
            temperature_c=None if reading is None else reading.temperature_c,
            cpu_busy_fraction=sample.cpu_busy_fraction,
            sensor_timestamp_ns=None if reading is None else reading.timestamp_ns,
        ))
    return tuple(points)


def encode_thermal_windows(
    points: Sequence[ThermalPoint],
    *,
    zone_name: str,
    channel_id: int,
    uncertainty_c: float,
    window_size: int = 5,
    stride: int = 1,
) -> ThermalWindowBatch:
    """Create PSA windows only with a caller-supplied absolute temperature bound."""
    if uncertainty_c is None:
        raise ValueError("uncertainty_c must be explicitly supplied")
    error_bound = _finite(uncertainty_c, "uncertainty_c")
    if error_bound < 0:
        raise ValueError("uncertainty_c must be non-negative")
    points = tuple(points)
    if len(points) < 2:
        raise ValueError("at least two thermal points are required")
    if type(window_size) is not int or window_size < 2 or window_size > len(points):
        raise ValueError("window_size must be between 2 and point count")
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    deltas = [b.timestamp_ns - a.timestamp_ns for a, b in zip(points, points[1:])]
    if any(delta <= 0 for delta in deltas):
        raise ValueError("thermal point timestamps must be strictly increasing")
    median_delta = statistics.median(deltas)
    nominal_rate = 1_000_000_000.0 / median_delta
    descriptor = ChannelDescriptor(
        channel_id=channel_id,
        source_kind=f"linux-sysfs-thermal-zone:{zone_name}",
        unit="degC",
        nominal_rate_hz=nominal_rate,
        max_age_ns=max(int(max(deltas) * 2), 1),
        calibration_id="operator-supplied-absolute-error-bound",
    )
    frames: list[FeatureFrame] = []
    skipped = 0
    for start in range(0, len(points) - window_size + 1, stride):
        window = points[start:start + window_size]
        samples = tuple(
            TimedScalarSample(
                timestamp_ns=point.timestamp_ns,
                value=point.temperature_c,
                uncertainty=error_bound if point.temperature_c is not None else None,
            )
            for point in window
        )
        try:
            frames.append(encode_scalar_window(samples, descriptor))
        except ValueError as exc:
            if "at least two valid samples" in str(exc):
                skipped += 1
                continue
            raise
    return ThermalWindowBatch(descriptor, tuple(frames), skipped)


def fit_thermal_rc_baseline(
    points: Sequence[ThermalPoint],
    *,
    train_fraction: float = 0.7,
    candidate_count: int = 96,
) -> ThermalRCEvaluation:
    """Fit a first-order RC response and score chronologically held-out transitions.

    Model:
        T[k+1] = a*T[k] + (1-a)*(beta0 + beta1*u[k+1])
        a = exp(-delta_t/tau)
    where u[k+1] is the system CPU busy fraction measured over the interval
    ending at sample k+1. This is an exploratory phenomenological baseline.
    """
    fraction = _finite(train_fraction, "train_fraction")
    if not 0.5 <= fraction < 0.9:
        raise ValueError("train_fraction must be in [0.5, 0.9)")
    if type(candidate_count) is not int or candidate_count < 16:
        raise ValueError("candidate_count must be an integer >= 16")
    points = tuple(points)
    transitions: list[tuple[float, float, float, float]] = []
    if any(b.timestamp_ns <= a.timestamp_ns for a, b in zip(points, points[1:])):
        raise ValueError("thermal point timestamps must be strictly increasing")
    for left, right in zip(points, points[1:]):
        if (
            left.temperature_c is None
            or right.temperature_c is None
            or right.cpu_busy_fraction is None
        ):
            continue
        dt = (right.timestamp_ns - left.timestamp_ns) / 1_000_000_000.0
        transitions.append((
            dt, left.temperature_c, right.temperature_c, right.cpu_busy_fraction
        ))
    if len(transitions) < 8:
        raise ValueError("at least eight complete temperature/workload transitions are required")
    split = int(len(transitions) * fraction)
    if split < 5 or len(transitions) - split < 2:
        raise ValueError("insufficient transitions for chronological train/test split")
    train, test = transitions[:split], transitions[split:]
    min_dt = min(item[0] for item in train)
    total_time = sum(item[0] for item in train)
    tau_min = max(min_dt / 100.0, 1e-3)
    tau_max = max(total_time * 10.0, tau_min * 10.0)

    def regress(tau: float) -> tuple[float, float, float]:
        transformed: list[tuple[float, float]] = []
        for dt, t0, t1, load in train:
            one_minus_a = -math.expm1(-dt / tau)
            if one_minus_a <= 0:
                continue
            target = (t1 - math.exp(-dt / tau) * t0) / one_minus_a
            transformed.append((load, target))
        mean_u = sum(u for u, _ in transformed) / len(transformed)
        mean_y = sum(y for _, y in transformed) / len(transformed)
        variance = sum((u - mean_u) ** 2 for u, _ in transformed)
        if variance <= 1e-12:
            raise ValueError("training workload input has insufficient variation")
        beta1 = sum((u - mean_u) * (y - mean_y) for u, y in transformed) / variance
        beta0 = mean_y - beta1 * mean_u
        error = 0.0
        for dt, t0, t1, load in train:
            a = math.exp(-dt / tau)
            predicted = a * t0 + (1.0 - a) * (beta0 + beta1 * load)
            error += (predicted - t1) ** 2
        return beta0, beta1, error

    taus = [
        tau_min * (tau_max / tau_min) ** (index / (candidate_count - 1))
        for index in range(candidate_count)
    ]
    fitted: list[tuple[float, float, float, float, int]] = []
    for index, tau in enumerate(taus):
        try:
            beta0, beta1, error = regress(tau)
            fitted.append((error, tau, beta0, beta1, index))
        except (ValueError, OverflowError, ZeroDivisionError):
            continue
    if not fitted:
        raise ValueError("unable to fit RC baseline; workload or time variation is insufficient")
    _, best_tau, beta0, beta1, best_index = min(fitted, key=lambda item: item[0])

    def rmse(items: Sequence[tuple[float, float, float, float]], model: bool) -> float:
        squared = []
        for dt, t0, observed, load in items:
            if model:
                a = math.exp(-dt / best_tau)
                predicted = a * t0 + (1.0 - a) * (beta0 + beta1 * load)
            else:
                predicted = t0
            squared.append((predicted - observed) ** 2)
        return math.sqrt(sum(squared) / len(squared))

    return ThermalRCEvaluation(
        tau_seconds=best_tau,
        equilibrium_at_zero_load_c=beta0,
        equilibrium_load_gain_c=beta1,
        train_rmse_c=rmse(train, True),
        test_rmse_c=rmse(test, True),
        persistence_test_rmse_c=rmse(test, False),
        train_transitions=len(train),
        test_transitions=len(test),
        tau_search_boundary=(best_index == 0 or best_index == candidate_count - 1),
    )


def capture_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Passively record R-CPU thermal and CPU telemetry.")
    parser.add_argument("output", type=Path, help="destination JSONL capture")
    parser.add_argument("--samples", type=int, default=60, help="number of snapshots (default: 60)")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between snapshots (default: 1)")
    args = parser.parse_args(argv)
    capture = capture_passive_session(sample_count=args.samples, interval_s=args.interval)
    final_digest = write_capture(args.output, capture)
    print(json.dumps({
        "capture_id": capture.capture_id,
        "samples": len(capture.samples),
        "thermal_zone_names": sorted({
            zone.zone for sample in capture.samples for zone in sample.thermal_zones
        }),
        "cpu_intervals_available": sum(s.cpu_busy_fraction is not None for s in capture.samples),
        "final_digest": final_digest,
        "output": str(args.output),
    }, indent=2))
    return 0


def analyze_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay and evaluate an R-CPU thermal capture.")
    parser.add_argument("capture", type=Path)
    parser.add_argument("--zone", required=True)
    parser.add_argument(
        "--uncertainty-c", required=True, type=float,
        help="caller-supplied absolute temperature error bound in degrees C",
    )
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    args = parser.parse_args(argv)

    capture = read_capture(args.capture)
    points = thermal_points(capture, args.zone)
    batch = encode_thermal_windows(
        points, zone_name=args.zone, channel_id=0,
        uncertainty_c=args.uncertainty_c, window_size=args.window_size,
        stride=args.stride,
    )
    try:
        model: dict[str, object] | None = fit_thermal_rc_baseline(points).to_dict()
        model_error = None
    except ValueError as exc:
        model, model_error = None, str(exc)

    report = {
        "capture_id": capture.capture_id,
        "zone": args.zone,
        "measurement_warning": (
            "the supplied uncertainty bound is an operator assertion, not hardware calibration"
        ),
        "uncertainty_c": args.uncertainty_c,
        "psa_channel_descriptor_digest": batch.descriptor.digest(),
        "psa_windows_encoded": len(batch.frames),
        "psa_windows_skipped": batch.skipped_windows,
        "psa_feature_frame_digests": [frame.digest() for frame in batch.frames],
        "thermal_rc_evaluation": model,
        "thermal_rc_unavailable_reason": model_error,
    }
    output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0
