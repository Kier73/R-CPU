"""Tier 1 host probes and QPSK acoustic test-wave generation.

These helpers inspect readable Linux counters and generate a WAV file. They
do not capture microphone input or claim that acoustic loopback was observed.
"""

from __future__ import annotations

import json
import math
import platform
import struct
import time
import wave
from pathlib import Path
from typing import Any

from .qam_gate import QPSK_SYMBOLS


def probe_thermal_zones() -> list[dict[str, Any]]:
    """Read Linux sysfs thermal zones when present and readable."""
    zones: list[dict[str, Any]] = []
    root = Path("/sys/class/thermal")
    if not root.exists():
        return zones
    for zone_dir in sorted(root.glob("thermal_zone*")):
        temp_path = zone_dir / "temp"
        type_path = zone_dir / "type"
        if not temp_path.exists():
            continue
        try:
            raw_milli_c = int(temp_path.read_text(encoding="utf-8").strip())
            zone_type = type_path.read_text(encoding="utf-8").strip() if type_path.exists() else "unknown"
            zones.append({
                "zone": zone_dir.name,
                "type": zone_type,
                "temp_c": round(raw_milli_c / 1000.0, 2),
                # Host read time, not the sensor's internal sampling instant.
                "timestamp_ns": time.monotonic_ns(),
            })
        except (OSError, ValueError):
            continue
    return zones


def probe_power_rapl() -> list[dict[str, Any]]:
    """Read Linux RAPL energy counters when present and readable."""
    domains: list[dict[str, Any]] = []
    root = Path("/sys/class/powercap")
    if not root.exists():
        return domains
    for domain_dir in sorted(root.glob("intel-rapl*")):
        energy_path = domain_dir / "energy_uj"
        name_path = domain_dir / "name"
        if not energy_path.exists():
            continue
        try:
            energy_uj = int(energy_path.read_text(encoding="utf-8").strip())
            label = name_path.read_text(encoding="utf-8").strip() if name_path.exists() else domain_dir.name
            domains.append({"domain": domain_dir.name, "name": label, "energy_uj": energy_uj})
        except (OSError, ValueError):
            continue
    return domains


def generate_acoustic_qpsk_wav(
    output_path: Path,
    symbols: tuple[str, ...] = ("Q0", "Q1", "Q2", "Q3"),
    *,
    carrier_hz: float = 18_000.0,
    sample_rate_hz: int = 48_000,
    symbol_duration_s: float = 0.05,
    amplitude: float = 0.35,
) -> dict[str, Any]:
    """Generate a mono QPSK phase-coded WAV signal for a later loopback test."""
    carrier_hz = float(carrier_hz)
    symbol_duration_s = float(symbol_duration_s)
    amplitude = float(amplitude)
    if type(sample_rate_hz) is not int or sample_rate_hz < 2:
        raise ValueError("sample_rate_hz must be an integer >= 2")
    if not math.isfinite(carrier_hz) or not 0.0 < carrier_hz < sample_rate_hz / 2:
        raise ValueError("carrier_hz must lie strictly below the Nyquist frequency")
    if not math.isfinite(symbol_duration_s) or symbol_duration_s <= 0.0:
        raise ValueError("symbol_duration_s must be finite and positive")
    if not math.isfinite(amplitude) or not 0.0 < amplitude <= 1.0:
        raise ValueError("amplitude must be in (0, 1]")
    unknown = set(symbols) - set(QPSK_SYMBOLS)
    if unknown:
        raise ValueError(f"unknown QPSK symbols: {sorted(unknown)}")
    samples_per_symbol = int(sample_rate_hz * symbol_duration_s)
    if samples_per_symbol < 2:
        raise ValueError("symbol duration must contain at least two samples")

    pcm = bytearray()
    for label in symbols:
        symbol = QPSK_SYMBOLS[label]
        for n in range(samples_per_symbol):
            t = n / sample_rate_hz
            edge = min(n, samples_per_symbol - 1 - n)
            ramp = min(1.0, edge / max(1, samples_per_symbol // 10))
            value = amplitude * ramp * (
                symbol.real * math.cos(2.0 * math.pi * carrier_hz * t)
                - symbol.imag * math.sin(2.0 * math.pi * carrier_hz * t)
            )
            clamped = max(-1.0, min(1.0, value))
            pcm.extend(struct.pack("<h", int(clamped * 32767)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        wav.writeframes(bytes(pcm))
    return {
        "wav_path": str(output_path),
        "carrier_hz": carrier_hz,
        "sample_rate_hz": sample_rate_hz,
        "symbols": list(symbols),
        "samples_per_symbol": samples_per_symbol,
        "total_samples": samples_per_symbol * len(symbols),
    }


def run_probe() -> dict[str, Any]:
    return {
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "thermal_zones": probe_thermal_zones(),
        "rapl_domains": probe_power_rapl(),
    }


if __name__ == "__main__":
    print(json.dumps(run_probe(), indent=2))
