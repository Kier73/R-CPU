"""Tier 1: Zero-hardware localhost physical baseline probe.

Probes locally accessible physical sensors (thermal zones, RAPL/ACPI power)
and synthesizes a near-ultrasonic (18 kHz) QPSK WAV test burst for acoustic
loopback experiments using only the Python standard library.
"""

from __future__ import annotations

import json
import math
import platform
import struct
import wave
from pathlib import Path
from typing import Any

from .qam_gate import QPSK_SYMBOLS


def probe_thermal_zones() -> list[dict[str, Any]]:
    """Read Linux sysfs thermal zones (therm.die.core) when present."""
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
            zone_type = (
                type_path.read_text(encoding="utf-8").strip()
                if type_path.exists()
                else "unknown"
            )
            zones.append(
                {
                    "zone": zone_dir.name,
                    "type": zone_type,
                    "temp_c": round(raw_milli_c / 1000.0, 2),
                }
            )
        except (OSError, ValueError):
            continue
    return zones


def probe_power_rapl() -> list[dict[str, Any]]:
    """Read Linux RAPL powercap energy counters (pwr.pdn.rapl) when readable."""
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
            label = (
                name_path.read_text(encoding="utf-8").strip()
                if name_path.exists()
                else domain_dir.name
            )
            domains.append(
                {
                    "domain": domain_dir.name,
                    "name": label,
                    "energy_uj": energy_uj,
                }
            )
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
    """Generate a near-ultrasonic IQ-modulated QPSK WAV file for speaker/mic loopback."""
    samples_per_symbol = int(sample_rate_hz * symbol_duration_s)
    pcm = bytearray()
    total_samples = 0

    for label in symbols:
        sym = QPSK_SYMBOLS[label]
        for n in range(samples_per_symbol):
            t = n / sample_rate_hz
            # Raised-cosine edge taper prevents audible clicks at symbol boundaries
            edge = min(n, samples_per_symbol - 1 - n)
            ramp = min(1.0, edge / max(1, samples_per_symbol // 10))
            val = amplitude * ramp * (
                sym.real * math.cos(2.0 * math.pi * carrier_hz * t)
                - sym.imag * math.sin(2.0 * math.pi * carrier_hz * t)
            )
            clamped = max(-1.0, min(1.0, val))
            pcm.extend(struct.pack("<h", int(clamped * 32767)))
            total_samples += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(bytes(pcm))

    return {
        "wav_path": str(output_path),
        "carrier_hz": carrier_hz,
        "sample_rate_hz": sample_rate_hz,
        "symbols": list(symbols),
        "total_samples": total_samples,
    }


def run_probe() -> dict[str, Any]:
    return {
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "therm.die.core": probe_thermal_zones(),
        "pwr.pdn.rapl": probe_power_rapl(),
    }


if __name__ == "__main__":
    print(json.dumps(run_probe(), indent=2))
