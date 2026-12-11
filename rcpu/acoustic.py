"""Tier 1 acoustic QPSK transmit/receive path (offline WAV/loopback + optional live capture).

Core demodulation, phase-invariant pilot frame synchronization, residual noise
estimation, and WAV I/O use only the Python standard library so R-CPU keeps
zero mandatory runtime dependencies.

Optional live speaker-to-microphone loopback capture uses ``sounddevice`` and
``numpy`` via lazy imports when those packages are installed.

Provenance rule: an offline WAV file or simulated PCM buffer always reports
``is_live_capture=False`` and never claims physical acoustic loopback reception.
"""

from __future__ import annotations

import array
import cmath
import math
import random
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .address_space import AddressDomain, PhysicalObservation, now_monotonic_ns
from .channel_est import ChannelEstimate, PilotSample, estimate_channel
from .qam_gate import QPSK_SYMBOLS


class AcousticCaptureError(RuntimeError):
    """Raised when acoustic capture, WAV decoding, or frame synchronization fails."""


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _non_negative(value: float, name: str) -> float:
    number = _finite(value, name)
    if number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _positive(value: float, name: str) -> float:
    number = _finite(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    return number


# Aperiodic low-sidelobe QPSK sync preamble covering all four quadrants
# (max pure aperiodic sidelobe 0.2357; avoids the 1.000 single-symbol slip
# ambiguity of periodic constant-rotation chirps such as Q0-Q1-Q2-Q3).
DEFAULT_PILOT_PREAMBLE: tuple[str, ...] = ("Q0", "Q0", "Q1", "Q3", "Q2", "Q1")


@dataclass(frozen=True, slots=True)
class AcousticFrameConfig:
    """Sampling, carrier, and pilot-framing parameters for QPSK acoustic packets."""

    carrier_hz: float = 18_000.0
    sample_rate_hz: int = 48_000
    symbol_duration_s: float = 0.05
    pilot_symbols: tuple[str, ...] = DEFAULT_PILOT_PREAMBLE
    amplitude: float = 0.35
    lead_silence_s: float = 0.05
    trail_silence_s: float = 0.05
    ramp_fraction: float = 0.10
    core_trim_fraction: float = 0.15
    continuous_carrier: bool = True
    uncertainty_sigma: float = 3.0
    expected_quorum: int = 1

    def __post_init__(self) -> None:
        if type(self.sample_rate_hz) is not int or self.sample_rate_hz < 8:
            raise ValueError("sample_rate_hz must be an integer >= 8")
        carrier_hz = _finite(self.carrier_hz, "carrier_hz")
        if not 0.0 < carrier_hz < self.sample_rate_hz / 2.0:
            raise ValueError("carrier_hz must lie strictly below Nyquist")
        symbol_duration_s = _finite(self.symbol_duration_s, "symbol_duration_s")
        if symbol_duration_s <= 0.0:
            raise ValueError("symbol_duration_s must be positive")
        amplitude = _finite(self.amplitude, "amplitude")
        if not 0.0 < amplitude <= 1.0:
            raise ValueError("amplitude must be in (0, 1]")
        lead_silence_s = _non_negative(self.lead_silence_s, "lead_silence_s")
        trail_silence_s = _non_negative(self.trail_silence_s, "trail_silence_s")
        ramp_fraction = _non_negative(self.ramp_fraction, "ramp_fraction")
        core_trim_fraction = _non_negative(self.core_trim_fraction, "core_trim_fraction")
        if ramp_fraction >= 0.45:
            raise ValueError("ramp_fraction must be < 0.45")
        if core_trim_fraction >= 0.45:
            raise ValueError("core_trim_fraction must be < 0.45")
        uncertainty_sigma = _positive(self.uncertainty_sigma, "uncertainty_sigma")
        if type(self.expected_quorum) is not int or self.expected_quorum < 1:
            raise ValueError("expected_quorum must be a positive integer")

        pilots = tuple(self.pilot_symbols)
        unknown = set(pilots) - set(QPSK_SYMBOLS)
        if unknown:
            raise ValueError(f"unknown pilot QPSK symbols: {sorted(unknown)}")

        samples_per_symbol = int(round(self.sample_rate_hz * symbol_duration_s))
        trim = int(samples_per_symbol * core_trim_fraction)
        if samples_per_symbol - 2 * trim < 4:
            raise ValueError("core demodulation window must contain at least 4 samples")

        object.__setattr__(self, "carrier_hz", carrier_hz)
        object.__setattr__(self, "symbol_duration_s", symbol_duration_s)
        object.__setattr__(self, "pilot_symbols", pilots)
        object.__setattr__(self, "amplitude", amplitude)
        object.__setattr__(self, "lead_silence_s", lead_silence_s)
        object.__setattr__(self, "trail_silence_s", trail_silence_s)
        object.__setattr__(self, "ramp_fraction", ramp_fraction)
        object.__setattr__(self, "core_trim_fraction", core_trim_fraction)
        object.__setattr__(self, "uncertainty_sigma", uncertainty_sigma)

    @property
    def samples_per_symbol(self) -> int:
        return int(round(self.sample_rate_hz * self.symbol_duration_s))

    @property
    def lead_silence_samples(self) -> int:
        return int(round(self.sample_rate_hz * self.lead_silence_s))

    @property
    def trail_silence_samples(self) -> int:
        return int(round(self.sample_rate_hz * self.trail_silence_s))


@dataclass(frozen=True, slots=True)
class DemodulatedSymbol:
    """Raw quadrature baseband measurement extracted from one symbol window."""

    symbol_index: int
    start_sample: int
    core_samples: int
    raw_i: float
    raw_q: float
    time_residual_std: float
    iq_noise_std: float
    half_window_drift: float
    uncertainty_radius: float
    snr_db: float

    @property
    def complex_sample(self) -> complex:
        return complex(self.raw_i, self.raw_q)

    @property
    def magnitude(self) -> float:
        return math.hypot(self.raw_i, self.raw_q)

    @property
    def phase_rad(self) -> float:
        return math.atan2(self.raw_q, self.raw_i) if self.magnitude else 0.0


def read_mono_wav(
    wav_path: Path | str,
    *,
    channel: int | None = None,
) -> tuple[int, list[float]]:
    """Read a 16-bit PCM WAV file into normalized float samples in [-1, 1].

    By default (``channel=None``) requires a 1-channel mono WAV and raises
    ``AcousticCaptureError`` on multi-channel files. Supplying a 0-based
    ``channel`` extracts that channel explicitly from multi-channel recordings.
    """
    if channel is not None and (type(channel) is not int or channel < 0):
        raise ValueError("channel must be None or a non-negative integer")
    path = Path(wav_path)
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sampwidth = wav.getsampwidth()
        sample_rate_hz = wav.getframerate()
        nframes = wav.getnframes()
        if channel is None:
            if channels != 1:
                raise AcousticCaptureError(f"expected mono WAV (1 channel), got {channels}")
            selected_channel = 0
        else:
            if channel >= channels:
                raise AcousticCaptureError(
                    f"requested channel {channel} out of range for {channels}-channel WAV"
                )
            selected_channel = channel
        if sampwidth != 2:
            raise AcousticCaptureError(f"expected 16-bit PCM WAV (2 bytes/sample), got {sampwidth}")
        if nframes == 0:
            raise AcousticCaptureError("WAV file contains zero audio frames")
        raw = wav.readframes(nframes)

    pcm = array.array("h")
    pcm.frombytes(raw)
    if sys.byteorder != "little":
        pcm.byteswap()
    scale = 1.0 / 32767.0
    if channels == 1:
        return sample_rate_hz, [max(-1.0, sample * scale) for sample in pcm]
    return sample_rate_hz, [
        max(-1.0, pcm[idx] * scale) for idx in range(selected_channel, len(pcm), channels)
    ]


def write_mono_wav(
    output_path: Path | str,
    sample_rate_hz: int,
    samples: Sequence[float],
) -> dict[str, Any]:
    """Write normalized float samples in [-1, 1] to a 16-bit mono PCM WAV file."""
    if type(sample_rate_hz) is not int or sample_rate_hz < 2:
        raise ValueError("sample_rate_hz must be an integer >= 2")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def _quantize_pcm16(v: float) -> int:
        val = float(v)
        if not math.isfinite(val):
            raise ValueError("WAV samples must be finite numbers")
        return int(round(max(-1.0, min(1.0, val)) * 32767.0))

    pcm = array.array("h", (_quantize_pcm16(v) for v in samples))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        wav.writeframes(pcm.tobytes())
    return {
        "wav_path": str(path),
        "sample_rate_hz": sample_rate_hz,
        "total_samples": len(samples),
    }


def generate_framed_qpsk_samples(
    payload_symbols: Sequence[str],
    config: AcousticFrameConfig = AcousticFrameConfig(),
) -> list[float]:
    """Synthesize a framed mono QPSK waveform: lead silence + pilots + payload + trail."""
    payload = tuple(payload_symbols)
    unknown = set(payload) - set(QPSK_SYMBOLS)
    if unknown:
        raise ValueError(f"unknown payload QPSK symbols: {sorted(unknown)}")
    all_symbols = config.pilot_symbols + payload
    if not all_symbols:
        raise ValueError("frame must contain at least one pilot or payload symbol")

    n_sym = config.samples_per_symbol
    ramp_len = max(1, int(n_sym * config.ramp_fraction)) if config.ramp_fraction > 0.0 else 0
    omega = 2.0 * math.pi * config.carrier_hz / config.sample_rate_hz

    samples: list[float] = [0.0] * config.lead_silence_samples
    for sym_idx, label in enumerate(all_symbols):
        sym = QPSK_SYMBOLS[label]
        sym_i = sym.real
        sym_q = sym.imag
        base_n = sym_idx * n_sym
        for n in range(n_sym):
            if ramp_len > 0:
                edge = min(n, n_sym - 1 - n)
                ramp = min(1.0, edge / ramp_len)
            else:
                ramp = 1.0
            phase_n = base_n + n if config.continuous_carrier else n
            theta = omega * phase_n
            val = config.amplitude * ramp * (sym_i * math.cos(theta) - sym_q * math.sin(theta))
            samples.append(max(-1.0, min(1.0, val)))

    samples.extend([0.0] * config.trail_silence_samples)
    return samples


def generate_framed_qpsk_wav(
    output_path: Path | str,
    payload_symbols: Sequence[str],
    config: AcousticFrameConfig = AcousticFrameConfig(),
) -> dict[str, Any]:
    """Generate a framed QPSK WAV file with known pilot preamble + payload."""
    samples = generate_framed_qpsk_samples(payload_symbols, config)
    info = write_mono_wav(output_path, config.sample_rate_hz, samples)
    info.update(
        {
            "carrier_hz": config.carrier_hz,
            "samples_per_symbol": config.samples_per_symbol,
            "pilot_symbols": list(config.pilot_symbols),
            "payload_symbols": list(payload_symbols),
            "lead_silence_samples": config.lead_silence_samples,
            "trail_silence_samples": config.trail_silence_samples,
            "continuous_carrier": config.continuous_carrier,
        }
    )
    return info


def simulate_acoustic_channel(
    samples: Sequence[float],
    *,
    delay_samples: int = 0,
    gain: float = 1.0,
    echo_delay_samples: int = 0,
    echo_gain: float = 0.0,
    noise_std: float = 0.0,
    clip: bool = True,
    seed: int = 42,
) -> list[float]:
    """Apply deterministic offline acoustic impairments (delay, gain, echo, AWGN)."""
    if type(delay_samples) is not int or delay_samples < 0:
        raise ValueError("delay_samples must be a non-negative integer")
    if type(echo_delay_samples) is not int or echo_delay_samples < 0:
        raise ValueError("echo_delay_samples must be a non-negative integer")
    gain = _non_negative(gain, "gain")
    echo_gain = _non_negative(echo_gain, "echo_gain")
    noise_std = _non_negative(noise_std, "noise_std")

    src = [float(x) for x in samples]
    out_len = len(src) + delay_samples + (echo_delay_samples if echo_gain > 0.0 else 0)
    out = [0.0] * out_len
    for idx, val in enumerate(src):
        out[idx + delay_samples] += gain * val
        if echo_gain > 0.0:
            out[idx + delay_samples + echo_delay_samples] += gain * echo_gain * val

    if noise_std > 0.0:
        rng = random.Random(seed)
        for idx in range(out_len):
            out[idx] += rng.gauss(0.0, noise_std)

    if clip:
        out = [max(-1.0, min(1.0, v)) for v in out]
    return out


def _ols_quadrature(
    samples: Sequence[float],
    start: int,
    length: int,
    omega: float,
    phase_ref: int,
) -> tuple[float, float, float, float, float]:
    """Exact 2x2 OLS fit r[n] ~ I cos(theta) - Q sin(theta) on [start, start + length)."""
    acc = 0.0
    ass = 0.0
    acs = 0.0
    bc = 0.0
    bs = 0.0
    for k in range(start, start + length):
        theta = omega * (k - phase_ref)
        c = math.cos(theta)
        s = math.sin(theta)
        r = samples[k]
        acc += c * c
        ass += s * s
        acs -= c * s
        bc += r * c
        bs -= r * s

    det = acc * ass - acs * acs
    if not (math.isfinite(det) and det > 1e-12 and math.isfinite(bc) and math.isfinite(bs)):
        raise AcousticCaptureError(
            "degenerate carrier basis or non-finite samples in demodulation window"
        )
    raw_i = (ass * bc - acs * bs) / det
    raw_q = (acc * bs - acs * bc) / det
    var_scale = max(ass, acc) / det
    return raw_i, raw_q, var_scale, acc, ass


def demodulate_symbol_window(
    samples: Sequence[float],
    start_sample: int,
    samples_per_symbol: int,
    *,
    symbol_index: int = 0,
    carrier_hz: float = 18_000.0,
    sample_rate_hz: int = 48_000,
    core_trim_fraction: float = 0.15,
    uncertainty_sigma: float = 3.0,
    continuous_carrier: bool = True,
    phase_reference_sample: int = 0,
) -> DemodulatedSymbol:
    """Demodulate one QPSK symbol window and derive a conservative IQ error radius."""
    if type(symbol_index) is not int:
        raise ValueError("symbol_index must be an integer")
    if type(start_sample) is not int or start_sample < 0:
        raise ValueError("start_sample must be a non-negative integer")
    if type(samples_per_symbol) is not int or samples_per_symbol < 4:
        raise ValueError("samples_per_symbol must be >= 4")
    if type(sample_rate_hz) is not int or sample_rate_hz < 8:
        raise ValueError("sample_rate_hz must be an integer >= 8")
    carrier_hz = _finite(carrier_hz, "carrier_hz")
    if not 0.0 < carrier_hz < sample_rate_hz / 2.0:
        raise ValueError("carrier_hz must lie strictly below Nyquist")
    core_trim_fraction = _non_negative(core_trim_fraction, "core_trim_fraction")
    if core_trim_fraction >= 0.45:
        raise ValueError("core_trim_fraction must be < 0.45")
    uncertainty_sigma = _positive(uncertainty_sigma, "uncertainty_sigma")
    if type(phase_reference_sample) is not int:
        raise ValueError("phase_reference_sample must be an integer")
    if start_sample + samples_per_symbol > len(samples):
        raise AcousticCaptureError(
            f"symbol window [{start_sample}, {start_sample + samples_per_symbol}) "
            f"exceeds sample buffer length {len(samples)}"
        )

    trim = int(samples_per_symbol * core_trim_fraction)
    core_start = start_sample + trim
    core_len = samples_per_symbol - 2 * trim
    if core_len < 4:
        raise ValueError("core demodulation window must have at least 4 samples")

    omega = 2.0 * math.pi * carrier_hz / sample_rate_hz
    phase_ref = phase_reference_sample if continuous_carrier else start_sample

    raw_i, raw_q, var_scale, _, _ = _ols_quadrature(samples, core_start, core_len, omega, phase_ref)

    sum_sq_err = 0.0
    for k in range(core_start, core_start + core_len):
        theta = omega * (k - phase_ref)
        recon = raw_i * math.cos(theta) - raw_q * math.sin(theta)
        err = samples[k] - recon
        sum_sq_err += err * err

    time_residual_std = math.sqrt(sum_sq_err / max(1, core_len - 2))
    iq_noise_std = time_residual_std * math.sqrt(var_scale)

    # Split-half consistency catches intra-symbol CFO, fading, or boundary misalignment.
    half_len = core_len // 2
    if half_len >= 4:
        i1, q1, _, _, _ = _ols_quadrature(samples, core_start, half_len, omega, phase_ref)
        i2, q2, _, _, _ = _ols_quadrature(
            samples, core_start + core_len - half_len, half_len, omega, phase_ref
        )
        half_drift = 0.5 * math.hypot(i1 - i2, q1 - q2)
    else:
        half_drift = 0.0

    pcm_quant_floor = 1.0 / 32767.0
    uncertainty_radius = max(uncertainty_sigma * iq_noise_std, half_drift, pcm_quant_floor)

    sig_power = 0.5 * (raw_i * raw_i + raw_q * raw_q)
    noise_power = max(time_residual_std * time_residual_std, 1e-18)
    snr_db = 10.0 * math.log10(max(sig_power, 1e-18) / noise_power)

    return DemodulatedSymbol(
        symbol_index=symbol_index,
        start_sample=start_sample,
        core_samples=core_len,
        raw_i=raw_i,
        raw_q=raw_q,
        time_residual_std=time_residual_std,
        iq_noise_std=iq_noise_std,
        half_window_drift=half_drift,
        uncertainty_radius=uncertainty_radius,
        snr_db=snr_db,
    )


def find_frame_start(
    samples: Sequence[float],
    config: AcousticFrameConfig,
    *,
    payload_count: int = 0,
    coarse_step: int | None = None,
    min_sync_score: float = 1e-6,
    min_sync_coherence: float = 0.0,
) -> tuple[int, float]:
    """Phase-invariant matched-filter frame synchronization on known pilot symbols.

    Returns ``(best_start_sample, normalized_correlation_score)`` and raises
    ``AcousticCaptureError`` if the peak falls below ``min_sync_score`` (e.g.,
    silence / muted microphone) or below ``min_sync_coherence``.
    """
    if not config.pilot_symbols:
        raise AcousticCaptureError("frame synchronization requires at least one pilot symbol")
    if type(payload_count) is not int or payload_count < 0:
        raise ValueError("payload_count must be a non-negative integer")
    min_score = _non_negative(min_sync_score, "min_sync_score")
    min_coh = _non_negative(min_sync_coherence, "min_sync_coherence")
    if min_coh > 1.0:
        raise ValueError("min_sync_coherence must be within [0, 1]")
    n_sym = config.samples_per_symbol
    pilot_count = len(config.pilot_symbols)
    total_frame_samples = (pilot_count + payload_count) * n_sym
    if len(samples) < total_frame_samples:
        raise AcousticCaptureError(
            f"buffer length {len(samples)} is shorter than required frame length {total_frame_samples}"
        )

    trim = int(n_sym * config.core_trim_fraction)
    core_len = n_sym - 2 * trim
    omega = 2.0 * math.pi * config.carrier_hz / config.sample_rate_hz

    # Single linear pass: complex baseband prefix sum P[k] = sum_{n < k} 2 r[n] exp(-j omega n).
    n_total = len(samples)
    pref_re = [0.0] * (n_total + 1)
    pref_im = [0.0] * (n_total + 1)
    acc_re = 0.0
    acc_im = 0.0
    for n in range(n_total):
        theta = omega * n
        r2 = 2.0 * samples[n]
        acc_re += r2 * math.cos(theta)
        acc_im -= r2 * math.sin(theta)
        pref_re[n + 1] = acc_re
        pref_im[n + 1] = acc_im

    pilot_targets = [QPSK_SYMBOLS[label] for label in config.pilot_symbols]
    if not config.continuous_carrier:
        # Compensate per-symbol carrier phase reset if carrier cycles/symbol is non-integer.
        pilot_conj = [
            target.conjugate() * cmath.exp(1j * omega * (k * n_sym))
            for k, target in enumerate(pilot_targets)
        ]
    else:
        pilot_conj = [target.conjugate() for target in pilot_targets]

    inv_core = 1.0 / core_len
    max_start = n_total - total_frame_samples

    def score_and_energy_at(tau: int) -> tuple[float, float]:
        corr_re = 0.0
        corr_im = 0.0
        pilot_power = 0.0
        for k in range(pilot_count):
            a = tau + k * n_sym + trim
            b = a + core_len
            y_re = (pref_re[b] - pref_re[a]) * inv_core
            y_im = (pref_im[b] - pref_im[a]) * inv_core
            pilot_power += y_re * y_re + y_im * y_im
            p = pilot_conj[k]
            corr_re += p.real * y_re - p.imag * y_im
            corr_im += p.real * y_im + p.imag * y_re
        return math.hypot(corr_re, corr_im) / pilot_count, pilot_power / pilot_count

    step = coarse_step if coarse_step is not None else max(1, n_sym // 32)
    if type(step) is not int or step < 1:
        raise ValueError("coarse_step must be a positive integer")

    best_tau = 0
    best_score = -1.0
    tau = 0
    while tau <= max_start:
        sc, _ = score_and_energy_at(tau)
        if sc > best_score:
            best_score = sc
            best_tau = tau
        tau += step
    if max_start % step != 0:
        sc, _ = score_and_energy_at(max_start)
        if sc > best_score:
            best_score = sc
            best_tau = max_start

    # Fine 1-sample search around coarse peak.
    fine_lo = max(0, best_tau - step * 2)
    fine_hi = min(max_start, best_tau + step * 2)
    best_power = 0.0
    for cand in range(fine_lo, fine_hi + 1):
        sc, pwr = score_and_energy_at(cand)
        if sc > best_score or (cand == best_tau and best_power == 0.0):
            if sc > best_score:
                best_score = sc
                best_tau = cand
            best_power = pwr
    best_score, best_power = score_and_energy_at(best_tau)

    if best_score < min_score:
        raise AcousticCaptureError(
            f"no pilot signal detected above minimum sync threshold "
            f"(peak={best_score:.3e} < {min_score:.3e})"
        )
    pilot_coherence = (
        min(1.0, best_score / math.sqrt(best_power)) if best_power > 0.0 else 0.0
    )
    total_time_energy = 0.0
    for k in range(pilot_count):
        a = best_tau + k * n_sym + trim
        b = a + core_len
        for n in range(a, b):
            v = samples[n]
            total_time_energy += v * v
    explained_energy = 0.5 * best_score * best_score * pilot_count * core_len
    wave_coherence = (
        min(1.0, math.sqrt(explained_energy / total_time_energy))
        if total_time_energy > 0.0
        else 0.0
    )
    coherence = min(pilot_coherence, wave_coherence)
    if coherence < min_coh:
        raise AcousticCaptureError(
            f"pilot sync coherence {coherence:.4f} is below required threshold {min_coh:.4f}"
        )

    return best_tau, best_score


class AcousticCaptureSubstrate:
    """PhysicalSubstrate driver over captured or offline mono acoustic QPSK waveforms."""

    def __init__(
        self,
        samples: Sequence[float],
        *,
        payload_count: int,
        config: AcousticFrameConfig = AcousticFrameConfig(),
        domain_name: str = "acoustic.qpsk",
        contributing_sources: tuple[str, ...] = ("acoustic.rx",),
        interface: str = "memory-pcm",
        is_live_capture: bool = False,
        sync_to_pilots: bool = True,
        start_sample: int | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        if type(payload_count) is not int or payload_count < 1:
            raise ValueError("payload_count must be a positive integer")
        if not contributing_sources or any(
            not isinstance(s, str) or not s.strip() for s in contributing_sources
        ):
            raise ValueError("contributing_sources must be non-empty strings")
        if start_sample is not None and (type(start_sample) is not int or start_sample < 0):
            raise ValueError("start_sample must be a non-negative integer")

        self.samples = tuple(float(v) for v in samples)
        self.payload_count = payload_count
        self.config = config
        self.contributing_sources = tuple(contributing_sources)
        self.interface = str(interface)
        self.is_live_capture = bool(is_live_capture)
        self.sync_to_pilots = bool(sync_to_pilots)
        self._explicit_start_sample = start_sample
        self._provenance = dict(provenance or {})

        self.domain = AddressDomain(
            name=domain_name,
            medium="acoustic-pcm-live" if self.is_live_capture else "acoustic-pcm-offline",
            carrier_hz=config.carrier_hz,
            sample_rate_hz=float(config.sample_rate_hz),
            description=(
                f"QPSK acoustic capture substrate ({self.interface}, "
                f"live={self.is_live_capture})"
            ),
        )
        self._detected_start_sample: int | None = None
        self._sync_score: float | None = None
        self._channel_estimate: ChannelEstimate | None = None
        self._pilot_demods: tuple[DemodulatedSymbol, ...] = ()
        self._observed_ticks: set[int] = set()

    @property
    def channel_estimate(self) -> ChannelEstimate | None:
        return self._channel_estimate

    @property
    def detected_start_sample(self) -> int | None:
        return self._detected_start_sample

    def calibrate(self) -> dict[str, Any]:
        """Synchronize frame timing and estimate complex acoustic channel from pilots."""
        cfg = self.config
        if self._explicit_start_sample is not None:
            start = self._explicit_start_sample
            sync_score = None
        elif self.sync_to_pilots and cfg.pilot_symbols:
            start, sync_score = find_frame_start(
                self.samples,
                cfg,
                payload_count=self.payload_count,
            )
        else:
            start = cfg.lead_silence_samples
            sync_score = None

        self._detected_start_sample = start
        self._sync_score = sync_score

        n_sym = cfg.samples_per_symbol
        pilot_demods: list[DemodulatedSymbol] = []
        pilot_samples: list[PilotSample] = []

        for idx, label in enumerate(cfg.pilot_symbols):
            sym_start = start + idx * n_sym
            demod = demodulate_symbol_window(
                self.samples,
                sym_start,
                n_sym,
                symbol_index=idx,
                carrier_hz=cfg.carrier_hz,
                sample_rate_hz=cfg.sample_rate_hz,
                core_trim_fraction=cfg.core_trim_fraction,
                uncertainty_sigma=cfg.uncertainty_sigma,
                continuous_carrier=cfg.continuous_carrier,
                phase_reference_sample=0,
            )
            pilot_demods.append(demod)
            raw_obs = PhysicalObservation(
                domain=self.domain.name,
                symbol_tick=idx,
                monotonic_ns=now_monotonic_ns(),
                raw_i=demod.raw_i,
                raw_q=demod.raw_q,
                phase_rad=demod.phase_rad,
                magnitude=demod.magnitude,
                contributing_sources=self.contributing_sources,
                uncertainty_radius=demod.uncertainty_radius,
                metadata={"role": "pilot", "pilot_label": label},
            )
            pilot_samples.append(
                PilotSample(
                    expected=QPSK_SYMBOLS[label] * cfg.expected_quorum,
                    observation=raw_obs,
                )
            )

        self._pilot_demods = tuple(pilot_demods)
        if len(pilot_samples) >= 2:
            self._channel_estimate = estimate_channel(
                pilot_samples,
                uncertainty_sigma=cfg.uncertainty_sigma,
                min_pilots=2,
            )
        elif len(pilot_samples) == 1:
            self._channel_estimate = estimate_channel(
                pilot_samples,
                uncertainty_sigma=cfg.uncertainty_sigma,
                min_pilots=1,
            )
        else:
            self._channel_estimate = None

        mean_pilot_snr = (
            sum(d.snr_db for d in pilot_demods) / len(pilot_demods) if pilot_demods else None
        )
        pilot_coherence: float | None = None
        wave_coherence: float | None = None
        sync_coherence: float | None = None
        if pilot_samples and self._channel_estimate is not None:
            total_obs_power = sum(
                abs(sample.observation.complex_sample) ** 2 for sample in pilot_samples
            )
            matched_power = (self._channel_estimate.gain ** 2) * self._channel_estimate.pilot_energy
            if total_obs_power > 0.0:
                pilot_coherence = min(1.0, math.sqrt(matched_power / total_obs_power))
            else:
                pilot_coherence = 0.0

            trim = int(n_sym * cfg.core_trim_fraction)
            core_len = n_sym - 2 * trim
            total_time_energy = 0.0
            for idx in range(len(pilot_samples)):
                a = start + idx * n_sym + trim
                b = a + core_len
                for n in range(a, b):
                    v = self.samples[n]
                    total_time_energy += v * v
            explained_energy = 0.5 * matched_power * core_len
            if total_time_energy > 0.0:
                wave_coherence = min(1.0, math.sqrt(explained_energy / total_time_energy))
            else:
                wave_coherence = 0.0
            sync_coherence = min(pilot_coherence, wave_coherence)
        return {
            "domain": self.domain.name,
            "interface": self.interface,
            "is_live_capture": self.is_live_capture,
            "carrier_hz": cfg.carrier_hz,
            "sample_rate_hz": cfg.sample_rate_hz,
            "samples_per_symbol": n_sym,
            "detected_start_sample": start,
            "sync_score": None if sync_score is None else round(sync_score, 12),
            "sync_coherence": None if sync_coherence is None else round(sync_coherence, 12),
            "pilot_coherence": None if pilot_coherence is None else round(pilot_coherence, 12),
            "wave_coherence": None if wave_coherence is None else round(wave_coherence, 12),
            "pilot_count": len(pilot_demods),
            "payload_count": self.payload_count,
            "mean_pilot_snr_db": None if mean_pilot_snr is None else round(mean_pilot_snr, 4),
            "channel_estimate": (
                None if self._channel_estimate is None else self._channel_estimate.to_dict()
            ),
            "provenance": dict(self._provenance),
        }

    def observe(self, symbol_tick: int) -> PhysicalObservation:
        """Observe payload symbol at 0-based ``symbol_tick`` (each tick single-use)."""
        if type(symbol_tick) is not int or not 0 <= symbol_tick < self.payload_count:
            raise ValueError(f"symbol_tick must be an integer in [0, {self.payload_count - 1}]")
        if symbol_tick in self._observed_ticks:
            raise ValueError(f"symbol_tick {symbol_tick} was already observed")

        if self._detected_start_sample is None:
            self.calibrate()
        assert self._detected_start_sample is not None

        cfg = self.config
        n_sym = cfg.samples_per_symbol
        pilot_count = len(cfg.pilot_symbols)
        sym_start = self._detected_start_sample + (pilot_count + symbol_tick) * n_sym

        demod = demodulate_symbol_window(
            self.samples,
            sym_start,
            n_sym,
            symbol_index=pilot_count + symbol_tick,
            carrier_hz=cfg.carrier_hz,
            sample_rate_hz=cfg.sample_rate_hz,
            core_trim_fraction=cfg.core_trim_fraction,
            uncertainty_sigma=cfg.uncertainty_sigma,
            continuous_carrier=cfg.continuous_carrier,
            phase_reference_sample=0,
        )

        raw_obs = PhysicalObservation(
            domain=self.domain.name,
            symbol_tick=symbol_tick,
            monotonic_ns=now_monotonic_ns(),
            raw_i=demod.raw_i,
            raw_q=demod.raw_q,
            phase_rad=demod.phase_rad,
            magnitude=demod.magnitude,
            contributing_sources=self.contributing_sources,
            uncertainty_radius=demod.uncertainty_radius,
            metadata={
                "interface": self.interface,
                "is_live_capture": self.is_live_capture,
                "start_sample": sym_start,
                "core_samples": demod.core_samples,
                "time_residual_std": round(demod.time_residual_std, 12),
                "iq_noise_std": round(demod.iq_noise_std, 12),
                "half_window_drift": round(demod.half_window_drift, 12),
                "snr_db": round(demod.snr_db, 4),
                "provenance": dict(self._provenance),
            },
        )
        self._observed_ticks.add(symbol_tick)

        if self._channel_estimate is not None:
            return self._channel_estimate.equalize(raw_obs, strict=False)
        return raw_obs

    def observe_all(self) -> tuple[PhysicalObservation, ...]:
        """Observe all payload symbols in order."""
        return tuple(self.observe(tick) for tick in range(self.payload_count))


def load_acoustic_wav_substrate(
    wav_path: Path | str,
    *,
    payload_count: int,
    config: AcousticFrameConfig = AcousticFrameConfig(),
    domain_name: str = "acoustic.wav",
    contributing_sources: tuple[str, ...] = ("acoustic.wav",),
    sync_to_pilots: bool = True,
    start_sample: int | None = None,
    channel: int | None = None,
) -> AcousticCaptureSubstrate:
    """Create an offline AcousticCaptureSubstrate from a 16-bit PCM WAV file."""
    path = Path(wav_path)
    sample_rate_hz, samples = read_mono_wav(path, channel=channel)
    if sample_rate_hz != config.sample_rate_hz:
        raise AcousticCaptureError(
            f"WAV sample rate {sample_rate_hz} Hz != configured {config.sample_rate_hz} Hz"
        )
    return AcousticCaptureSubstrate(
        samples,
        payload_count=payload_count,
        config=config,
        domain_name=domain_name,
        contributing_sources=contributing_sources,
        interface="wav-file",
        is_live_capture=False,
        sync_to_pilots=sync_to_pilots,
        start_sample=start_sample,
        provenance={"wav_path": str(path), "claim": "offline_wav_file_not_live_loopback"},
    )


def demodulate_qpsk_wav(
    wav_path: Path | str,
    *,
    carrier_hz: float = 18_000.0,
    symbol_duration_s: float = 0.05,
    expected_amplitude: float | None = None,
    core_trim_fraction: float = 0.15,
    uncertainty_sigma: float = 3.0,
    continuous_carrier: bool = False,
    channel: int | None = None,
) -> tuple[DemodulatedSymbol, ...]:
    """Demodulate a plain unframed QPSK WAV (such as tier1_probe.generate_acoustic_qpsk_wav)."""
    if expected_amplitude is not None:
        amp = _positive(expected_amplitude, "expected_amplitude")
        scale = 1.0 / amp
        if not math.isfinite(scale):
            raise ValueError("expected_amplitude is too small to compute a finite scale")
    else:
        scale = 1.0
    symbol_duration_s = _positive(symbol_duration_s, "symbol_duration_s")
    carrier_hz = _positive(carrier_hz, "carrier_hz")
    core_trim_fraction = _non_negative(core_trim_fraction, "core_trim_fraction")
    if core_trim_fraction >= 0.45:
        raise ValueError("core_trim_fraction must be < 0.45")
    uncertainty_sigma = _positive(uncertainty_sigma, "uncertainty_sigma")

    sample_rate_hz, samples = read_mono_wav(wav_path, channel=channel)
    if not carrier_hz < sample_rate_hz / 2.0:
        raise ValueError("carrier_hz must lie strictly below Nyquist")
    raw_n_sym = sample_rate_hz * symbol_duration_s
    if not math.isfinite(raw_n_sym):
        raise ValueError("symbol_duration_s is too large for demodulation")
    n_sym = int(round(raw_n_sym))
    if n_sym < 4:
        raise ValueError("symbol_duration_s is too short for demodulation")
    num_symbols = len(samples) // n_sym
    if num_symbols < 1:
        raise AcousticCaptureError("WAV file contains fewer samples than one symbol")

    results: list[DemodulatedSymbol] = []
    for idx in range(num_symbols):
        d = demodulate_symbol_window(
            samples,
            idx * n_sym,
            n_sym,
            symbol_index=idx,
            carrier_hz=carrier_hz,
            sample_rate_hz=sample_rate_hz,
            core_trim_fraction=core_trim_fraction,
            uncertainty_sigma=uncertainty_sigma,
            continuous_carrier=continuous_carrier,
            phase_reference_sample=0,
        )
        if scale != 1.0:
            d = DemodulatedSymbol(
                symbol_index=d.symbol_index,
                start_sample=d.start_sample,
                core_samples=d.core_samples,
                raw_i=d.raw_i * scale,
                raw_q=d.raw_q * scale,
                time_residual_std=d.time_residual_std,
                iq_noise_std=d.iq_noise_std * scale,
                half_window_drift=d.half_window_drift * scale,
                uncertainty_radius=d.uncertainty_radius * scale,
                snr_db=d.snr_db,
            )
        results.append(d)
    return tuple(results)


def _import_live_audio_deps() -> tuple[Any, Any]:
    """Lazily import optional sounddevice and numpy for live speaker-to-mic capture."""
    try:
        import numpy as np  # type: ignore[import-not-found]
        import sounddevice as sd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise AcousticCaptureError(
            "live acoustic capture requires optional packages 'sounddevice' and 'numpy'"
        ) from exc
    return sd, np


def list_audio_devices() -> list[dict[str, Any]]:
    """List host audio devices reported by PortAudio via optional sounddevice."""
    sd, _ = _import_live_audio_deps()
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    results: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        hostapi_idx = dev.get("hostapi", -1)
        hostapi_name = (
            hostapis[hostapi_idx]["name"]
            if 0 <= hostapi_idx < len(hostapis)
            else "unknown"
        )
        results.append(
            {
                "index": idx,
                "name": str(dev["name"]),
                "hostapi": str(hostapi_name),
                "max_input_channels": int(dev["max_input_channels"]),
                "max_output_channels": int(dev["max_output_channels"]),
                "default_samplerate": float(dev["default_samplerate"]),
            }
        )
    return results


def capture_live_acoustic_loopback(
    payload_symbols: Sequence[str],
    *,
    config: AcousticFrameConfig = AcousticFrameConfig(),
    input_device: int | str | None = None,
    output_device: int | str | None = None,
    capture_lead_s: float = 0.40,
    capture_tail_s: float = 0.65,
    save_wav_path: Path | str | None = None,
    domain_name: str = "acoustic.live",
    contributing_sources: tuple[str, ...] = ("acoustic.live",),
) -> AcousticCaptureSubstrate:
    """Transmit framed QPSK audio out a physical speaker and capture via microphone.

    Uses ``sounddevice.playrec`` so playback and capture run concurrently on the
    host audio interface, prepending ``capture_lead_s`` seconds of silence to let
    OS audio mixers / microphone-array fade-in transients settle before pilot 0,
    and appending ``capture_tail_s`` seconds of trailing silence to absorb host
    audio buffer and air-gap propagation latency without truncating the end of
    the received frame. Records exact input/output device provenance and
    optionally saves the raw captured mono WAV for offline replay.
    """
    payload = tuple(payload_symbols)
    if not payload:
        raise ValueError("payload_symbols must be non-empty")
    lead_s = _non_negative(capture_lead_s, "capture_lead_s")
    tail_s = _non_negative(capture_tail_s, "capture_tail_s")

    sd, np = _import_live_audio_deps()
    tx_samples = generate_framed_qpsk_samples(payload, config)
    lead_pad_samples = int(round(config.sample_rate_hz * lead_s))
    tail_samples = int(round(config.sample_rate_hz * tail_s))
    padded_tx = [0.0] * lead_pad_samples + tx_samples + [0.0] * tail_samples
    tx_array = np.asarray(padded_tx, dtype=np.float32).reshape(-1, 1)

    device_arg: Any = (input_device, output_device)
    try:
        rx_array = sd.playrec(
            tx_array,
            samplerate=config.sample_rate_hz,
            channels=1,
            dtype="float32",
            device=device_arg,
            blocking=True,
        )
    except Exception as exc:
        raise AcousticCaptureError(f"live sounddevice.playrec capture failed: {exc}") from exc

    rx_np = np.asarray(rx_array, dtype=np.float64)
    if rx_np.ndim > 1:
        rx_np = rx_np[:, 0]
    rx_samples = [float(v) for v in rx_np.reshape(-1).tolist()]
    try:
        in_info = sd.query_devices(input_device, "input")
        out_info = sd.query_devices(output_device, "output")
        hostapis = sd.query_hostapis() if hasattr(sd, "query_hostapis") else ()
    except Exception as exc:
        raise AcousticCaptureError(f"failed to query live audio device metadata: {exc}") from exc

    def _hostapi_name(dev_info: Any) -> str:
        idx = dev_info.get("hostapi", -1) if hasattr(dev_info, "get") else -1
        if isinstance(idx, int) and 0 <= idx < len(hostapis):
            return str(hostapis[idx]["name"])
        return "unknown"

    saved_path: str | None = None
    if save_wav_path is not None:
        write_mono_wav(save_wav_path, config.sample_rate_hz, rx_samples)
        saved_path = str(Path(save_wav_path))

    return AcousticCaptureSubstrate(
        rx_samples,
        payload_count=len(payload),
        config=config,
        domain_name=domain_name,
        contributing_sources=contributing_sources,
        interface="sounddevice-playrec",
        is_live_capture=True,
        sync_to_pilots=True,
        provenance={
            "input_device": str(in_info["name"]),
            "output_device": str(out_info["name"]),
            "input_hostapi": _hostapi_name(in_info),
            "output_hostapi": _hostapi_name(out_info),
            "saved_wav_path": saved_path,
            "capture_lead_s": lead_s,
            "capture_lead_samples": lead_pad_samples,
            "capture_tail_s": tail_s,
            "capture_tail_samples": tail_samples,
            "tx_sample_count": len(tx_samples),
            "padded_tx_sample_count": len(padded_tx),
            "rx_sample_count": len(rx_samples),
        },
    )
