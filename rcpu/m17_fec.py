"""M17 physical-link FEC, interleaving, and 81-tap RRC pulse-shaping primitives.

Zero-dependency pure-Python reference extracted from the libm17 framing profile:
- Verbatim 81-tap 48 kHz Root-Raised-Cosine (RRC) filter (alpha=0.5, span=8)
- Exact Golay(24,12,8) systematic encoder and bounded-distance hard decoder (t <= 3)
- Chase-II soft decoder with explicit K3-aligned refusal margin (0.5 * 0xFFFF)
- Exact quadratic involution interleaver pi(i) = (45i + 92i^2) mod 368
- QPSK soft-dibit mapping and 48 kHz RRC WAV synthesis / coherent demodulation

Authority decisions, durable replay protection, and Ed25519 quorum certificates
belong to ``rcpu.vl_bridge.VirtualLayerAuthorityBridge`` rather than this module.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Sequence

# Auto-extracted verbatim from libm17-master/math/rrc.c (rrc_taps_10, 48 kHz, alpha=0.5, span=8)
RRC_TAPS_10: tuple[float, ...] = (
    -0.003195702904062073, -0.00293027915764719, -0.001940667871554463, -0.000356087678023658,
    0.001547011339077758, 0.003389554791179751, 0.004761898604225673, 0.00531086084613891,
    0.004824746306020221, 0.003297923526848786, 0.000958710871218619, -0.001749908029791816,
    -0.004238694106631223, -0.005881783042101693, -0.006150256456781309, -0.004745376707651645,
    -0.001704189656473565, 0.002547854551539951, 0.007215575568844704, 0.011231038205363532,
    0.013421952197060707, 0.012730475385624438, 0.008449554307303753, 0.000436744366018287,
    -0.01073538037919166, -0.023726883538258272, -0.036498030780605324, -0.046500883189991064,
    -0.050979050575999614, -0.04734068007989119, -0.033554880492651755, -0.008513823955725943,
    0.027696543159614194, 0.07366452003751704, 0.12668905377811623, 0.18299095513933392,
    0.2380800258928597, 0.28723563798709156, 0.3260402477652972, 0.3508957270881126,
    0.359452932027608, 0.3508957270881126, 0.3260402477652972, 0.28723563798709156,
    0.2380800258928597, 0.18299095513933392, 0.12668905377811623, 0.07366452003751704,
    0.027696543159614194, -0.008513823955725943, -0.033554880492651755, -0.04734068007989119,
    -0.050979050575999614, -0.046500883189991064, -0.036498030780605324, -0.023726883538258272,
    -0.01073538037919166, 0.000436744366018287, 0.008449554307303753, 0.012730475385624438,
    0.013421952197060707, 0.011231038205363532, 0.007215575568844704, 0.002547854551539951,
    -0.001704189656473565, -0.004745376707651645, -0.006150256456781309, -0.005881783042101693,
    -0.004238694106631223, -0.001749908029791816, 0.000958710871218619, 0.003297923526848786,
    0.004824746306020221, 0.00531086084613891, 0.004761898604225673, 0.003389554791179751,
    0.001547011339077758, -0.000356087678023658, -0.001940667871554463, -0.00293027915764719,
    -0.003195702904062073,
)

# Exact libm17 Golay(24,12,8) matrices (verified P_enc * P_dec = I_12 over F_2)
GOLAY_ENCODE_MATRIX: tuple[int, ...] = (
    0x8EB, 0x93E, 0xA97, 0xDC6, 0x367, 0x6CD,
    0xD99, 0x3DA, 0x7B4, 0xF68, 0x63B, 0xC75,
)
GOLAY_DECODE_MATRIX: tuple[int, ...] = (
    0xC75, 0x49F, 0x93E, 0x6E3, 0xDC6, 0xF13,
    0xAB9, 0x1ED, 0x3DA, 0x7B4, 0xF68, 0xA4F,
)
M17_SYNC_PKT: int = 0x75FF
M17_GOLAY_MIN_MARGIN: float = 0.5 * 0xFFFF  # 32767.5

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)


def m17_interleave_index(i: int) -> int:
    """Exact libm17 quadratic involution interleaver pi(i) = (45i + 92i^2) mod 368."""
    return (45 * i + 92 * i * i) % 368


def golay24_encode(data12: int) -> int:
    """Encode a 12-bit payload into a 24-bit systematic Golay(24,12,8) codeword."""
    data12 &= 0xFFF
    parity = 0
    for i in range(12):
        if (data12 >> i) & 1:
            parity ^= GOLAY_ENCODE_MATRIX[i]
    return (data12 << 12) | parity


def _golay24_syndrome(cw24: int) -> int:
    data = (cw24 >> 12) & 0xFFF
    par = cw24 & 0xFFF
    calc = 0
    for i in range(12):
        if (data >> i) & 1:
            calc ^= GOLAY_ENCODE_MATRIX[i]
    return calc ^ par


def golay24_hard_decode(cw24: int) -> int | None:
    """Bounded-distance Golay(24,12,8) decoder correcting all t <= 3 bit errors."""
    cw24 &= 0xFFFFFF
    s = _golay24_syndrome(cw24)
    if s.bit_count() <= 3:
        return (cw24 >> 12) & 0xFFF
    for i in range(12):
        s_i = s ^ GOLAY_ENCODE_MATRIX[i]
        if s_i.bit_count() <= 2:
            return ((cw24 >> 12) ^ (1 << i)) & 0xFFF
    s2 = 0
    for i in range(12):
        if (s >> i) & 1:
            s2 ^= GOLAY_DECODE_MATRIX[i]
    if s2.bit_count() <= 3:
        return ((cw24 >> 12) ^ s2) & 0xFFF
    for i in range(12):
        s2_i = s2 ^ GOLAY_DECODE_MATRIX[i]
        if s2_i.bit_count() <= 2:
            return ((cw24 >> 12) ^ s2_i) & 0xFFF
    return None


def golay24_chase2_sdecode(
    soft_bits: Sequence[int],
    *,
    min_margin: float = M17_GOLAY_MIN_MARGIN,
) -> tuple[str, int | None, float]:
    """Chase-II soft decoder over 24 uint16 soft bits [0..0xFFFF] (MSB first).

    Returns ``(k3_status, decoded_12bit_or_None, runner_up_margin)`` where
    ``k3_status`` is one of the canonical Kleene K3 tags ``"true"``,
    ``"unknown"``, or ``"false"``. Enforces ``runner_up_margin > min_margin``.
    """
    if len(soft_bits) != 24:
        raise ValueError("Golay(24,12,8) requires 24 soft bits")
    hard = 0
    reliabilities: list[tuple[int, int]] = []
    for idx, sb in enumerate(soft_bits):
        if not 0 <= sb <= 0xFFFF:
            raise ValueError("soft_bits entries must lie in [0, 0xFFFF]")
        bit = 1 if sb >= 0x8000 else 0
        hard = (hard << 1) | bit
        reliabilities.append((abs(2 * sb - 0xFFFF), idx))

    # 4 least reliable bit positions (d_min / 2 = 4)
    reliabilities.sort(key=lambda t: t[0])
    lrb = [idx for _, idx in reliabilities[:4]]

    candidates: dict[int, float] = {}
    for mask in range(16):
        trial = hard
        for b_i in range(4):
            if (mask >> b_i) & 1:
                trial ^= 1 << (23 - lrb[b_i])
        dec12 = golay24_hard_decode(trial)
        if dec12 is None:
            continue
        cw = golay24_encode(dec12)
        diff = hard ^ cw
        cost = 0.0
        for pos in range(24):
            if (diff >> (23 - pos)) & 1:
                cost += abs(2 * soft_bits[pos] - 0xFFFF)
        if dec12 not in candidates or cost < candidates[dec12]:
            candidates[dec12] = cost

    if not candidates:
        return "false", None, 0.0
    ranked = sorted(candidates.items(), key=lambda kv: kv[1])
    best_d12, best_cost = ranked[0]
    if len(ranked) > 1:
        margin = ranked[1][1] - best_cost
    else:
        # Distinct Golay(24,12,8) codewords differ in at least d_min = 8 bits,
        # so the runner-up cost is bounded below by the 8 smallest reliabilities.
        margin = sum(rel for rel, _ in reliabilities[:8]) - best_cost
    if margin <= min_margin:
        return "unknown", None, margin
    return "true", best_d12, margin


def complex_to_soft_dibit(y: complex, quorum_k: int = 1) -> tuple[int, int]:
    """Map a 2D complex IQ sample onto a pair of uint16 soft bits [0..0xFFFF]."""
    if quorum_k < 1:
        raise ValueError("quorum_k must be >= 1")
    scale = quorum_k * _INV_SQRT2
    q_norm = max(-1.0, min(1.0, y.imag / scale))
    i_norm = max(-1.0, min(1.0, y.real / scale))
    b_hi = int(round(0x7FFF - 0x7FFF * q_norm))
    b_lo = int(round(0x7FFF - 0x7FFF * i_norm))
    return max(0, min(0xFFFF, b_hi)), max(0, min(0xFFFF, b_lo))


def encode_golay_to_qpsk_burst(data12: int) -> list[complex]:
    """Encode a 12-bit payload into 12 unit-energy QPSK symbols via Golay(24,12,8)."""
    cw24 = golay24_encode(data12)
    syms: list[complex] = []
    for k in range(12):
        b_hi = (cw24 >> (23 - 2 * k)) & 1
        b_lo = (cw24 >> (22 - 2 * k)) & 1
        re = +_INV_SQRT2 if b_lo == 0 else -_INV_SQRT2
        im = +_INV_SQRT2 if b_hi == 0 else -_INV_SQRT2
        syms.append(complex(re, im))
    return syms


def synthesize_rrc_48khz_wav(
    symbols: Sequence[complex],
    wav_path: str | Path,
    *,
    fs: int = 48_000,
    fc: float = 18_000.0,
    sps: int = 10,
    amplitude: float = 0.35,
) -> list[float]:
    """Synthesize a 48 kHz 16-bit mono WAV using the verbatim 81-tap libm17 RRC filter."""
    n_up = len(symbols) * sps
    i_up = [0.0] * n_up
    q_up = [0.0] * n_up
    for idx, sym in enumerate(symbols):
        i_up[idx * sps] = sym.real
        q_up[idx * sps] = sym.imag

    taps = RRC_TAPS_10
    nt = len(taps)
    n_out = n_up + nt - 1
    i_filt = [0.0] * n_out
    q_filt = [0.0] * n_out
    for n in range(n_up):
        iv, qv = i_up[n], q_up[n]
        if iv != 0.0 or qv != 0.0:
            for k in range(nt):
                t = taps[k]
                i_filt[n + k] += iv * t
                q_filt[n + k] += qv * t

    pcm_floats: list[float] = []
    peak = max(1e-9, max(max(abs(x) for x in i_filt), max(abs(x) for x in q_filt)))
    scale = amplitude / peak
    out_path = Path(wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        frames = bytearray()
        for n in range(n_out):
            t_s = n / fs
            val = scale * (
                i_filt[n] * math.cos(2.0 * math.pi * fc * t_s)
                - q_filt[n] * math.sin(2.0 * math.pi * fc * t_s)
            )
            pcm_floats.append(val)
            sample_i16 = max(-32767, min(32767, int(round(val * 32767.0))))
            frames.extend(struct.pack("<h", sample_i16))
        wf.writeframes(bytes(frames))
    return pcm_floats


def demodulate_rrc_48khz_loopback(
    pcm_floats: Sequence[float],
    n_symbols: int,
    *,
    fs: int = 48_000,
    fc: float = 18_000.0,
    sps: int = 10,
) -> list[complex]:
    """Coherent I/Q downconversion + matched 81-tap RRC filter + symbol-center sampling."""
    n_in = len(pcm_floats)
    i_bb = [2.0 * pcm_floats[n] * math.cos(2.0 * math.pi * fc * (n / fs)) for n in range(n_in)]
    q_bb = [-2.0 * pcm_floats[n] * math.sin(2.0 * math.pi * fc * (n / fs)) for n in range(n_in)]
    taps = RRC_TAPS_10
    nt = len(taps)
    recovered: list[complex] = []
    for sym_idx in range(n_symbols):
        center = sym_idx * sps + (nt - 1)
        acc_i = 0.0
        acc_q = 0.0
        for k in range(nt):
            pos = center - k
            if 0 <= pos < n_in:
                acc_i += i_bb[pos] * taps[k]
                acc_q += q_bb[pos] * taps[k]
        recovered.append(complex(acc_i, acc_q))
    avg_mag = sum(abs(z) for z in recovered) / max(1, len(recovered))
    if avg_mag > 1e-9:
        recovered = [z / avg_mag for z in recovered]
    return recovered
