"""Regression tests for M17 Golay(24,12,8), interleaver, and RRC pulse shaping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rcpu.m17_fec import (
    M17_GOLAY_MIN_MARGIN,
    RRC_TAPS_10,
    complex_to_soft_dibit,
    demodulate_rrc_48khz_loopback,
    encode_golay_to_qpsk_burst,
    golay24_chase2_sdecode,
    golay24_encode,
    golay24_hard_decode,
    m17_interleave_index,
    synthesize_rrc_48khz_wav,
)


class M17FecTests(unittest.TestCase):
    def test_rrc_taps_symmetry_and_unit_energy(self) -> None:
        self.assertEqual(len(RRC_TAPS_10), 81)
        for i in range(40):
            self.assertAlmostEqual(RRC_TAPS_10[i], RRC_TAPS_10[80 - i], places=15)
        l2_energy = sum(t * t for t in RRC_TAPS_10)
        self.assertAlmostEqual(l2_energy, 1.0, places=6)

    def test_interleaver_is_exact_involution(self) -> None:
        seen = set()
        for i in range(368):
            j = m17_interleave_index(i)
            seen.add(j)
            self.assertEqual(m17_interleave_index(j), i)
        self.assertEqual(len(seen), 368)

    def test_golay24_hard_decoder_corrects_up_to_three_bit_errors(self) -> None:
        payload = 0xA5C
        cw = golay24_encode(payload)
        self.assertEqual(golay24_hard_decode(cw), payload)
        # 1-bit, 2-bit, and 3-bit errors across data and parity positions
        for mask in (1 << 0, 1 << 23, (1 << 1) | (1 << 14), (1 << 2) | (1 << 11) | (1 << 21)):
            self.assertEqual(golay24_hard_decode(cw ^ mask), payload)
        # Weight-4 error pattern can be uncorrectable (returns None or refuses)
        self.assertIsNone(golay24_hard_decode(cw ^ 0x0F))

    def test_golay24_chase2_soft_decoder_accepts_clean_and_refuses_ambiguous(self) -> None:
        payload = 0x5B3
        cw = golay24_encode(payload)
        clean_soft = [0xFFFF if ((cw >> (23 - i)) & 1) else 0x0000 for i in range(24)]
        status, decoded, margin = golay24_chase2_sdecode(clean_soft)
        self.assertEqual(status, "true")
        self.assertEqual(decoded, payload)
        self.assertGreater(margin, M17_GOLAY_MIN_MARGIN)

        # Fully erased soft bits (all mid-scale 0x8000) must refuse as "unknown"
        erased_soft = [0x8000] * 24
        status_e, decoded_e, margin_e = golay24_chase2_sdecode(erased_soft)
        self.assertEqual(status_e, "unknown")
        self.assertIsNone(decoded_e)
        self.assertLessEqual(margin_e, M17_GOLAY_MIN_MARGIN)

    def test_rrc_48khz_wav_loopback_recovers_golay_payload(self) -> None:
        payload = 0xC9E
        tx_syms = encode_golay_to_qpsk_burst(payload)
        self.assertEqual(len(tx_syms), 12)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "m17_rrc_test.wav"
            pcm = synthesize_rrc_48khz_wav(tx_syms, wav_path)
            self.assertTrue(wav_path.exists())
        rx_syms = demodulate_rrc_48khz_loopback(pcm, len(tx_syms))
        soft_bits: list[int] = []
        for sym in rx_syms:
            b_hi, b_lo = complex_to_soft_dibit(sym, quorum_k=1)
            soft_bits.extend((b_hi, b_lo))
        status, decoded, margin = golay24_chase2_sdecode(soft_bits)
        self.assertEqual(status, "true")
        self.assertEqual(decoded, payload)
        self.assertGreater(margin, M17_GOLAY_MIN_MARGIN)


if __name__ == "__main__":
    unittest.main()
