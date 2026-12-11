from __future__ import annotations

import importlib.util
import math
import random
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import rcpu.acoustic as acoustic_mod
from rcpu.acoustic import (
    DEFAULT_PILOT_PREAMBLE,
    AcousticCaptureError,
    AcousticCaptureSubstrate,
    AcousticFrameConfig,
    capture_live_acoustic_loopback,
    demodulate_qpsk_wav,
    find_frame_start,
    generate_framed_qpsk_samples,
    generate_framed_qpsk_wav,
    list_audio_devices,
    load_acoustic_wav_substrate,
    read_mono_wav,
    simulate_acoustic_channel,
    write_mono_wav,
)
from rcpu.address_space import LocalhostAddressSpace
from rcpu.coordinator import CommitReceipt, RCPUCoordinator
from rcpu.qam_gate import DecisionStatus, QAMRefusalGate, QPSK_SYMBOLS
from rcpu.signal8 import qpsk_symbol_to_signal8_coordinate, signal8_components
from rcpu.tier1_probe import generate_acoustic_qpsk_wav


class AcousticReceivePathTests(unittest.TestCase):
    def test_demodulates_tier1_probe_qpsk_wav_round_trip(self) -> None:
        expected = ("Q0", "Q1", "Q2", "Q3", "Q1", "Q0")
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "tier1_qpsk.wav"
            generate_acoustic_qpsk_wav(
                wav_path,
                symbols=expected,
                carrier_hz=4_000.0,
                sample_rate_hz=16_000,
                symbol_duration_s=0.02,
                amplitude=0.4,
            )
            demods = demodulate_qpsk_wav(
                wav_path,
                carrier_hz=4_000.0,
                symbol_duration_s=0.02,
                expected_amplitude=0.4,
            )
            self.assertEqual(len(demods), len(expected))
            for demod, label in zip(demods, expected):
                target = QPSK_SYMBOLS[label]
                self.assertAlmostEqual(abs(demod.complex_sample - target), 0.0, delta=0.01)
                self.assertGreater(demod.uncertainty_radius, 0.0)
                self.assertLess(demod.uncertainty_radius, 0.05)
                self.assertGreater(demod.snr_db, 40.0)

    def test_demodulate_qpsk_wav_rejects_invalid_expected_amplitude(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "valid.wav"
            generate_acoustic_qpsk_wav(
                wav_path,
                symbols=("Q0", "Q1"),
                carrier_hz=4_000.0,
                sample_rate_hz=16_000,
                symbol_duration_s=0.02,
                amplitude=0.4,
            )
            for bad_amplitude in (
                0,
                0.0,
                -0.5,
                1e-320,
                float("nan"),
                float("inf"),
                float("-inf"),
                True,
                False,
            ):
                with self.subTest(expected_amplitude=bad_amplitude):
                    with self.assertRaises(ValueError):
                        demodulate_qpsk_wav(
                            wav_path,
                            carrier_hz=4_000.0,
                            symbol_duration_s=0.02,
                            expected_amplitude=bad_amplitude,  # type: ignore[arg-type]
                        )

    def test_demodulate_qpsk_wav_and_window_reject_invalid_signal_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "valid.wav"
            generate_acoustic_qpsk_wav(
                wav_path,
                symbols=("Q0", "Q1"),
                carrier_hz=4_000.0,
                sample_rate_hz=16_000,
                symbol_duration_s=0.02,
                amplitude=0.4,
            )
            invalid_kwargs_cases = [
                {"symbol_duration_s": True},
                {"symbol_duration_s": 0.0},
                {"symbol_duration_s": -0.02},
                {"symbol_duration_s": float("nan")},
                {"symbol_duration_s": float("inf")},
                {"symbol_duration_s": 1e308},
                {"carrier_hz": 0.0},
                {"carrier_hz": -4_000.0},
                {"carrier_hz": 8_000.0},
                {"carrier_hz": 12_000.0},
                {"carrier_hz": float("nan")},
                {"carrier_hz": True},
                {"core_trim_fraction": -0.5},
                {"core_trim_fraction": 0.45},
                {"core_trim_fraction": float("nan")},
                {"core_trim_fraction": True},
                {"uncertainty_sigma": 0.0},
                {"uncertainty_sigma": True},
            ]
            for bad_kwargs in invalid_kwargs_cases:
                with self.subTest(kwargs=bad_kwargs):
                    params: dict[str, object] = {
                        "carrier_hz": 4_000.0,
                        "symbol_duration_s": 0.02,
                        "expected_amplitude": 0.4,
                    }
                    params.update(bad_kwargs)
                    with self.assertRaises(ValueError):
                        demodulate_qpsk_wav(wav_path, **params)  # type: ignore[arg-type]

        buf = [0.0] * 320
        for win_kwargs in (
            {"sample_rate_hz": 0},
            {"sample_rate_hz": True},
            {"carrier_hz": -4_000.0},
            {"carrier_hz": 8_000.0},
            {"carrier_hz": float("nan")},
            {"core_trim_fraction": -0.5},
            {"core_trim_fraction": 0.45},
            {"symbol_index": True},
            {"phase_reference_sample": True},
        ):
            with self.subTest(window_kwargs=win_kwargs):
                params = {"carrier_hz": 4_000.0, "sample_rate_hz": 16_000}
                params.update(win_kwargs)
                with self.assertRaises(ValueError):
                    acoustic_mod.demodulate_symbol_window(buf, 0, 320, **params)  # type: ignore[arg-type]

        with self.assertRaises(AcousticCaptureError):
            acoustic_mod.demodulate_symbol_window(
                [float("nan")] * 320,
                0,
                320,
                carrier_hz=4_000.0,
                sample_rate_hz=16_000,
            )

    def test_framed_wav_end_to_end_calibration_gate_coordinator_and_provenance(self) -> None:
        cfg = AcousticFrameConfig(
            carrier_hz=4_000.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            pilot_symbols=("Q0", "Q1", "Q2", "Q3"),
            amplitude=0.35,
            lead_silence_s=0.02,
            trail_silence_s=0.02,
        )
        payload = ("Q3", "Q0", "Q2", "Q1", "Q2")
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "framed.wav"
            generate_framed_qpsk_wav(wav_path, payload, cfg)

            substrate = load_acoustic_wav_substrate(
                wav_path,
                payload_count=len(payload),
                config=cfg,
            )
            space = LocalhostAddressSpace()
            space.mount(substrate)
            cal = space.calibrate_all()["acoustic.wav"]

            self.assertEqual(cal["interface"], "wav-file")
            self.assertFalse(cal["is_live_capture"])
            self.assertEqual(cal["provenance"]["claim"], "offline_wav_file_not_live_loopback")
            self.assertIsNotNone(cal["channel_estimate"])
            self.assertAlmostEqual(cal["channel_estimate"]["gain"], cfg.amplitude, delta=0.01)

            gate = QAMRefusalGate(
                expected_quorum=1,
                acceptance_radius=0.35,
                null_conflict_radius=0.30,
            )
            coordinator = RCPUCoordinator(gate)
            for tick, expected_label in enumerate(payload):
                obs = substrate.observe(tick)
                self.assertFalse(obs.metadata["is_live_capture"])
                self.assertTrue(obs.metadata["equalized"])
                self.assertGreater(obs.uncertainty_radius, 0.0)

                receipt = coordinator.process_observation(
                    obs,
                    target_register=f"sym_{tick}",
                    expected_predecessor=coordinator.high_water_digest,
                    expected_generation=coordinator.generation,
                )
                self.assertIsInstance(receipt, CommitReceipt)
                self.assertEqual(coordinator.registers[f"sym_{tick}"], expected_label)

                comp = signal8_components(obs)
                self.assertLess(comp.phase_error_bound, math.pi / 8.0)
                self.assertEqual(
                    qpsk_symbol_to_signal8_coordinate(expected_label),
                    qpsk_symbol_to_signal8_coordinate(coordinator.registers[f"sym_{tick}"]),
                )

    def test_impaired_delayed_attenuated_echo_channel_syncs_and_authorizes(self) -> None:
        cfg = AcousticFrameConfig(
            carrier_hz=3_500.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.025,
            pilot_symbols=("Q0", "Q1", "Q2", "Q3"),
            amplitude=0.5,
            lead_silence_s=0.01,
            trail_silence_s=0.02,
        )
        payload = ("Q1", "Q3", "Q0", "Q2")
        tx = generate_framed_qpsk_samples(payload, cfg)

        # Arbitrary non-symbol-aligned delay (173 samples -> rotates carrier phase!),
        # attenuation, short multipath echo, and moderate AWGN.
        delay = 173
        rx = simulate_acoustic_channel(
            tx,
            delay_samples=delay,
            gain=0.45,
            echo_delay_samples=19,
            echo_gain=0.12,
            noise_std=0.012,
            seed=2026,
        )
        expected_start = cfg.lead_silence_samples + delay
        detected_start, score = find_frame_start(rx, cfg, payload_count=len(payload))
        self.assertLessEqual(abs(detected_start - expected_start), 25)
        self.assertGreater(score, 0.1)

        substrate = AcousticCaptureSubstrate(
            rx,
            payload_count=len(payload),
            config=cfg,
            interface="offline-simulated-acoustic",
            is_live_capture=False,
        )
        substrate.calibrate()
        gate = QAMRefusalGate(
            expected_quorum=1,
            acceptance_radius=0.35,
            null_conflict_radius=0.30,
        )
        for tick, expected_label in enumerate(payload):
            obs = substrate.observe(tick)
            dec = gate.evaluate(obs)
            self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
            self.assertEqual(dec.decoded_symbol, expected_label)

    def test_heavy_acoustic_noise_triggers_conservative_refusal(self) -> None:
        cfg = AcousticFrameConfig(
            carrier_hz=3_500.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            pilot_symbols=("Q0", "Q1", "Q2", "Q3"),
            amplitude=0.35,
            lead_silence_s=0.01,
            trail_silence_s=0.01,
        )
        payload = ("Q0", "Q2")
        tx = generate_framed_qpsk_samples(payload, cfg)
        noisy_rx = simulate_acoustic_channel(tx, gain=0.25, noise_std=0.30, seed=7)

        substrate = AcousticCaptureSubstrate(
            noisy_rx,
            payload_count=len(payload),
            config=cfg,
            start_sample=cfg.lead_silence_samples,
            sync_to_pilots=False,
        )
        gate = QAMRefusalGate(
            expected_quorum=1,
            acceptance_radius=0.35,
            null_conflict_radius=0.30,
        )
        try:
            substrate.calibrate()
        except Exception:
            # Extremely noisy channel can also fail channel identifiability during calibration.
            return

        refused_any = False
        for tick in range(len(payload)):
            obs = substrate.observe(tick)
            dec = gate.evaluate(obs)
            if dec.status != DecisionStatus.AUTHORIZED:
                refused_any = True
        self.assertTrue(refused_any)

    def test_carrier_frequency_mismatch_triggers_refusal(self) -> None:
        tx_cfg = AcousticFrameConfig(
            carrier_hz=4_000.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            pilot_symbols=("Q0", "Q1", "Q2", "Q3"),
            lead_silence_s=0.01,
            trail_silence_s=0.01,
        )
        # Receiver demodulates at wrong carrier frequency (4060 Hz -> 1.2 cycles/symbol drift!).
        rx_cfg = AcousticFrameConfig(
            carrier_hz=4_060.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            pilot_symbols=("Q0", "Q1", "Q2", "Q3"),
            lead_silence_s=0.01,
            trail_silence_s=0.01,
        )
        tx = generate_framed_qpsk_samples(("Q0", "Q1"), tx_cfg)
        substrate = AcousticCaptureSubstrate(
            tx,
            payload_count=2,
            config=rx_cfg,
            start_sample=rx_cfg.lead_silence_samples,
            sync_to_pilots=False,
        )
        gate = QAMRefusalGate(
            expected_quorum=1,
            acceptance_radius=0.35,
            null_conflict_radius=0.30,
        )
        substrate.calibrate()
        for tick in range(2):
            dec = gate.evaluate(substrate.observe(tick))
            self.assertEqual(dec.status, DecisionStatus.CONFLICT)

    def test_edge_cases_non_mono_wav_double_observe_and_non_integer_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stereo_path = Path(tmp) / "stereo.wav"
            with wave.open(str(stereo_path), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(16_000)
                wav.writeframes(b"\x00\x00" * 200)
            with self.assertRaises(AcousticCaptureError):
                demodulate_qpsk_wav(stereo_path)

            # Sample rate mismatch
            wav_8k = Path(tmp) / "rate8k.wav"
            write_mono_wav(wav_8k, 8_000, [0.0] * 1000)
            with self.assertRaises(AcousticCaptureError):
                load_acoustic_wav_substrate(wav_8k, payload_count=1)

        # Non-integer carrier cycles per symbol (e.g. 3333 Hz * 0.02 s = 66.66 cycles)
        for cont in (True, False):
            cfg = AcousticFrameConfig(
                carrier_hz=3_333.0,
                sample_rate_hz=16_000,
                symbol_duration_s=0.02,
                pilot_symbols=("Q0", "Q1", "Q2", "Q3"),
                continuous_carrier=cont,
                lead_silence_s=0.01,
                trail_silence_s=0.01,
            )
            payload = ("Q2", "Q0")
            tx = generate_framed_qpsk_samples(payload, cfg)
            substrate = AcousticCaptureSubstrate(tx, payload_count=2, config=cfg)
            substrate.calibrate()
            gate = QAMRefusalGate(
                expected_quorum=1,
                acceptance_radius=0.35,
                null_conflict_radius=0.30,
            )
            for tick, label in enumerate(payload):
                dec = gate.evaluate(substrate.observe(tick))
                self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
                self.assertEqual(dec.decoded_symbol, label)
            # Double-observing same tick must fail.
            with self.assertRaises(ValueError):
                substrate.observe(0)

    def test_optional_sounddevice_device_enumeration_if_installed(self) -> None:
        if importlib.util.find_spec("sounddevice") and importlib.util.find_spec("numpy"):
            devices = list_audio_devices()
            self.assertIsInstance(devices, list)
            for dev in devices:
                self.assertIn("name", dev)
                self.assertIn("max_input_channels", dev)
                self.assertIn("max_output_channels", dev)

    def test_default_aperiodic_preamble_prevents_single_symbol_slip_on_adversarial_payloads(self) -> None:
        cfg = AcousticFrameConfig(
            carrier_hz=4_000.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            amplitude=0.35,
            lead_silence_s=0.02,
            trail_silence_s=0.02,
        )
        self.assertEqual(cfg.pilot_symbols, DEFAULT_PILOT_PREAMBLE)
        gate = QAMRefusalGate(
            expected_quorum=1,
            acceptance_radius=0.35,
            null_conflict_radius=0.30,
        )
        for payload in (("Q0", "Q0", "Q0", "Q0"), ("Q0", "Q1", "Q2", "Q3")):
            tx = generate_framed_qpsk_samples(payload, cfg)
            for seed in range(5):
                rx = simulate_acoustic_channel(
                    tx,
                    delay_samples=73,
                    gain=0.6,
                    noise_std=0.015,
                    seed=seed,
                )
                sub = AcousticCaptureSubstrate(rx, payload_count=len(payload), config=cfg)
                cal = sub.calibrate()
                self.assertLessEqual(
                    abs(cal["detected_start_sample"] - (cfg.lead_silence_samples + 73)), 20
                )
                self.assertGreater(cal["sync_coherence"], 0.95)
                for tick, expected_label in enumerate(payload):
                    dec = gate.evaluate(sub.observe(tick))
                    self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
                    self.assertEqual(dec.decoded_symbol, expected_label)

    def test_silence_pure_noise_empty_wav_and_stereo_channel_selection(self) -> None:
        cfg = AcousticFrameConfig(
            carrier_hz=4_000.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            lead_silence_s=0.01,
            trail_silence_s=0.01,
        )
        with self.assertRaises(AcousticCaptureError):
            find_frame_start([0.0] * 4000, cfg, payload_count=2)

        rng = random.Random(2026)
        noise = [rng.gauss(0.0, 0.1) for _ in range(4500)]
        with self.assertRaises(AcousticCaptureError):
            find_frame_start(noise, cfg, payload_count=2, min_sync_coherence=0.85)

        with tempfile.TemporaryDirectory() as tmp:
            empty_path = Path(tmp) / "empty.wav"
            with wave.open(str(empty_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16_000)
                wav.writeframes(b"")
            with self.assertRaises(AcousticCaptureError):
                read_mono_wav(empty_path)

            # Stereo WAV: channel 0 carries QPSK frame, channel 1 is silence.
            payload = ("Q1", "Q3")
            ch0 = generate_framed_qpsk_samples(payload, cfg)
            stereo_path = Path(tmp) / "stereo_frame.wav"
            interleaved = bytearray()
            for v in ch0:
                interleaved.extend(struct.pack("<hh", int(round(v * 32767.0)), 0))
            with wave.open(str(stereo_path), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(16_000)
                wav.writeframes(bytes(interleaved))

            with self.assertRaises(AcousticCaptureError):
                load_acoustic_wav_substrate(stereo_path, payload_count=2, config=cfg)

            sub_ch0 = load_acoustic_wav_substrate(
                stereo_path, payload_count=2, config=cfg, channel=0
            )
            sub_ch0.calibrate()
            gate = QAMRefusalGate(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)
            for tick, expected_label in enumerate(payload):
                dec = gate.evaluate(sub_ch0.observe(tick))
                self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
                self.assertEqual(dec.decoded_symbol, expected_label)

            with self.assertRaises(AcousticCaptureError):
                read_mono_wav(stereo_path, channel=2)

    def test_multi_source_quorum_on_acoustic_substrate(self) -> None:
        cfg = AcousticFrameConfig(
            carrier_hz=4_000.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            expected_quorum=2,
            lead_silence_s=0.01,
            trail_silence_s=0.01,
        )
        payload = ("Q2", "Q0")
        tx = generate_framed_qpsk_samples(payload, cfg)
        gate = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45, null_conflict_radius=0.55)

        sub_ok = AcousticCaptureSubstrate(
            tx,
            payload_count=2,
            config=cfg,
            contributing_sources=("mic.a", "mic.b"),
        )
        sub_ok.calibrate()
        for tick, expected_label in enumerate(payload):
            dec = gate.evaluate(sub_ok.observe(tick))
            self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
            self.assertEqual(dec.decoded_symbol, expected_label)

        sub_short = AcousticCaptureSubstrate(
            tx,
            payload_count=2,
            config=cfg,
            contributing_sources=("mic.a",),
        )
        sub_short.calibrate()
        dec_short = gate.evaluate(sub_short.observe(0))
        self.assertEqual(dec_short.status, DecisionStatus.INSUFFICIENT_QUORUM)

    def test_mocked_live_loopback_handles_windows_latency_replay_and_errors(self) -> None:
        cfg = AcousticFrameConfig(
            carrier_hz=4_000.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            amplitude=0.4,
            lead_silence_s=0.02,
            trail_silence_s=0.02,
        )
        payload = ("Q0", "Q2", "Q1")
        delay_120ms = int(0.12 * cfg.sample_rate_hz)

        class FakeArray:
            def __init__(self, data: list[float]) -> None:
                self._data = data
                self.ndim = 1

            def reshape(self, *shape: int) -> "FakeArray":
                return self

            def tolist(self) -> list[float]:
                return list(self._data)

        class FakeNP:
            float32 = float
            float64 = float

            def asarray(self, obj: object, dtype: object = None) -> FakeArray:
                if isinstance(obj, FakeArray):
                    return obj
                return FakeArray([float(x) for x in obj])  # type: ignore[union-attr]

        class FakeSD:
            def __init__(self, *, fail: bool = False) -> None:
                self.fail = fail
                self.last_tx_len = 0

            def playrec(self, tx_array: FakeArray, **kwargs: object) -> FakeArray:
                if self.fail:
                    raise RuntimeError("PortAudio device unavailable")
                raw = tx_array.tolist()
                self.last_tx_len = len(raw)
                # Simulate realistic 120 ms speaker-to-mic latency + attenuation + noise,
                # truncated to len(raw) exactly as sounddevice.playrec does!
                rx = simulate_acoustic_channel(
                    raw,
                    delay_samples=delay_120ms,
                    gain=0.45,
                    echo_delay_samples=15,
                    echo_gain=0.08,
                    noise_std=0.008,
                    seed=77,
                )[: len(raw)]
                return FakeArray(rx)

            def query_devices(self, device: object, kind: str) -> dict[str, object]:
                return {"name": f"mock-{kind}-{device}"}

        fake_sd = FakeSD()
        fake_np = FakeNP()
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "live_capture.wav"
            with mock.patch.object(
                acoustic_mod, "_import_live_audio_deps", return_value=(fake_sd, fake_np)
            ):
                live_sub = capture_live_acoustic_loopback(
                    payload,
                    config=cfg,
                    input_device=1,
                    output_device=2,
                    capture_tail_s=0.35,
                    save_wav_path=wav_path,
                )
            self.assertTrue(live_sub.is_live_capture)
            cal = live_sub.calibrate()
            self.assertEqual(cal["provenance"]["input_device"], "mock-input-1")
            self.assertEqual(cal["provenance"]["output_device"], "mock-output-2")
            self.assertAlmostEqual(cal["provenance"]["capture_tail_s"], 0.35)
            self.assertTrue(wav_path.is_file())

            gate = QAMRefusalGate(
                expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30
            )
            for tick, expected_label in enumerate(payload):
                obs = live_sub.observe(tick)
                self.assertTrue(obs.metadata["is_live_capture"])
                dec = gate.evaluate(obs)
                self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
                self.assertEqual(dec.decoded_symbol, expected_label)

            # Offline replay of the saved WAV must also decode cleanly with is_live_capture=False!
            replay_sub = load_acoustic_wav_substrate(wav_path, payload_count=len(payload), config=cfg)
            self.assertFalse(replay_sub.is_live_capture)
            replay_sub.calibrate()
            for tick, expected_label in enumerate(payload):
                dec = gate.evaluate(replay_sub.observe(tick))
                self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
                self.assertEqual(dec.decoded_symbol, expected_label)

        # PortAudio error wraps cleanly into AcousticCaptureError
        with mock.patch.object(
            acoustic_mod, "_import_live_audio_deps", return_value=(FakeSD(fail=True), fake_np)
        ):
            with self.assertRaises(AcousticCaptureError):
                capture_live_acoustic_loopback(payload, config=cfg)

        # Missing optional dependency raises AcousticCaptureError
        with mock.patch.object(
            acoustic_mod,
            "_import_live_audio_deps",
            side_effect=AcousticCaptureError("missing optional deps"),
        ):
            with self.assertRaises(AcousticCaptureError):
                capture_live_acoustic_loopback(payload, config=cfg)

    def test_capture_lead_and_default_tail_absorb_windows_mme_latency_and_mic_fadein(self) -> None:
        cfg = AcousticFrameConfig(
            carrier_hz=4_000.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            amplitude=0.4,
            lead_silence_s=0.02,
            trail_silence_s=0.02,
        )
        payload = ("Q3", "Q0", "Q2", "Q1")

        # Validate bad capture_lead_s / capture_tail_s before touching audio hardware.
        for bad in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                capture_live_acoustic_loopback(payload, config=cfg, capture_lead_s=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                capture_live_acoustic_loopback(payload, config=cfg, capture_tail_s=bad)  # type: ignore[arg-type]

        delay_450ms = int(0.45 * cfg.sample_rate_hz)
        fadein_300ms = int(0.30 * cfg.sample_rate_hz)

        class FakeArray:
            def __init__(self, data: list[float]) -> None:
                self._data = data
                self.ndim = 1

            def reshape(self, *shape: int) -> "FakeArray":
                return self

            def tolist(self) -> list[float]:
                return list(self._data)

        class FakeNP:
            float32 = float
            float64 = float

            def asarray(self, obj: object, dtype: object = None) -> FakeArray:
                if isinstance(obj, FakeArray):
                    return obj
                return FakeArray([float(x) for x in obj])  # type: ignore[union-attr]

        class WindowsMmeFadeInSD:
            def playrec(self, tx_array: FakeArray, **kwargs: object) -> FakeArray:
                raw = tx_array.tolist()
                rx = simulate_acoustic_channel(
                    raw,
                    delay_samples=delay_450ms,
                    gain=0.35,
                    noise_std=0.004,
                    seed=91,
                )[: len(raw)]
                # Apply realistic 300 ms microphone stream wakeup gain ramp from 0.2 -> 1.0.
                for idx in range(min(fadein_300ms, len(rx))):
                    rx[idx] *= 0.2 + 0.8 * (idx / fadein_300ms)
                return FakeArray(rx)

            def query_devices(self, device: object, kind: str) -> dict[str, object]:
                return {"name": f"mme-{kind}-{device}", "hostapi": 0}

            def query_hostapis(self) -> list[dict[str, object]]:
                return [{"name": "MME"}]

        gate = QAMRefusalGate(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)
        with mock.patch.object(
            acoustic_mod,
            "_import_live_audio_deps",
            return_value=(WindowsMmeFadeInSD(), FakeNP()),
        ):
            # Defaults (capture_lead_s=0.40, capture_tail_s=0.65) must absorb both 300 ms
            # fade-in and 450 ms MME latency cleanly.
            sub = capture_live_acoustic_loopback(payload, config=cfg)

        cal = sub.calibrate()
        self.assertEqual(cal["provenance"]["input_hostapi"], "MME")
        self.assertEqual(cal["provenance"]["output_hostapi"], "MME")
        self.assertAlmostEqual(cal["provenance"]["capture_lead_s"], 0.40)
        self.assertAlmostEqual(cal["provenance"]["capture_tail_s"], 0.65)
        for tick, expected_label in enumerate(payload):
            dec = gate.evaluate(sub.observe(tick))
            self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)
            self.assertEqual(dec.decoded_symbol, expected_label)

    def test_empirical_manifest_offline_replay_and_tamper_detection(self) -> None:
        import json
        import shutil
        from rcpu import acoustic_experiment as ae
        from rcpu.acoustic_experiment import (
            replay_empirical_manifest,
            run_tier4_replay_on_captured_wavs,
        )

        manifest_path = (
            Path(__file__).resolve().parents[1]
            / "artifacts"
            / "empirical_acoustic"
            / "empirical_report.json"
        )
        if not manifest_path.is_file():
            self.skipTest("empirical acoustic capture artifacts not present")

        replay = replay_empirical_manifest(manifest_path, run_tier4=True)
        self.assertTrue(replay["all_checks_passed"])
        self.assertTrue(replay["policy_digest_verified"])
        self.assertTrue(replay["all_sha256_verified"])
        self.assertTrue(replay["all_scenarios_match_recorded"])
        self.assertTrue(replay["ambient_control_all_refused"])
        self.assertTrue(replay["ambient_strict_sync_rejected"])
        self.assertTrue(replay["ambient_matches_recorded"])
        self.assertTrue(replay["cross_carrier_all_refused"])
        self.assertTrue(replay["cross_carrier_matches_recorded"])
        self.assertTrue(replay["tier4_invariants_passed"])
        for sc in replay["scenarios"]:
            self.assertFalse(sc["is_live_capture"])
        if replay["tier4_replay"].get("available"):
            t4 = replay["tier4_replay"]
            self.assertFalse(t4["replay_is_live_capture"])
            self.assertGreaterEqual(t4["matched_commit_count"], 1)
            self.assertTrue(t4["idempotent_replay"]["cas_unchanged"])
            self.assertTrue(t4["fitted_refusal"]["is_refusal"])
            self.assertTrue(t4["low_snr_refusal_check"]["all_refused"])
            self.assertTrue(t4["low_snr_refusal_check"]["cas_unchanged"])
            self.assertTrue(t4["low_snr_refusal_check"]["wal_unchanged"])

        # Missing optional sibling Virtual Layer still verifies cleanly offline.
        with mock.patch.object(
            ae, "_resolve_sibling_tier4_imports", return_value={"has_vl": False, "has_ecpu": False}
        ):
            standalone = replay_empirical_manifest(manifest_path, run_tier4=True)
            self.assertTrue(standalone["all_checks_passed"])
            self.assertFalse(standalone["tier4_replay"]["available"])

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Tampering with 1 byte of any captured WAV must fail SHA-256 verification.
            dst = Path(tmp) / "tamper_wav"
            shutil.copytree(manifest_path.parent, dst)
            tampered_wav = dst / "live_18khz_authorized.wav"
            data = bytearray(tampered_wav.read_bytes())
            data[-1] ^= 0x01
            tampered_wav.write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                replay_empirical_manifest(dst / "empirical_report.json", run_tier4=False)

            # 2. Rogue unverified cross_carrier source_wav must fail verification.
            dst_rogue = Path(tmp) / "rogue_source"
            shutil.copytree(manifest_path.parent, dst_rogue)
            shutil.copy(dst_rogue / "live_4khz_audible.wav", dst_rogue / "rogue.wav")
            m_rogue = json.loads((dst_rogue / "empirical_report.json").read_text(encoding="utf-8"))
            m_rogue["cross_carrier_refusal_control"]["source_wav"] = "rogue.wav"
            m_rogue["cross_carrier_refusal_control"].pop("source_wav_sha256", None)
            (dst_rogue / "empirical_report.json").write_text(json.dumps(m_rogue), encoding="utf-8")
            with self.assertRaises(ValueError):
                replay_empirical_manifest(dst_rogue / "empirical_report.json", run_tier4=False)

            # 3. Tampered source_wav_sha256 must fail verification.
            m_rogue["cross_carrier_refusal_control"]["source_wav"] = "live_18khz_authorized.wav"
            m_rogue["cross_carrier_refusal_control"]["source_wav_sha256"] = "0" * 64
            (dst_rogue / "empirical_report.json").write_text(json.dumps(m_rogue), encoding="utf-8")
            with self.assertRaises(ValueError):
                replay_empirical_manifest(dst_rogue / "empirical_report.json", run_tier4=False)

            # 4. Tampered gate_policy.policy_digest, empty scenarios, duplicate IDs, wrong schema.
            for mutate in (
                lambda m: m["gate_policy"].__setitem__("policy_digest", "0" * 64),
                lambda m: m.__setitem__("scenarios", []),
                lambda m: m.__setitem__("schema", "wrong.schema.v0"),
                lambda m: m["scenarios"].append(dict(m["scenarios"][0])),
                lambda m: m["scenarios"][0].__setitem__("wav_size_bytes", 1),
            ):
                dst_bad = Path(tmp) / f"bad_{id(mutate)}"
                shutil.copytree(manifest_path.parent, dst_bad)
                m_bad = json.loads((dst_bad / "empirical_report.json").read_text(encoding="utf-8"))
                mutate(m_bad)
                (dst_bad / "empirical_report.json").write_text(json.dumps(m_bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    replay_empirical_manifest(dst_bad / "empirical_report.json", run_tier4=False)

            # 5. Path traversal outside manifest directory must be rejected.
            outside_wav = Path(tmp) / "outside.wav"
            write_mono_wav(outside_wav, 48_000, [0.0] * 48_000)
            dst_trav = Path(tmp) / "traversal"
            shutil.copytree(manifest_path.parent, dst_trav)
            m_trav = json.loads((dst_trav / "empirical_report.json").read_text(encoding="utf-8"))
            m_trav["ambient_silence_control"]["wav_filename"] = "../outside.wav"
            m_trav["ambient_silence_control"]["wav_sha256"] = ae.sha256_file(outside_wav)
            (dst_trav / "empirical_report.json").write_text(json.dumps(m_trav), encoding="utf-8")
            with self.assertRaises(ValueError):
                replay_empirical_manifest(dst_trav / "empirical_report.json", run_tier4=False)

            # 6. CLI exit code must be non-zero when cross-carrier refusal control fails.
            dst_cli = Path(tmp) / "cli_fail"
            shutil.copytree(manifest_path.parent, dst_cli)
            m_cli = json.loads((dst_cli / "empirical_report.json").read_text(encoding="utf-8"))
            m_cli["cross_carrier_refusal_control"]["config"]["carrier_hz"] = 18_000.0
            (dst_cli / "empirical_report.json").write_text(json.dumps(m_cli), encoding="utf-8")
            with mock.patch("builtins.print"):
                rc = ae.main(["--replay-manifest", str(dst_cli / "empirical_report.json"), "--no-tier4"])
            self.assertEqual(rc, 1)

            # 7. Silent authorized WAV in Tier 4 replay degrades cleanly without uncaught crash.
            silent_wav = Path(tmp) / "silent.wav"
            write_mono_wav(silent_wav, 48_000, [0.0] * 96_000)
            cfg_18k = AcousticFrameConfig(carrier_hz=18_000.0, sample_rate_hz=48_000, symbol_duration_s=0.08)
            t4_silent = run_tier4_replay_on_captured_wavs(
                authorized_wav_path=silent_wav,
                authorized_config=cfg_18k,
                authorized_payload=("Q3", "Q0", "Q2", "Q1"),
                refused_wav_path=silent_wav,
                refused_config=cfg_18k,
                refused_payload=("Q3", "Q0", "Q2", "Q1"),
            )
            if t4_silent.get("available"):
                self.assertIsNotNone(t4_silent["authorized_calibration_error"])
                self.assertEqual(t4_silent["committed_count"], 0)
                self.assertEqual(t4_silent["final_cas_epoch"], 0)
                self.assertTrue(t4_silent["low_snr_refusal_check"]["all_refused"])

            # Mismatched expected_quorum rejected explicitly.
            cfg_q2 = AcousticFrameConfig(
                carrier_hz=18_000.0, sample_rate_hz=48_000, symbol_duration_s=0.08, expected_quorum=2
            )
            with self.assertRaises(ValueError):
                run_tier4_replay_on_captured_wavs(
                    authorized_wav_path=silent_wav,
                    authorized_config=cfg_18k,
                    authorized_payload=("Q3", "Q0"),
                    refused_wav_path=silent_wav,
                    refused_config=cfg_q2,
                    refused_payload=("Q3", "Q0"),
                )

    def test_write_mono_wav_rejects_non_finite_and_calibrate_sync_coherence_includes_wave_coherence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError):
                    write_mono_wav(Path(tmp) / "bad.wav", 16_000, [0.0, bad, 0.0])

        # Pure wideband noise: calibrate() sync_coherence must reflect low wave_coherence,
        # matching find_frame_start's coherence definition rather than only in-band pilot_coherence.
        cfg = AcousticFrameConfig(
            carrier_hz=4_000.0,
            sample_rate_hz=16_000,
            symbol_duration_s=0.02,
            lead_silence_s=0.01,
            trail_silence_s=0.01,
        )
        rng = random.Random(1234)
        noise = [rng.gauss(0.0, 0.1) for _ in range(4500)]
        sub = AcousticCaptureSubstrate(noise, payload_count=2, config=cfg)
        cal = sub.calibrate()
        self.assertIsNotNone(cal["pilot_coherence"])
        self.assertIsNotNone(cal["wave_coherence"])
        self.assertAlmostEqual(
            cal["sync_coherence"],
            min(cal["pilot_coherence"], cal["wave_coherence"]),
            places=12,
        )
        self.assertLess(cal["wave_coherence"], 0.30)
        self.assertLess(cal["sync_coherence"], 0.30)


if __name__ == "__main__":
    unittest.main()
