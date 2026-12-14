"""Reproducible empirical live speaker-to-microphone acoustic experiment and WAV replay.

Captures real physical acoustic QPSK packets via ``capture_live_acoustic_loopback``,
records raw 16-bit mono WAV files with SHA-256 digests and exact PortAudio device
provenance, evaluates ``QAMRefusalGate`` authorization vs. refusal across physical
regimes (near-ultrasonic 18 kHz, audible 4 kHz, low-SNR noise floor, long-packet
stationary-tone DSP suppression, and zero-TX ambient room noise), and exercises
offline WAV replay plus Tier 4 Virtual Layer / Ed25519 quorum / E-CPU projection.

Core ``rcpu`` keeps zero mandatory runtime dependencies: ``sounddevice``/``numpy``
are imported lazily only for live capture, and sibling ``vl``/``mailcpu`` packages
are imported optionally when present alongside ``R-CPU-main``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .acoustic import (
    DEFAULT_PILOT_PREAMBLE,
    AcousticCaptureError,
    AcousticCaptureSubstrate,
    AcousticFrameConfig,
    _import_live_audio_deps,
    capture_live_acoustic_loopback,
    find_frame_start,
    list_audio_devices,
    load_acoustic_wav_substrate,
    write_mono_wav,
)
from .channel_est import ChannelEstimationError
from .qam_gate import DecisionStatus, QAMRefusalGate
from .vl_bridge import (
    Tier4CommitReceipt,
    Tier4RefusalReceipt,
    VirtualLayerAuthorityBridge,
    to_ecpu_phase_observation,
)

DEFAULT_GATE_ACCEPTANCE_RADIUS = 0.35
DEFAULT_GATE_NULL_CONFLICT_RADIUS = 0.30


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _config_to_dict(cfg: AcousticFrameConfig) -> dict[str, Any]:
    return {
        "carrier_hz": cfg.carrier_hz,
        "sample_rate_hz": cfg.sample_rate_hz,
        "symbol_duration_s": cfg.symbol_duration_s,
        "pilot_symbols": list(cfg.pilot_symbols),
        "amplitude": cfg.amplitude,
        "lead_silence_s": cfg.lead_silence_s,
        "trail_silence_s": cfg.trail_silence_s,
        "ramp_fraction": cfg.ramp_fraction,
        "core_trim_fraction": cfg.core_trim_fraction,
        "continuous_carrier": cfg.continuous_carrier,
        "uncertainty_sigma": cfg.uncertainty_sigma,
        "expected_quorum": cfg.expected_quorum,
    }


def _config_from_dict(data: dict[str, Any]) -> AcousticFrameConfig:
    return AcousticFrameConfig(
        carrier_hz=float(data["carrier_hz"]),
        sample_rate_hz=int(data["sample_rate_hz"]),
        symbol_duration_s=float(data["symbol_duration_s"]),
        pilot_symbols=tuple(data["pilot_symbols"]),
        amplitude=float(data["amplitude"]),
        lead_silence_s=float(data["lead_silence_s"]),
        trail_silence_s=float(data["trail_silence_s"]),
        ramp_fraction=float(data["ramp_fraction"]),
        core_trim_fraction=float(data["core_trim_fraction"]),
        continuous_carrier=bool(data["continuous_carrier"]),
        uncertainty_sigma=float(data["uncertainty_sigma"]),
        expected_quorum=int(data["expected_quorum"]),
    )


def evaluate_substrate_with_gate(
    substrate: AcousticCaptureSubstrate,
    expected_payload: Sequence[str],
    gate: QAMRefusalGate,
) -> dict[str, Any]:
    """Calibrate an acoustic substrate and evaluate all payload ticks through QAMRefusalGate."""
    payload = tuple(expected_payload)
    try:
        cal = substrate.calibrate()
    except (AcousticCaptureError, ChannelEstimationError) as exc:
        return {
            "calibrated": False,
            "calibration_error": f"{type(exc).__name__}: {exc}",
            "is_live_capture": substrate.is_live_capture,
            "expected_payload": list(payload),
            "authorized_count": 0,
            "authorized_match_count": 0,
            "refused_count": len(payload),
            "symbols": [],
        }

    ce = cal.get("channel_estimate")
    residual_pct: float | None = None
    if isinstance(ce, dict) and ce.get("gain", 0.0) > 0.0:
        residual_pct = round(100.0 * float(ce["residual_rms"]) / float(ce["gain"]), 4)

    prov = cal.get("provenance", {})
    est_latency_s: float | None = None
    if isinstance(prov, dict) and "capture_lead_samples" in prov:
        lead_total = int(prov["capture_lead_samples"]) + substrate.config.lead_silence_samples
        est_latency_s = round(
            (int(cal["detected_start_sample"]) - lead_total) / float(substrate.config.sample_rate_hz),
            6,
        )

    symbols_report: list[dict[str, Any]] = []
    authorized_count = 0
    authorized_match_count = 0
    refused_count = 0
    max_unc = 0.0
    max_dist: float | None = None

    for tick, expected_label in enumerate(payload):
        obs = substrate.observe(tick)
        dec = gate.evaluate(obs)
        is_auth = dec.status == DecisionStatus.AUTHORIZED
        matched = is_auth and dec.decoded_symbol == expected_label
        if is_auth:
            authorized_count += 1
            if matched:
                authorized_match_count += 1
        else:
            refused_count += 1

        max_unc = max(max_unc, obs.uncertainty_radius)
        if dec.distance_to_target is not None:
            max_dist = (
                dec.distance_to_target
                if max_dist is None
                else max(max_dist, dec.distance_to_target)
            )
        meta = obs.to_dict()["metadata"]
        symbols_report.append(
            {
                "tick": tick,
                "expected_symbol": expected_label,
                "status": dec.status.value,
                "decoded_symbol": dec.decoded_symbol,
                "matched": matched,
                "reason": dec.reason,
                "equalized_i": round(obs.raw_i, 6),
                "equalized_q": round(obs.raw_q, 6),
                "magnitude": round(obs.magnitude, 6),
                "phase_rad": round(obs.phase_rad, 6),
                "distance_to_target": (
                    None if dec.distance_to_target is None else round(dec.distance_to_target, 6)
                ),
                "uncertainty_radius": round(obs.uncertainty_radius, 6),
                "snr_db": meta.get("snr_db"),
                "half_window_drift": meta.get("half_window_drift"),
                "is_live_capture": meta.get("is_live_capture"),
                "observation_digest": obs.digest(),
                "decision_digest": dec.digest(),
            }
        )

    return {
        "calibrated": True,
        "calibration": cal,
        "pilot_residual_percent": residual_pct,
        "estimated_roundtrip_latency_s": est_latency_s,
        "is_live_capture": substrate.is_live_capture,
        "expected_payload": list(payload),
        "authorized_count": authorized_count,
        "authorized_match_count": authorized_match_count,
        "refused_count": refused_count,
        "max_uncertainty_radius": round(max_unc, 6),
        "max_distance_to_target": None if max_dist is None else round(max_dist, 6),
        "symbols": symbols_report,
    }


def _resolve_sibling_tier4_imports() -> dict[str, Any]:
    """Optionally resolve sibling Virtual Layer and E-CPU packages without vendoring."""
    workspace_root = Path(__file__).resolve().parents[2]
    vl_python = workspace_root / "The Virtual Layer" / "python"
    ecpu_root = workspace_root / "E-CPU-main"
    if vl_python.is_dir() and str(vl_python) not in sys.path:
        sys.path.insert(0, str(vl_python))
    if ecpu_root.is_dir() and str(ecpu_root) not in sys.path:
        sys.path.insert(0, str(ecpu_root))

    resolved: dict[str, Any] = {"has_vl": False, "has_ecpu": False}
    try:
        from vl.authority import (  # type: ignore[import-not-found]
            CasQuantumRegister,
            Ed25519QuorumCluster,
            EffectLedger,
            ReceiverHypervisor,
        )
        from vl.canonical import Ed25519Keypair  # type: ignore[import-not-found]
        from vl.ground import NavigationCostVector  # type: ignore[import-not-found]
        from vl.signal import (  # type: ignore[import-not-found]
            SIGNAL8_GROUND,
            Signal8Backend,
            SignalPhasorValue,
        )
        from vl.triad import EpistemicStatus  # type: ignore[import-not-found]

        resolved.update(
            {
                "has_vl": True,
                "CasQuantumRegister": CasQuantumRegister,
                "Ed25519QuorumCluster": Ed25519QuorumCluster,
                "EffectLedger": EffectLedger,
                "ReceiverHypervisor": ReceiverHypervisor,
                "Ed25519Keypair": Ed25519Keypair,
                "NavigationCostVector": NavigationCostVector,
                "SIGNAL8_GROUND": SIGNAL8_GROUND,
                "Signal8Backend": Signal8Backend,
                "SignalPhasorValue": SignalPhasorValue,
                "EpistemicStatus": EpistemicStatus,
            }
        )
    except ImportError:
        pass

    try:
        from mailcpu.observation import PhaseObservation  # type: ignore[import-not-found]

        resolved.update({"has_ecpu": True, "PhaseObservation": PhaseObservation})
    except ImportError:
        pass

    return resolved


def _hostapi_name_from_device(dev_info: Any, hostapis: Sequence[Any]) -> str:
    idx = dev_info.get("hostapi", -1) if hasattr(dev_info, "get") else -1
    if isinstance(idx, int) and 0 <= idx < len(hostapis):
        return str(hostapis[idx]["name"])
    return "unknown"


def _resolve_manifest_wav(base_dir: Path, raw_name: Any, field_name: str) -> Path:
    """Resolve a manifest WAV filename strictly inside ``base_dir`` (no traversal or escape)."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError(f"{field_name} must be a non-empty filename string")
    if "/" in raw_name or "\\" in raw_name or raw_name in (".", ".."):
        raise ValueError(f"{field_name} must be a plain filename without path separators: {raw_name!r}")
    candidate = Path(raw_name)
    if candidate.is_absolute() or candidate.name != raw_name:
        raise ValueError(f"{field_name} must not escape the manifest directory: {raw_name!r}")
    resolved_base = base_dir.resolve()
    resolved_path = (resolved_base / raw_name).resolve()
    if resolved_path.parent != resolved_base:
        raise ValueError(f"{field_name} resolves outside the manifest directory: {raw_name!r}")
    if not resolved_path.is_file():
        raise FileNotFoundError(f"missing captured WAV ({field_name}): {resolved_path}")
    return resolved_path


def _eval_matches_recorded(replayed: dict[str, Any], recorded: dict[str, Any]) -> bool:
    if not isinstance(recorded, dict):
        return False
    return (
        bool(replayed.get("calibrated")) == bool(recorded.get("calibrated"))
        and replayed.get("authorized_count") == recorded.get("authorized_count")
        and replayed.get("authorized_match_count") == recorded.get("authorized_match_count")
        and replayed.get("refused_count") == recorded.get("refused_count")
        and [s["status"] for s in replayed.get("symbols", [])]
        == [s["status"] for s in recorded.get("symbols", [])]
        and [s["decoded_symbol"] for s in replayed.get("symbols", [])]
        == [s["decoded_symbol"] for s in recorded.get("symbols", [])]
    )


def _tier4_invariants_ok(tier4_check: dict[str, Any]) -> bool:
    if not tier4_check.get("available"):
        return True
    if tier4_check.get("replay_is_live_capture") is not False:
        return False
    low_snr = tier4_check.get("low_snr_refusal_check", {})
    if not (
        low_snr.get("all_refused") is True
        and low_snr.get("cas_unchanged") is True
        and low_snr.get("wal_unchanged") is True
    ):
        return False
    committed = int(tier4_check.get("committed_count", 0))
    if committed != int(tier4_check.get("matched_commit_count", -1)):
        return False
    if committed != int(tier4_check.get("final_cas_epoch", -1)):
        return False
    if committed > 0:
        idem = tier4_check.get("idempotent_replay", {})
        fitted = tier4_check.get("fitted_refusal", {})
        if not (
            idem.get("tested") is True
            and idem.get("executed_now") is False
            and idem.get("cas_unchanged") is True
            and fitted.get("tested") is True
            and fitted.get("is_refusal") is True
            and fitted.get("cas_unchanged") is True
        ):
            return False
    return True


def run_tier4_replay_on_captured_wavs(
    *,
    authorized_wav_path: Path | str,
    authorized_config: AcousticFrameConfig,
    authorized_payload: Sequence[str],
    refused_wav_path: Path | str,
    refused_config: AcousticFrameConfig,
    refused_payload: Sequence[str],
    acceptance_radius: float = DEFAULT_GATE_ACCEPTANCE_RADIUS,
    null_conflict_radius: float = DEFAULT_GATE_NULL_CONFLICT_RADIUS,
) -> dict[str, Any]:
    """Exercise full Tier 4 Virtual Layer / Ed25519 quorum / E-CPU admission on saved WAVs."""
    if authorized_config.expected_quorum != refused_config.expected_quorum:
        raise ValueError(
            "authorized_config.expected_quorum and refused_config.expected_quorum must match"
        )
    deps = _resolve_sibling_tier4_imports()
    if not deps["has_vl"]:
        return {
            "available": False,
            "reason": "sibling Virtual Layer python package not found on workspace path",
        }

    gate = QAMRefusalGate(
        expected_quorum=authorized_config.expected_quorum,
        acceptance_radius=acceptance_radius,
        null_conflict_radius=null_conflict_radius,
    )

    auth_sub = load_acoustic_wav_substrate(
        authorized_wav_path,
        payload_count=len(authorized_payload),
        config=authorized_config,
        domain_name="acoustic.empirical.replay",
        contributing_sources=("acoustic.empirical.replay",),
    )
    auth_observations: tuple[Any, ...] = ()
    auth_calibration_error: str | None = None
    auth_cal: dict[str, Any] | None = None
    try:
        auth_cal = auth_sub.calibrate()
        auth_observations = auth_sub.observe_all()
    except (AcousticCaptureError, ChannelEstimationError) as exc:
        auth_calibration_error = f"{type(exc).__name__}: {exc}"

    ref_sub = load_acoustic_wav_substrate(
        refused_wav_path,
        payload_count=len(refused_payload),
        config=refused_config,
        domain_name="acoustic.empirical.low_snr",
        contributing_sources=("acoustic.empirical.low_snr",),
    )
    ref_observations: tuple[Any, ...] = ()
    ref_calibration_error: str | None = None
    try:
        ref_sub.calibrate()
        ref_observations = ref_sub.observe_all()
    except (AcousticCaptureError, ChannelEstimationError) as exc:
        ref_calibration_error = f"{type(exc).__name__}: {exc}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        wal_path = tmp_path / "empirical_tier4.wal.jsonl"
        ground_fp = deps["SIGNAL8_GROUND"].fingerprint
        hypervisor = deps["ReceiverHypervisor"](
            admitted_ground_fingerprints={ground_fp},
            cost_ceiling=deps["NavigationCostVector"](
                latency_ms=100.0,
                compute_ops=1000.0,
                bytes_moved=4096.0,
                verification_ops=100.0,
                probe_count=10.0,
            ),
        )
        ledger = deps["EffectLedger"](wal_path)
        cas = deps["CasQuantumRegister"]()
        quorum = deps["Ed25519QuorumCluster"](
            "rcpu.empirical.acoustic.tier4.v1",
            {
                "auth-1": deps["Ed25519Keypair"].from_seed(bytes([11] * 32)),
                "auth-2": deps["Ed25519Keypair"].from_seed(bytes([22] * 32)),
                "auth-3": deps["Ed25519Keypair"].from_seed(bytes([33] * 32)),
            },
        )
        signal_backend = deps["Signal8Backend"]()
        bridge = VirtualLayerAuthorityBridge(
            gate=gate,
            hypervisor=hypervisor,
            effect_ledger=ledger,
            cas_register=cas,
            ground_fingerprint=ground_fp,
            lineage_id="rcpu.empirical.acoustic.tier4.v1",
            quorum=quorum,
            signal_phasor_type=deps["SignalPhasorValue"],
            signal_backend=signal_backend,
            observer=1,
        )

        unit_cost = deps["NavigationCostVector"](latency_ms=2.0, compute_ops=50.0)

        # 1. Admit authorized WAV observations.
        commit_records: list[dict[str, Any]] = []
        ecpu_projections: list[dict[str, Any]] = []
        first_committed_obs = None
        first_committed_reg = None
        for tick, (obs, expected_label) in enumerate(zip(auth_observations, authorized_payload)):
            reg_name = f"reg_{tick}"
            receipt = bridge.admit_observation(
                obs,
                target_register=reg_name,
                epistemic_status=deps["EpistemicStatus"].CERTIFIED_GROUND,
                cost=unit_cost,
            )
            if isinstance(receipt, Tier4CommitReceipt):
                if first_committed_obs is None:
                    first_committed_obs = obs
                    first_committed_reg = reg_name
                commit_records.append(
                    {
                        "tick": tick,
                        "expected_symbol": expected_label,
                        "stage": receipt.stage,
                        "executed_now": receipt.executed_now,
                        "decoded_symbol": receipt.decoded_symbol,
                        "matched": receipt.decoded_symbol == expected_label,
                        "signal8_coordinate": receipt.signal8_coordinate,
                        "epoch": receipt.epoch,
                        "quorum_certificate_digest": receipt.quorum_certificate_digest,
                        "state_digest": receipt.state_digest,
                    }
                )
                if deps["has_ecpu"]:
                    phase_obs = to_ecpu_phase_observation(
                        obs,
                        receipt.decision,
                        deps["PhaseObservation"],
                    )
                    ecpu_projections.append(
                        {
                            "tick": tick,
                            "source": phase_obs.source,
                            "logical_time": phase_obs.logical_time,
                            "phase_quadrant": phase_obs.phase_quadrant,
                            "active_chronons": phase_obs.active_chronons,
                        }
                    )
            else:
                commit_records.append(
                    {
                        "tick": tick,
                        "expected_symbol": expected_label,
                        "stage": receipt.stage,
                        "reason": receipt.reason,
                        "pinned_epoch": receipt.pinned_epoch,
                    }
                )

        epoch_after_commits = cas.epoch

        # 2. Verify idempotent WAL replay leaves CAS epoch unchanged.
        idempotent_replay: dict[str, Any] = {"tested": False}
        if first_committed_obs is not None and first_committed_reg is not None:
            replayed = bridge.admit_observation(
                first_committed_obs,
                target_register=first_committed_reg,
                epistemic_status=deps["EpistemicStatus"].CERTIFIED_GROUND,
                cost=unit_cost,
            )
            idempotent_replay = {
                "tested": True,
                "stage": replayed.stage,
                "executed_now": getattr(replayed, "executed_now", None),
                "epoch_before": epoch_after_commits,
                "epoch_after": cas.epoch,
                "cas_unchanged": cas.epoch == epoch_after_commits,
            }

        # 3. Verify uncertified FITTED epistemic status is refused by ReceiverHypervisor.
        fitted_refusal: dict[str, Any] = {"tested": False}
        if first_committed_obs is not None:
            fitted_receipt = bridge.admit_observation(
                first_committed_obs,
                target_register="reg_fitted_should_refuse",
                epistemic_status=deps["EpistemicStatus"].FITTED,
                cost=unit_cost,
            )
            fitted_refusal = {
                "tested": True,
                "is_refusal": isinstance(fitted_receipt, Tier4RefusalReceipt),
                "stage": fitted_receipt.stage,
                "reason": getattr(fitted_receipt, "reason", None),
                "cas_unchanged": cas.epoch == epoch_after_commits,
            }

        # 4. Verify physical low-SNR refused WAV leaves CAS epoch and WAL untouched.
        wal_lines_before_refused = (
            len(wal_path.read_text(encoding="utf-8").splitlines()) if wal_path.exists() else 0
        )
        low_snr_results: list[dict[str, Any]] = []
        for tick, obs in enumerate(ref_observations):
            receipt = bridge.admit_observation(
                obs,
                target_register=f"refused_reg_{tick}",
                epistemic_status=deps["EpistemicStatus"].CERTIFIED_GROUND,
                cost=unit_cost,
            )
            low_snr_results.append(
                {
                    "tick": tick,
                    "is_refusal": isinstance(receipt, Tier4RefusalReceipt),
                    "stage": receipt.stage,
                    "reason": getattr(receipt, "reason", None),
                    "pinned_epoch": getattr(receipt, "pinned_epoch", None),
                }
            )
        wal_lines_after_refused = (
            len(wal_path.read_text(encoding="utf-8").splitlines()) if wal_path.exists() else 0
        )

        ref_all_refused = (
            ref_calibration_error is not None
            or (
                len(low_snr_results) == len(refused_payload)
                and all(r["is_refusal"] for r in low_snr_results)
            )
        )

        return {
            "available": True,
            "has_ecpu": deps["has_ecpu"],
            "replay_is_live_capture": auth_sub.is_live_capture,
            "authorized_calibration_error": auth_calibration_error,
            "authorized_wav_calibration_sync_coherence": (
                None if auth_cal is None else auth_cal["sync_coherence"]
            ),
            "authorized_wav_calibration_pilot_coherence": (
                None if auth_cal is None else auth_cal["pilot_coherence"]
            ),
            "authorized_wav_calibration_wave_coherence": (
                None if auth_cal is None else auth_cal["wave_coherence"]
            ),
            "committed_count": sum(1 for r in commit_records if r["stage"] == "committed"),
            "matched_commit_count": sum(
                1 for r in commit_records if r["stage"] == "committed" and r.get("matched")
            ),
            "final_cas_epoch": cas.epoch,
            "final_registers": bridge.registers,
            "commits": commit_records,
            "idempotent_replay": idempotent_replay,
            "fitted_refusal": fitted_refusal,
            "low_snr_refusal_check": {
                "calibration_error": ref_calibration_error,
                "evaluated_ticks": len(low_snr_results),
                "all_refused": ref_all_refused,
                "cas_unchanged": cas.epoch == epoch_after_commits,
                "wal_unchanged": wal_lines_before_refused == wal_lines_after_refused,
                "wal_lines_before": wal_lines_before_refused,
                "wal_lines_after": wal_lines_after_refused,
                "ticks": low_snr_results,
            },
            "ecpu_projections": ecpu_projections,
        }


def run_empirical_acoustic_suite(
    out_dir: Path | str,
    *,
    input_device: int | str | None = None,
    output_device: int | str | None = None,
    run_tier4: bool = True,
) -> dict[str, Any]:
    """Run live speaker-to-microphone acoustic empirical battery and save raw WAVs + manifest."""
    sd, np = _import_live_audio_deps()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    gate = QAMRefusalGate(
        expected_quorum=1,
        acceptance_radius=DEFAULT_GATE_ACCEPTANCE_RADIUS,
        null_conflict_radius=DEFAULT_GATE_NULL_CONFLICT_RADIUS,
    )

    short_payload = ("Q3", "Q0", "Q2", "Q1")
    long_payload = ("Q3", "Q0", "Q2", "Q1", "Q2", "Q0")

    scenario_specs: list[dict[str, Any]] = [
        {
            "id": "live_18khz_authorized",
            "description": "Near-ultrasonic 18 kHz QPSK inside host linear DSP window (0.80 s active packet)",
            "wav_filename": "live_18khz_authorized.wav",
            "payload": short_payload,
            "config": AcousticFrameConfig(
                carrier_hz=18_000.0,
                sample_rate_hz=48_000,
                symbol_duration_s=0.08,
                pilot_symbols=DEFAULT_PILOT_PREAMBLE,
                amplitude=0.35,
                lead_silence_s=0.05,
                trail_silence_s=0.05,
                core_trim_fraction=0.28,
            ),
            "capture_lead_s": 0.40,
            "capture_tail_s": 0.65,
        },
        {
            "id": "live_4khz_audible",
            "description": "Audible 4 kHz QPSK inside host linear DSP window (0.80 s active packet)",
            "wav_filename": "live_4khz_audible.wav",
            "payload": short_payload,
            "config": AcousticFrameConfig(
                carrier_hz=4_000.0,
                sample_rate_hz=48_000,
                symbol_duration_s=0.08,
                pilot_symbols=DEFAULT_PILOT_PREAMBLE,
                amplitude=0.35,
                lead_silence_s=0.05,
                trail_silence_s=0.05,
                core_trim_fraction=0.28,
            ),
            "capture_lead_s": 0.40,
            "capture_tail_s": 0.65,
        },
        {
            "id": "live_4khz_low_snr_refusal",
            "description": "Physical refusal control: 4 kHz TX at amplitude=0.008 near ambient noise floor",
            "wav_filename": "live_4khz_low_snr_refusal.wav",
            "payload": short_payload,
            "config": AcousticFrameConfig(
                carrier_hz=4_000.0,
                sample_rate_hz=48_000,
                symbol_duration_s=0.08,
                pilot_symbols=DEFAULT_PILOT_PREAMBLE,
                amplitude=0.008,
                lead_silence_s=0.05,
                trail_silence_s=0.05,
                core_trim_fraction=0.28,
            ),
            "capture_lead_s": 0.40,
            "capture_tail_s": 0.65,
        },
        {
            "id": "live_18khz_dsp_suppression_refusal",
            "description": "Physical refusal control: 1.44 s active 18 kHz packet crossing host ~1.0 s stationary-tone suppression",
            "wav_filename": "live_18khz_dsp_suppression_refusal.wav",
            "payload": long_payload,
            "config": AcousticFrameConfig(
                carrier_hz=18_000.0,
                sample_rate_hz=48_000,
                symbol_duration_s=0.12,
                pilot_symbols=DEFAULT_PILOT_PREAMBLE,
                amplitude=0.35,
                lead_silence_s=0.05,
                trail_silence_s=0.05,
                core_trim_fraction=0.30,
            ),
            "capture_lead_s": 0.40,
            "capture_tail_s": 0.65,
        },
    ]

    scenarios_out: list[dict[str, Any]] = []
    for spec in scenario_specs:
        wav_path = out_path / spec["wav_filename"]
        cfg: AcousticFrameConfig = spec["config"]
        payload: tuple[str, ...] = spec["payload"]

        live_sub = capture_live_acoustic_loopback(
            payload,
            config=cfg,
            input_device=input_device,
            output_device=output_device,
            capture_lead_s=spec["capture_lead_s"],
            capture_tail_s=spec["capture_tail_s"],
            save_wav_path=wav_path,
            domain_name=f"acoustic.live.{spec['id']}",
            contributing_sources=(f"acoustic.live.{spec['id']}",),
        )
        live_eval = evaluate_substrate_with_gate(live_sub, payload, gate)

        # Deterministic offline replay from the saved raw WAV (must report is_live_capture=False).
        replay_sub = load_acoustic_wav_substrate(
            wav_path,
            payload_count=len(payload),
            config=cfg,
            domain_name=f"acoustic.wav.{spec['id']}",
            contributing_sources=(f"acoustic.wav.{spec['id']}",),
        )
        replay_eval = evaluate_substrate_with_gate(replay_sub, payload, gate)

        scenarios_out.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "wav_filename": spec["wav_filename"],
                "wav_sha256": sha256_file(wav_path),
                "wav_size_bytes": wav_path.stat().st_size,
                "config": _config_to_dict(cfg),
                "payload": list(payload),
                "capture_lead_s": spec["capture_lead_s"],
                "capture_tail_s": spec["capture_tail_s"],
                "live": live_eval,
                "offline_replay": replay_eval,
                "live_vs_replay_decoded_match": (
                    live_eval["calibrated"] == replay_eval["calibrated"]
                    and [s["decoded_symbol"] for s in live_eval["symbols"]]
                    == [s["decoded_symbol"] for s in replay_eval["symbols"]]
                    and [s["status"] for s in live_eval["symbols"]]
                    == [s["status"] for s in replay_eval["symbols"]]
                ),
            }
        )

    try:
        devices = list_audio_devices()
        in_info = sd.query_devices(input_device, "input")
        out_info = sd.query_devices(output_device, "output")
        hostapis = sd.query_hostapis() if hasattr(sd, "query_hostapis") else ()
    except Exception as exc:
        raise AcousticCaptureError(f"failed to query host audio devices: {exc}") from exc
    selected_input_hostapi = _hostapi_name_from_device(in_info, hostapis)
    selected_output_hostapi = _hostapi_name_from_device(out_info, hostapis)

    # Scenario 5: Live ambient room noise negative control (zero TX).
    amb_wav = out_path / "live_ambient_silence_control.wav"
    amb_cfg = AcousticFrameConfig(
        carrier_hz=18_000.0,
        sample_rate_hz=48_000,
        symbol_duration_s=0.08,
        pilot_symbols=DEFAULT_PILOT_PREAMBLE,
        amplitude=0.35,
        lead_silence_s=0.05,
        trail_silence_s=0.05,
        core_trim_fraction=0.28,
    )
    amb_duration_s = 1.80
    try:
        rec = sd.rec(
            int(round(amb_duration_s * amb_cfg.sample_rate_hz)),
            samplerate=amb_cfg.sample_rate_hz,
            channels=1,
            dtype="float32",
            device=input_device,
            blocking=True,
        )
    except Exception as exc:
        raise AcousticCaptureError(f"live sounddevice.rec ambient capture failed: {exc}") from exc
    amb_np = np.asarray(rec, dtype=np.float64).reshape(-1)
    amb_samples = [float(v) for v in amb_np.tolist()]
    write_mono_wav(amb_wav, amb_cfg.sample_rate_hz, amb_samples)

    strict_sync_rejected = False
    strict_sync_error: str | None = None
    try:
        find_frame_start(
            amb_samples,
            amb_cfg,
            payload_count=len(short_payload),
            min_sync_coherence=0.80,
        )
    except AcousticCaptureError as exc:
        strict_sync_rejected = True
        strict_sync_error = str(exc)

    amb_sub = AcousticCaptureSubstrate(
        amb_samples,
        payload_count=len(short_payload),
        config=amb_cfg,
        domain_name="acoustic.live.ambient_control",
        contributing_sources=("acoustic.live.ambient_control",),
        interface="sounddevice-rec",
        is_live_capture=True,
        provenance={
            "input_device": str(in_info["name"]),
            "input_hostapi": selected_input_hostapi,
            "saved_wav_path": str(amb_wav),
            "tx_active": False,
        },
    )
    amb_eval = evaluate_substrate_with_gate(amb_sub, short_payload, gate)
    amb_replay_sub = load_acoustic_wav_substrate(
        amb_wav,
        payload_count=len(short_payload),
        config=amb_cfg,
        domain_name="acoustic.wav.ambient_control",
        contributing_sources=("acoustic.wav.ambient_control",),
    )
    amb_replay_eval = evaluate_substrate_with_gate(amb_replay_sub, short_payload, gate)

    # Cross-carrier refusal check on saved 18 kHz WAV demodulated at 17,500 Hz.
    wrong_carrier_cfg = AcousticFrameConfig(
        carrier_hz=17_500.0,
        sample_rate_hz=48_000,
        symbol_duration_s=0.08,
        pilot_symbols=DEFAULT_PILOT_PREAMBLE,
        amplitude=0.35,
        lead_silence_s=0.05,
        trail_silence_s=0.05,
        core_trim_fraction=0.28,
    )
    wrong_carrier_wav = out_path / "live_18khz_authorized.wav"
    wrong_carrier_sub = load_acoustic_wav_substrate(
        wrong_carrier_wav,
        payload_count=len(short_payload),
        config=wrong_carrier_cfg,
        domain_name="acoustic.wav.wrong_carrier",
        contributing_sources=("acoustic.wav.wrong_carrier",),
    )
    wrong_carrier_eval = evaluate_substrate_with_gate(wrong_carrier_sub, short_payload, gate)

    tier4_report: dict[str, Any] = {"available": False, "reason": "skipped by caller"}
    if run_tier4:
        tier4_report = run_tier4_replay_on_captured_wavs(
            authorized_wav_path=out_path / "live_18khz_authorized.wav",
            authorized_config=scenario_specs[0]["config"],
            authorized_payload=short_payload,
            refused_wav_path=out_path / "live_4khz_low_snr_refusal.wav",
            refused_config=scenario_specs[2]["config"],
            refused_payload=short_payload,
        )

    report = {
        "schema": "rcpu.empirical.acoustic.v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "audio_environment": {
            "total_portaudio_devices": len(devices),
            "default_devices": list(sd.default.device),
            "selected_input_device": str(in_info["name"]),
            "selected_input_hostapi": selected_input_hostapi,
            "selected_output_device": str(out_info["name"]),
            "selected_output_hostapi": selected_output_hostapi,
        },
        "gate_policy": {
            "expected_quorum": gate.expected_quorum,
            "acceptance_radius": gate.acceptance_radius,
            "null_conflict_radius": gate.null_conflict_radius,
            "policy_digest": gate.policy_digest,
        },
        "scenarios": scenarios_out,
        "ambient_silence_control": {
            "wav_filename": amb_wav.name,
            "wav_sha256": sha256_file(amb_wav),
            "wav_size_bytes": amb_wav.stat().st_size,
            "config": _config_to_dict(amb_cfg),
            "payload": list(short_payload),
            "duration_s": amb_duration_s,
            "rms": round(float(np.sqrt(np.mean(amb_np**2))), 6),
            "peak": round(float(np.max(np.abs(amb_np))), 6),
            "strict_sync_coherence_0_80_rejected": strict_sync_rejected,
            "strict_sync_error": strict_sync_error,
            "gate_eval": amb_eval,
            "offline_replay": amb_replay_eval,
        },
        "cross_carrier_refusal_control": {
            "source_wav": wrong_carrier_wav.name,
            "source_wav_sha256": sha256_file(wrong_carrier_wav),
            "true_carrier_hz": 18_000.0,
            "demod_carrier_hz": 17_500.0,
            "config": _config_to_dict(wrong_carrier_cfg),
            "payload": list(short_payload),
            "gate_eval": wrong_carrier_eval,
        },
        "tier4_virtual_layer_replay": tier4_report,
    }

    manifest_path = out_path / "empirical_report.json"
    manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def replay_empirical_manifest(
    manifest_path: Path | str,
    *,
    run_tier4: bool = True,
) -> dict[str, Any]:
    """Independently verify SHA-256 digests and deterministically replay all saved WAVs offline."""
    path = Path(manifest_path)
    base_dir = path.parent
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("empirical manifest root must be a JSON object")
    if manifest.get("schema") != "rcpu.empirical.acoustic.v1":
        raise ValueError(f"unsupported empirical manifest schema: {manifest.get('schema')!r}")

    pol = manifest.get("gate_policy")
    if not isinstance(pol, dict):
        raise ValueError("manifest missing gate_policy object")
    gate = QAMRefusalGate(
        expected_quorum=int(pol["expected_quorum"]),
        acceptance_radius=float(pol["acceptance_radius"]),
        null_conflict_radius=float(pol["null_conflict_radius"]),
    )
    recorded_policy_digest = pol.get("policy_digest")
    if not isinstance(recorded_policy_digest, str) or gate.policy_digest != recorded_policy_digest:
        raise ValueError(
            f"gate_policy.policy_digest mismatch: expected {recorded_policy_digest!r}, "
            f"computed {gate.policy_digest!r}"
        )

    scenarios_raw = manifest.get("scenarios")
    if not isinstance(scenarios_raw, list) or not scenarios_raw:
        raise ValueError("manifest must contain a non-empty scenarios list")

    scenario_checks: list[dict[str, Any]] = []
    scenario_by_id: dict[str, dict[str, Any]] = {}
    verified_wav_shas: dict[str, str] = {}
    for sc in scenarios_raw:
        if not isinstance(sc, dict):
            raise ValueError("each scenario entry must be a JSON object")
        sc_id = sc.get("id")
        if not isinstance(sc_id, str) or not sc_id.strip():
            raise ValueError("scenario id must be a non-empty string")
        if sc_id in scenario_by_id:
            raise ValueError(f"duplicate scenario id in manifest: {sc_id!r}")
        wav_path = _resolve_manifest_wav(base_dir, sc.get("wav_filename"), f"scenarios[{sc_id}].wav_filename")
        if "wav_size_bytes" in sc and wav_path.stat().st_size != int(sc["wav_size_bytes"]):
            raise ValueError(
                f"WAV size mismatch for {sc['wav_filename']}: "
                f"expected {sc['wav_size_bytes']}, got {wav_path.stat().st_size}"
            )
        actual_sha = sha256_file(wav_path)
        if actual_sha != sc.get("wav_sha256"):
            raise ValueError(
                f"WAV SHA-256 mismatch for {sc['wav_filename']}: "
                f"expected {sc.get('wav_sha256')}, got {actual_sha}"
            )
        verified_wav_shas[sc["wav_filename"]] = actual_sha
        cfg = _config_from_dict(sc["config"])
        payload = tuple(sc["payload"])
        sub = load_acoustic_wav_substrate(
            wav_path,
            payload_count=len(payload),
            config=cfg,
            domain_name=f"acoustic.wav.{sc_id}",
            contributing_sources=(f"acoustic.wav.{sc_id}",),
        )
        if sub.is_live_capture:
            raise AssertionError("offline WAV replay must never report is_live_capture=True")
        ev = evaluate_substrate_with_gate(sub, payload, gate)
        matches_recorded = _eval_matches_recorded(ev, sc.get("offline_replay", {}))
        scenario_checks.append(
            {
                "id": sc_id,
                "sha256_verified": True,
                "is_live_capture": sub.is_live_capture,
                "authorized_match_count": ev["authorized_match_count"],
                "refused_count": ev["refused_count"],
                "matches_recorded_manifest": matches_recorded,
            }
        )
        scenario_by_id[sc_id] = sc

    # Verify ambient silence control WAV.
    amb = manifest.get("ambient_silence_control")
    if not isinstance(amb, dict):
        raise ValueError("manifest missing ambient_silence_control object")
    amb_wav = _resolve_manifest_wav(base_dir, amb.get("wav_filename"), "ambient_silence_control.wav_filename")
    if "wav_size_bytes" in amb and amb_wav.stat().st_size != int(amb["wav_size_bytes"]):
        raise ValueError(
            f"ambient WAV size mismatch for {amb['wav_filename']}: "
            f"expected {amb['wav_size_bytes']}, got {amb_wav.stat().st_size}"
        )
    actual_amb_sha = sha256_file(amb_wav)
    if actual_amb_sha != amb.get("wav_sha256"):
        raise ValueError(f"ambient WAV SHA-256 mismatch for {amb['wav_filename']}")
    verified_wav_shas[amb["wav_filename"]] = actual_amb_sha
    amb_cfg = _config_from_dict(amb["config"])
    amb_payload = tuple(amb["payload"])
    amb_sub = load_acoustic_wav_substrate(
        amb_wav,
        payload_count=len(amb_payload),
        config=amb_cfg,
        domain_name="acoustic.wav.ambient_control",
        contributing_sources=("acoustic.wav.ambient_control",),
    )
    if amb_sub.is_live_capture:
        raise AssertionError("offline ambient WAV replay must never report is_live_capture=True")
    amb_strict_rejected = False
    try:
        find_frame_start(
            amb_sub.samples,
            amb_cfg,
            payload_count=len(amb_payload),
            min_sync_coherence=0.80,
        )
    except AcousticCaptureError:
        amb_strict_rejected = True
    amb_ev = evaluate_substrate_with_gate(amb_sub, amb_payload, gate)
    amb_recorded = amb.get("offline_replay", amb.get("gate_eval", {}))
    amb_matches_recorded = _eval_matches_recorded(amb_ev, amb_recorded)

    # Verify cross-carrier refusal control (SHA-256 verified against manifest or verified scenario WAVs).
    cc = manifest.get("cross_carrier_refusal_control")
    if not isinstance(cc, dict):
        raise ValueError("manifest missing cross_carrier_refusal_control object")
    cc_wav = _resolve_manifest_wav(base_dir, cc.get("source_wav"), "cross_carrier_refusal_control.source_wav")
    actual_cc_sha = sha256_file(cc_wav)
    if "source_wav_sha256" in cc:
        if actual_cc_sha != cc["source_wav_sha256"]:
            raise ValueError(
                f"cross-carrier source_wav SHA-256 mismatch for {cc['source_wav']}: "
                f"expected {cc['source_wav_sha256']}, got {actual_cc_sha}"
            )
    else:
        expected_known_sha = verified_wav_shas.get(cc["source_wav"])
        if expected_known_sha is None or actual_cc_sha != expected_known_sha:
            raise ValueError(
                f"cross-carrier source_wav {cc['source_wav']!r} has no source_wav_sha256 "
                "and is not a SHA-256-verified scenario WAV"
            )
    cc_cfg = _config_from_dict(cc["config"])
    cc_payload = tuple(cc["payload"])
    cc_sub = load_acoustic_wav_substrate(
        cc_wav,
        payload_count=len(cc_payload),
        config=cc_cfg,
        domain_name="acoustic.wav.wrong_carrier",
        contributing_sources=("acoustic.wav.wrong_carrier",),
    )
    if cc_sub.is_live_capture:
        raise AssertionError("offline cross-carrier replay must never report is_live_capture=True")
    cc_ev = evaluate_substrate_with_gate(cc_sub, cc_payload, gate)
    cc_matches_recorded = _eval_matches_recorded(cc_ev, cc.get("gate_eval", {}))

    tier4_check: dict[str, Any] = {"available": False, "reason": "skipped"}
    if run_tier4 and "live_18khz_authorized" in scenario_by_id and "live_4khz_low_snr_refusal" in scenario_by_id:
        s_auth = scenario_by_id["live_18khz_authorized"]
        s_ref = scenario_by_id["live_4khz_low_snr_refusal"]
        tier4_check = run_tier4_replay_on_captured_wavs(
            authorized_wav_path=base_dir / s_auth["wav_filename"],
            authorized_config=_config_from_dict(s_auth["config"]),
            authorized_payload=tuple(s_auth["payload"]),
            refused_wav_path=base_dir / s_ref["wav_filename"],
            refused_config=_config_from_dict(s_ref["config"]),
            refused_payload=tuple(s_ref["payload"]),
            acceptance_radius=gate.acceptance_radius,
            null_conflict_radius=gate.null_conflict_radius,
        )

    all_scenarios_match = all(c["matches_recorded_manifest"] for c in scenario_checks)
    tier4_invariants_passed = _tier4_invariants_ok(tier4_check)
    all_checks_passed = (
        all_scenarios_match
        and all(not c["is_live_capture"] for c in scenario_checks)
        and amb_ev["authorized_count"] == 0
        and amb_strict_rejected
        and amb_matches_recorded
        and cc_ev["authorized_count"] == 0
        and cc_matches_recorded
        and tier4_invariants_passed
    )

    return {
        "manifest_path": str(path),
        "policy_digest_verified": True,
        "all_sha256_verified": True,
        "all_scenarios_match_recorded": all_scenarios_match,
        "scenarios": scenario_checks,
        "ambient_control_all_refused": amb_ev["authorized_count"] == 0,
        "ambient_strict_sync_rejected": amb_strict_rejected,
        "ambient_matches_recorded": amb_matches_recorded,
        "cross_carrier_all_refused": cc_ev["authorized_count"] == 0,
        "cross_carrier_matches_recorded": cc_matches_recorded,
        "tier4_invariants_passed": tier4_invariants_passed,
        "all_checks_passed": all_checks_passed,
        "tier4_replay": tier4_check,
    }


def _parse_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run live empirical acoustic loopback experiment or offline manifest replay."
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/empirical_acoustic",
        help="Directory to write raw captured WAV files and empirical_report.json.",
    )
    parser.add_argument("--input-device", default=None, help="PortAudio input device index or name.")
    parser.add_argument("--output-device", default=None, help="PortAudio output device index or name.")
    parser.add_argument(
        "--replay-manifest",
        default=None,
        help="Offline-verify and replay an existing empirical_report.json without touching audio hardware.",
    )
    parser.add_argument(
        "--no-tier4",
        action="store_true",
        help="Skip optional sibling Virtual Layer / E-CPU Tier 4 replay.",
    )
    args = parser.parse_args(argv)

    if args.replay_manifest:
        result = replay_empirical_manifest(args.replay_manifest, run_tier4=not args.no_tier4)
        print(json.dumps(result, indent=2))
        return 0 if result["all_checks_passed"] else 1

    report = run_empirical_acoustic_suite(
        args.out_dir,
        input_device=_parse_device(args.input_device),
        output_device=_parse_device(args.output_device),
        run_tier4=not args.no_tier4,
    )
    summary = {
        "manifest": str(Path(args.out_dir) / "empirical_report.json"),
        "devices": report["audio_environment"],
        "scenarios": [
            {
                "id": s["id"],
                "wav_sha256": s["wav_sha256"][:16],
                "live_auth_match": f"{s['live']['authorized_match_count']}/{len(s['payload'])}",
                "replay_auth_match": f"{s['offline_replay']['authorized_match_count']}/{len(s['payload'])}",
                "live_vs_replay_match": s["live_vs_replay_decoded_match"],
                "latency_s": s["live"].get("estimated_roundtrip_latency_s"),
                "pilot_res_pct": s["live"].get("pilot_residual_percent"),
                "max_unc": s["live"].get("max_uncertainty_radius"),
            }
            for s in report["scenarios"]
        ],
        "ambient_strict_sync_rejected": report["ambient_silence_control"][
            "strict_sync_coherence_0_80_rejected"
        ],
        "ambient_auth_count": report["ambient_silence_control"]["gate_eval"]["authorized_count"],
        "cross_carrier_auth_count": report["cross_carrier_refusal_control"]["gate_eval"][
            "authorized_count"
        ],
        "tier4": {
            "available": report["tier4_virtual_layer_replay"].get("available"),
            "committed_count": report["tier4_virtual_layer_replay"].get("committed_count"),
            "matched_commit_count": report["tier4_virtual_layer_replay"].get("matched_commit_count"),
            "final_cas_epoch": report["tier4_virtual_layer_replay"].get("final_cas_epoch"),
            "idempotent_cas_unchanged": report["tier4_virtual_layer_replay"]
            .get("idempotent_replay", {})
            .get("cas_unchanged"),
            "fitted_refused": report["tier4_virtual_layer_replay"]
            .get("fitted_refusal", {})
            .get("is_refusal"),
            "low_snr_all_refused": report["tier4_virtual_layer_replay"]
            .get("low_snr_refusal_check", {})
            .get("all_refused"),
            "low_snr_cas_unchanged": report["tier4_virtual_layer_replay"]
            .get("low_snr_refusal_check", {})
            .get("cas_unchanged"),
            "low_snr_wal_unchanged": report["tier4_virtual_layer_replay"]
            .get("low_snr_refusal_check", {})
            .get("wal_unchanged"),
            "ecpu_projections": len(
                report["tier4_virtual_layer_replay"].get("ecpu_projections", [])
            ),
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
