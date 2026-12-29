"""Capability protocol (`vl.capability-envelope.v1`) entrypoints for `R-CPU-main`.

Exposes:
  - `run_reversible_triplet_compiler`: Compiles multi-gate reversible 2I-Triplet
    programs, verifies exact 0-loss forward & backward inversion across inputs,
    and returns sealed timing/verification metrics.
  - `run_rayleigh_belnap_gate`: Evaluates physical/simulated IQ observations through
    R-CPU's Rayleigh uncertainty-ball SNR refusal gate mapped losslessly onto
    4-valued Belnap-Dunn epistemic states (`true`, `false`, `neither`, `conflict`),
    optionally guarding a compiled reversible 2I-Triplet execution step.

Honest scope: Software-verified reversible 2I group algebra and epistemic admission;
not a claim of physical hardware execution or authenticated RF emitters.
"""
from __future__ import annotations

import cmath
import json
import sys
from collections.abc import Mapping
from typing import Any

from .address_space import PhysicalObservation
from .belnap_gate import (
    GuardedReversibleTripletExecutor,
    RayleighBelnapGate,
)
from .qam_gate import QAMRefusalGate
from .triplet_compiler import TwoITripletCompiler


def run_reversible_triplet_compiler(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Compile a multi-gate reversible 2I-Triplet program and verify exact 0-loss inversion."""
    num_registers = int(payload["num_registers"])
    gates = list(payload["gates"])
    test_states = [list(s) for s in payload["test_states"]]
    input_bits_list = (
        [list(b) for b in payload["input_bits_list"]]
        if "input_bits_list" in payload and payload["input_bits_list"] is not None
        else None
    )

    program = TwoITripletCompiler.compile(num_registers, gates)
    report = program.verify_exact_reversibility(
        test_states,
        input_bits_list=input_bits_list,
    )
    return {
        "status": "verified" if report["exact_zero_loss"] else "refused",
        "software_verified_only": True,
        "compiler_version": report["compiler_version"],
        "program_digest": report["program_digest"],
        "verification_sha256": report["verification_sha256"],
        "num_registers": report["num_registers"],
        "gate_count": report["gate_count"],
        "cases_tested": report["cases_tested"],
        "forward_roundtrip_passed": report["forward_roundtrip_passed"],
        "backward_roundtrip_passed": report["backward_roundtrip_passed"],
        "exact_zero_loss": report["exact_zero_loss"],
        "max_coordinate_error": report["max_coordinate_error"],
        "forward_total_us": report["forward_total_us"],
        "inverse_total_us": report["inverse_total_us"],
        "sample_outputs": report["sample_outputs"],
    }


def _obs_from_dict(raw: Mapping[str, Any], default_tick: int = 0) -> PhysicalObservation:
    raw_i = float(raw["raw_i"])
    raw_q = float(raw["raw_q"])
    z = complex(raw_i, raw_q)
    mag = abs(z)
    phase = cmath.phase(z) if mag > 0.0 else 0.0
    sources = tuple(str(s) for s in raw.get("contributing_sources", ("emitter_a", "emitter_b")))
    return PhysicalObservation(
        domain=str(raw.get("domain", "sim.iq")),
        symbol_tick=int(raw.get("symbol_tick", default_tick)),
        monotonic_ns=int(raw.get("monotonic_ns", 1_000_000 + default_tick)),
        raw_i=raw_i,
        raw_q=raw_q,
        phase_rad=phase,
        magnitude=mag,
        contributing_sources=sources,
        uncertainty_radius=float(raw.get("uncertainty_radius", 0.05)),
    )


def run_rayleigh_belnap_gate(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Rayleigh uncertainty-ball IQ observation(s) into lossless Belnap-Dunn 4-valued logic."""
    expected_quorum = int(payload.get("expected_quorum", 2))
    acceptance_radius = float(payload.get("acceptance_radius", 0.45))
    null_conflict_radius = float(payload.get("null_conflict_radius", 0.55))
    min_snr_db = float(payload.get("min_snr_db", 6.0))
    uncertainty_sigma = float(payload.get("uncertainty_sigma", 3.0))
    expected_symbol = payload.get("expected_symbol")

    qam_gate = QAMRefusalGate(
        expected_quorum=expected_quorum,
        acceptance_radius=acceptance_radius,
        null_conflict_radius=null_conflict_radius,
    )
    gate = RayleighBelnapGate(
        qam_gate=qam_gate,
        min_snr_db=min_snr_db,
        uncertainty_sigma=uncertainty_sigma,
    )

    if "observations" in payload:
        combinator = str(payload.get("combinator", "oplus"))
        obs_list = [_obs_from_dict(item, idx) for idx, item in enumerate(payload["observations"])]
        fused = gate.fuse_observations(
            obs_list,
            expected_symbol=expected_symbol,
            combinator=combinator,
        )
        ev = fused["fused_evidence"]
        return {
            "status": "admitted" if ev["admitted"] else "refused",
            "software_verified_only": True,
            "epistemic_status": ev["status"],
            "vlmath_status": ev["vlmath_status"],
            "kleene3": ev["kleene3"],
            "conflict": ev["conflict"],
            "admitted": ev["admitted"],
            "refusal_reason": ev["refusal_reason"],
            "combinator": combinator,
            "observation_count": len(obs_list),
            "verdict_digest": fused["verdicts"][0]["verdict_digest"],
            "fused": fused,
        }

    obs = _obs_from_dict(payload["observation"], 0)
    verdict = gate.evaluate(obs, expected_symbol=expected_symbol)
    ev_dict = verdict.evidence.to_dict()

    guarded_result: dict[str, Any] | None = None
    if "guarded_triplet_program" in payload and payload["guarded_triplet_program"] is not None:
        spec = payload["guarded_triplet_program"]
        prog = TwoITripletCompiler.compile(int(spec["num_registers"]), list(spec["gates"]))
        executor = GuardedReversibleTripletExecutor(gate=gate, program=prog)
        step = executor.execute_guarded(
            obs,
            list(spec["initial_state"]),
            expected_symbol=expected_symbol,
            input_bits=list(spec.get("input_bits", [])),
        )
        guarded_result = step.to_dict()

    out: dict[str, Any] = {
        "status": "admitted" if verdict.admitted else "refused",
        "software_verified_only": True,
        "epistemic_status": ev_dict["status"],
        "vlmath_status": ev_dict["vlmath_status"],
        "kleene3": ev_dict["kleene3"],
        "conflict": ev_dict["conflict"],
        "admitted": verdict.admitted,
        "refusal_reason": ev_dict["refusal_reason"],
        "decoded_symbol": verdict.decoded_symbol,
        "snr_db": None if verdict.snr_db is None else round(verdict.snr_db, 6),
        "reason": verdict.reason,
        "verdict_digest": verdict.verdict_digest,
    }
    if guarded_result is not None:
        out["guarded_execution"] = guarded_result
    return out


def _cli() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: python -m rcpu.capability_entrypoints <capability_id>\n")
        return 2
    cap_id = sys.argv[1]
    payload = json.loads(sys.stdin.read())
    if cap_id == "rcpu.reversible-triplet-compiler":
        res = run_reversible_triplet_compiler(payload)
    elif cap_id == "rcpu.rayleigh-belnap-gate":
        res = run_rayleigh_belnap_gate(payload)
    else:
        sys.stderr.write(f"unknown capability id: {cap_id}\n")
        return 3
    sys.stdout.write(json.dumps(res, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
