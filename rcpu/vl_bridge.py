"""Tier 4 integration bridge from R-CPU observations to Virtual Layer & E-CPU authority.

This module wires R-CPU's physical-signal evidence path into the existing
receiver-owned authority contracts without vendoring them or adding mandatory
runtime dependencies to the core ``rcpu`` package:

1. Signal gate (``QAMRefusalGate``): checks physical signal quorum and strict
   open-disk / closed-uncertainty-ball containment.
2. Signal8 projection (``rcpu.signal8`` + optional ``vl.signal.Signal8Backend``):
   preserves measured phase without snapping and verifies no Voronoi sector
   ambiguity before state admission.
3. Receiver hypervisor (``vl.authority.ReceiverHypervisor``): enforces
   epistemic status (``CERTIFIED_GROUND``), admitted ground fingerprint, and
   receiver Pareto cost ceilings.
4. Durable write-ahead effect ledger (``vl.authority.EffectLedger``), optional
   RFC 8032 Ed25519 authority quorum (``vl.authority.Ed25519QuorumCluster``),
   and monotonic CAS register (``vl.authority.CasQuantumRegister``).
5. Optional E-CPU observation projection (``mailcpu.observation.PhaseObservation``).

Signal quorum (source labels on the physical medium) and authority quorum
(cryptographically authenticated signers certifying state transitions) remain
explicitly distinct.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Type

from .address_space import PhysicalObservation, _freeze_json, sha256_digest
from .coordinator import ReplayRejectedError
from .qam_gate import DecisionStatus, GateDecision, QAMRefusalGate
from .signal8 import (
    Signal8Components,
    qpsk_symbol_to_signal8_coordinate,
    signal8_components,
)

QPSK_TO_QUADRANT: dict[str, int] = {"Q0": 0, "Q1": 1, "Q2": 2, "Q3": 3}


@dataclass(frozen=True, slots=True)
class Tier4CommitReceipt:
    """Receipt returned when R-CPU evidence is admitted by Virtual Layer authority."""

    stage: str
    operation_id: str
    executed_now: bool
    target_register: str
    decoded_symbol: str
    signal8_coordinate: int
    epoch: int
    predecessor_state_digest: str
    state_digest: str
    decision: GateDecision
    signal8: Signal8Components
    hypervisor_verdict_digest: str
    quorum_certificate_digest: str | None = None
    quorum_certificate: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "operation_id": self.operation_id,
            "executed_now": self.executed_now,
            "target_register": self.target_register,
            "decoded_symbol": self.decoded_symbol,
            "signal8_coordinate": self.signal8_coordinate,
            "epoch": self.epoch,
            "predecessor_state_digest": self.predecessor_state_digest,
            "state_digest": self.state_digest,
            "decision": self.decision.to_dict(),
            "hypervisor_verdict_digest": self.hypervisor_verdict_digest,
            "quorum_certificate_digest": self.quorum_certificate_digest,
        }


@dataclass(frozen=True, slots=True)
class Tier4RefusalReceipt:
    """Receipt returned when signal gate, Signal8 decode, or hypervisor refuses."""

    stage: str
    reason: str
    decision: GateDecision
    pinned_epoch: int
    pinned_state_digest: str
    signal8: Signal8Components | None = None
    hypervisor_verdict_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "reason": self.reason,
            "decision": self.decision.to_dict(),
            "pinned_epoch": self.pinned_epoch,
            "pinned_state_digest": self.pinned_state_digest,
            "hypervisor_verdict_digest": self.hypervisor_verdict_digest,
        }


class VirtualLayerAuthorityBridge:
    """Evidence-gated Tier 4 adapter into Virtual Layer receiver-owned authority."""

    def __init__(
        self,
        *,
        gate: QAMRefusalGate,
        hypervisor: Any,
        effect_ledger: Any,
        cas_register: Any,
        ground_fingerprint: str,
        lineage_id: str = "rcpu.tier4.v1",
        quorum: Any | None = None,
        signal_phasor_type: Type[Any] | None = None,
        signal_backend: Any | None = None,
        observer: int = 1,
    ) -> None:
        if not isinstance(gate, QAMRefusalGate):
            raise TypeError("gate must be a QAMRefusalGate")
        if not isinstance(ground_fingerprint, str) or not ground_fingerprint.strip():
            raise ValueError("ground_fingerprint must be a non-empty string")
        if not isinstance(lineage_id, str) or not lineage_id.strip():
            raise ValueError("lineage_id must be a non-empty string")
        if type(observer) is not int or observer not in (1, 3, 5, 7):
            raise ValueError("observer must be one of 1, 3, 5, 7")

        self.gate = gate
        self.hypervisor = hypervisor
        self.effect_ledger = effect_ledger
        self.cas_register = cas_register
        self.ground_fingerprint = ground_fingerprint
        self.lineage_id = lineage_id
        self.quorum = quorum
        self.signal_phasor_type = signal_phasor_type
        self.signal_backend = signal_backend
        self.observer = observer
        self._registers: dict[str, str] = {}
        self._lock = threading.RLock()
        self._local_committed_ops: set[str] = set()

    @property
    def registers(self) -> dict[str, str]:
        with self._lock:
            return dict(self._registers)

    def _pinned_cas_state(self) -> tuple[int, str]:
        with self._lock:
            return self.cas_register.epoch, self.cas_register.state_digest

    def _refusal(
        self,
        *,
        stage: str,
        reason: str,
        decision: GateDecision,
        signal8: Signal8Components | None = None,
        hypervisor_verdict_digest: str | None = None,
    ) -> Tier4RefusalReceipt:
        pinned_epoch, pinned_state_digest = self._pinned_cas_state()
        return Tier4RefusalReceipt(
            stage=stage,
            reason=reason,
            decision=decision,
            pinned_epoch=pinned_epoch,
            pinned_state_digest=pinned_state_digest,
            signal8=signal8,
            hypervisor_verdict_digest=hypervisor_verdict_digest,
        )

    def admit_observation(
        self,
        obs: PhysicalObservation,
        *,
        target_register: str,
        epistemic_status: Any,
        cost: Any,
        phase_error_bound: float | None = None,
        ambiguous_margin: bool = False,
        expected_epoch: int | None = None,
        expected_predecessor_digest: str | None = None,
        proposer_id: str | None = None,
        participating_voters: Sequence[str] | None = None,
        quorum_term: int = 1,
    ) -> Tier4CommitReceipt | Tier4RefusalReceipt:
        """Run full Tier 4 admission: QAM gate -> Signal8 -> Hypervisor -> WAL + Quorum + CAS."""
        if not isinstance(target_register, str) or not target_register.strip():
            raise ValueError("target_register must be non-empty")

        # 1. Physical signal gate (signal quorum + open disk + closed uncertainty ball).
        decision = self.gate.evaluate(obs)
        if decision.status != DecisionStatus.AUTHORIZED or decision.decoded_symbol is None:
            return self._refusal(
                stage="signal_gate_refused",
                reason=decision.reason,
                decision=decision,
            )

        decoded_symbol = decision.decoded_symbol
        base_coord = qpsk_symbol_to_signal8_coordinate(decoded_symbol)
        # In (Z/8Z)* = {1, 3, 5, 7}, every observer u is self-inverse (u^2 == 1 mod 8).
        expected_coord = (self.observer * base_coord) % 8

        # 2. Signal8 representation & optional Virtual Layer Signal8Backend Voronoi check.
        try:
            components = signal8_components(
                obs,
                phase_error_bound=phase_error_bound,
                observer=self.observer,
            )
        except ValueError as exc:
            return self._refusal(
                stage="signal8_refused",
                reason=str(exc),
                decision=decision,
            )

        if self.signal_phasor_type is not None and self.signal_backend is not None:
            phasor_value = components.to_virtual_layer_value(self.signal_phasor_type)
            try:
                observed_coord = self.signal_backend.observe_symbol(phasor_value)
            except Exception as exc:
                return self._refusal(
                    stage="signal8_refused",
                    reason=f"signal8_ambiguous: {exc}",
                    decision=decision,
                    signal8=components,
                )
            if observed_coord != expected_coord:
                return self._refusal(
                    stage="signal8_refused",
                    reason=(
                        f"signal8_coordinate_mismatch: observed={observed_coord}, "
                        f"expected={expected_coord}"
                    ),
                    decision=decision,
                    signal8=components,
                )

        # 3. Receiver-owned authority check via Virtual Layer ReceiverHypervisor.
        obs_digest = obs.digest()
        proposal_id = f"{self.lineage_id}:{target_register}:{obs.domain}:{obs.symbol_tick}:{obs_digest[:16]}"
        verdict = self.hypervisor.evaluate(
            proposal_id=proposal_id,
            ground_fingerprint=self.ground_fingerprint,
            epistemic_status=epistemic_status,
            cost=cost,
            ambiguous_margin=ambiguous_margin,
        )
        if verdict.decision != "ALLOW":
            return self._refusal(
                stage="hypervisor_refused",
                reason=f"{verdict.decision}: {verdict.reason}",
                decision=decision,
                signal8=components,
                hypervisor_verdict_digest=verdict.receipt_digest,
            )

        # 4. Durable WAL idempotent execution + optional Ed25519 authority quorum + CAS advance.
        op_id = sha256_digest(
            {
                "schema": "rcpu.tier4-op.v1",
                "lineage_id": self.lineage_id,
                "observation_digest": obs_digest,
            }
        )
        intent_payload = {
            "target_register": target_register,
            "decoded_symbol": decoded_symbol,
            "signal8_coordinate": expected_coord,
            "observer": self.observer,
            "decision_digest": decision.digest(),
            "observation_digest": obs_digest,
            "ground_fingerprint": self.ground_fingerprint,
            "hypervisor_verdict_digest": verdict.receipt_digest,
        }

        with self._lock:
            is_committed_fn = getattr(self.effect_ledger, "is_committed", None)
            if callable(is_committed_fn):
                already_committed = bool(is_committed_fn(op_id))
            else:
                already_committed = op_id in self._local_committed_ops

            if not already_committed:
                live_epoch = self.cas_register.epoch
                live_digest = self.cas_register.state_digest
                if (
                    expected_epoch is not None and expected_epoch != live_epoch
                ) or (
                    expected_predecessor_digest is not None
                    and expected_predecessor_digest != live_digest
                ):
                    self.cas_register.cas_advance(
                        expected_epoch=live_epoch if expected_epoch is None else expected_epoch,
                        expected_state_digest=(
                            live_digest
                            if expected_predecessor_digest is None
                            else expected_predecessor_digest
                        ),
                        new_state_digest=live_digest,
                    )

                # Pre-validate quorum proposer / voter membership before persisting a WAL INTENT.
                if self.quorum is not None:
                    public_keys = getattr(self.quorum, "public_keys", None)
                    member_ids = getattr(self.quorum, "member_ids", None)
                    quorum_size = getattr(self.quorum, "quorum_size", None)
                    if (
                        isinstance(public_keys, Mapping)
                        and member_ids is not None
                        and isinstance(quorum_size, int)
                    ):
                        proposer = proposer_id if proposer_id is not None else member_ids[0]
                        voters = list(
                            member_ids[:quorum_size]
                            if participating_voters is None
                            else participating_voters
                        )
                        invalid_quorum_args = (
                            proposer not in public_keys
                            or len(set(voters)) != len(voters)
                            or any(v not in public_keys for v in voters)
                            or len(voters) < quorum_size
                        )
                        if invalid_quorum_args:
                            # Delegate to certify_slot before WAL write so its native refusal
                            # exception (e.g. AuthorityRefusedError) is raised with zero side effects.
                            self.quorum.certify_slot(
                                slot=live_epoch + 1,
                                term=quorum_term,
                                proposer_id=proposer,
                                operation_id=op_id,
                                predecessor_manifest_digest=live_digest,
                                state_manifest_digest=live_digest,
                                participating_voters=participating_voters,
                            )

            def _commit_effect() -> dict[str, Any]:
                live_epoch = self.cas_register.epoch
                live_digest = self.cas_register.state_digest
                exp_epoch = live_epoch if expected_epoch is None else expected_epoch
                exp_digest = (
                    live_digest
                    if expected_predecessor_digest is None
                    else expected_predecessor_digest
                )
                if exp_epoch != live_epoch or exp_digest != live_digest:
                    # Delegate directly to CAS so its native AuthorityRefusedError is raised.
                    self.cas_register.cas_advance(
                        expected_epoch=exp_epoch,
                        expected_state_digest=exp_digest,
                        new_state_digest=live_digest,
                    )

                next_registers = dict(self._registers)
                next_registers[target_register] = decoded_symbol
                new_state_digest = sha256_digest(
                    {
                        "schema": "rcpu.tier4-state.v1",
                        "lineage_id": self.lineage_id,
                        "epoch": live_epoch + 1,
                        "predecessor_state_digest": live_digest,
                        "registers": next_registers,
                        "decision_digest": decision.digest(),
                        "observation_digest": obs_digest,
                        "hypervisor_verdict_digest": verdict.receipt_digest,
                    }
                )

                cert: dict[str, Any] | None = None
                cert_digest: str | None = None
                if self.quorum is not None:
                    proposer = proposer_id if proposer_id is not None else self.quorum.member_ids[0]
                    cert = self.quorum.certify_slot(
                        slot=live_epoch + 1,
                        term=quorum_term,
                        proposer_id=proposer,
                        operation_id=op_id,
                        predecessor_manifest_digest=live_digest,
                        state_manifest_digest=new_state_digest,
                        participating_voters=participating_voters,
                    )
                    cert_digest = str(cert["certificate_digest"])

                new_epoch = self.cas_register.cas_advance(
                    expected_epoch=exp_epoch,
                    expected_state_digest=exp_digest,
                    new_state_digest=new_state_digest,
                )
                self._registers = next_registers
                return {
                    "epoch": new_epoch,
                    "predecessor_state_digest": live_digest,
                    "state_digest": new_state_digest,
                    "target_register": target_register,
                    "decoded_symbol": decoded_symbol,
                    "signal8_coordinate": expected_coord,
                    "quorum_certificate_digest": cert_digest,
                    "quorum_certificate": cert,
                }

            committed, executed_now = self.effect_ledger.execute_idempotent(
                op_id,
                intent_payload,
                _commit_effect,
            )
            self._local_committed_ops.add(op_id)
            if not executed_now:
                if not isinstance(committed, Mapping):
                    raise ReplayRejectedError(
                        f"replayed operation {op_id[:16]} returned non-mapping commit record"
                    )
                committed_register = committed.get("target_register")
                if not isinstance(committed_register, str) or committed_register != target_register:
                    raise ReplayRejectedError(
                        f"replayed operation {op_id[:16]} was committed for register "
                        f"{committed_register!r}, not {target_register!r}"
                    )
                committed_symbol = committed.get("decoded_symbol")
                if not isinstance(committed_symbol, str) or committed_symbol != decoded_symbol:
                    raise ReplayRejectedError(
                        f"replayed operation {op_id[:16]} was committed with symbol "
                        f"{committed_symbol!r}, not {decoded_symbol!r}"
                    )
                committed_coord = committed.get("signal8_coordinate")
                if type(committed_coord) is not int or committed_coord != expected_coord:
                    raise ReplayRejectedError(
                        f"replayed operation {op_id[:16]} was committed with signal8_coordinate "
                        f"{committed_coord!r}, not {expected_coord!r}"
                    )
                self._registers[committed_register] = committed_symbol

            raw_cert = committed.get("quorum_certificate")
            frozen_cert = (
                None if raw_cert is None else _freeze_json(copy.deepcopy(raw_cert))
            )

        return Tier4CommitReceipt(
            stage="committed" if executed_now else "replayed_idempotent",
            operation_id=op_id,
            executed_now=executed_now,
            target_register=str(committed["target_register"]),
            decoded_symbol=str(committed["decoded_symbol"]),
            signal8_coordinate=int(committed["signal8_coordinate"]),
            epoch=int(committed["epoch"]),
            predecessor_state_digest=str(committed["predecessor_state_digest"]),
            state_digest=str(committed["state_digest"]),
            decision=decision,
            signal8=components,
            hypervisor_verdict_digest=verdict.receipt_digest,
            quorum_certificate_digest=committed.get("quorum_certificate_digest"),
            quorum_certificate=frozen_cert,
        )


def to_ecpu_phase_observation(
    obs: PhysicalObservation,
    decision: GateDecision,
    phase_observation_type: Type[Any],
    *,
    source: str | None = None,
) -> Any:
    """Project an AUTHORIZED R-CPU QPSK decision into E-CPU's PhaseObservation."""
    if decision.status != DecisionStatus.AUTHORIZED or decision.decoded_symbol is None:
        raise ValueError("cannot project a refused R-CPU decision into an E-CPU PhaseObservation")
    if decision.observation_digest != obs.digest():
        raise ValueError("decision.observation_digest does not match supplied observation")
    try:
        quadrant = QPSK_TO_QUADRANT[decision.decoded_symbol]
    except KeyError as exc:
        raise ValueError(f"unsupported QPSK symbol for E-CPU quadrant: {decision.decoded_symbol!r}") from exc

    source_name = source if source is not None else obs.domain
    return phase_observation_type(
        source=source_name,
        logical_time=obs.symbol_tick,
        active_chronons=quadrant,
        sector_reads=1,
        trace_length=max(1, quadrant),
        phase_quadrant=quadrant,
        period_header=0,
        period_length=1,
        period_stride=0,
    )
