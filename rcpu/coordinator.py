"""In-memory evidence-gated coordinator.

Durable effects, receiver authorization, authenticated identities and quorum
certificates belong to the existing Virtual Layer / E-CPU authority services.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from .address_space import PhysicalObservation, sha256_digest
from .qam_gate import DecisionStatus, GateDecision, QAMRefusalGate


class RollbackRejectedError(RuntimeError):
    """Raised when a transition attempts to build on a stale predecessor."""


class ReplayRejectedError(RuntimeError):
    """Raised when one observation digest is reused for a different operation."""


@dataclass(frozen=True, slots=True)
class LineageRecord:
    generation: int
    predecessor_digest: str
    state_digest: str
    decision_digest: str
    observation_digest: str
    symbol_tick: int
    decoded_symbol: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "predecessor_digest": self.predecessor_digest,
            "state_digest": self.state_digest,
            "decision_digest": self.decision_digest,
            "observation_digest": self.observation_digest,
            "symbol_tick": self.symbol_tick,
            "decoded_symbol": self.decoded_symbol,
        }


@dataclass(frozen=True, slots=True)
class CommitReceipt:
    stage: str
    lineage: LineageRecord
    registers: dict[str, str]


@dataclass(frozen=True, slots=True)
class RefusalReceipt:
    stage: str
    decision: GateDecision
    pinned_generation: int
    pinned_state_digest: str


class RCPUCoordinator:
    """Separate returned physical evidence from accepted VM register state."""

    GENESIS_DIGEST = "GENESIS-RCPU-V0.2"

    def __init__(self, gate: QAMRefusalGate) -> None:
        self.gate = gate
        self._registers: dict[str, str] = {}
        self._generation = 0
        self._high_water_digest = self.GENESIS_DIGEST
        self._history: list[LineageRecord] = []
        self._refusals: list[RefusalReceipt] = []
        self._processed: dict[str, tuple[str, CommitReceipt | RefusalReceipt]] = {}
        self._lock = threading.RLock()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def high_water_digest(self) -> str:
        with self._lock:
            return self._high_water_digest

    @property
    def registers(self) -> dict[str, str]:
        with self._lock:
            return dict(self._registers)

    @property
    def history(self) -> tuple[LineageRecord, ...]:
        with self._lock:
            return tuple(self._history)

    @property
    def refusals(self) -> tuple[RefusalReceipt, ...]:
        with self._lock:
            return tuple(self._refusals)

    def process_observation(
        self,
        obs: PhysicalObservation,
        *,
        target_register: str,
        expected_predecessor: str | None = None,
        expected_generation: int | None = None,
    ) -> CommitReceipt | RefusalReceipt:
        """Evaluate evidence and commit at most once per digest in this process.

        Replay suppression is process-local. A restart loses this cache; durable
        replay protection requires the receiver-owned effect ledger.
        """
        if not isinstance(target_register, str) or not target_register.strip():
            raise ValueError("target_register must be non-empty")
        if expected_generation is not None and (
            type(expected_generation) is not int or expected_generation < 0
        ):
            raise ValueError("expected_generation must be a non-negative integer")

        with self._lock:
            observation_digest = obs.digest()
            prior = self._processed.get(observation_digest)
            if prior is not None:
                prior_target, prior_receipt = prior
                if prior_target != target_register:
                    raise ReplayRejectedError(
                        "observation digest was already processed for a different register"
                    )
                return prior_receipt

            if expected_predecessor is not None and expected_predecessor != self._high_water_digest:
                raise RollbackRejectedError(
                    f"stale predecessor: current={self._high_water_digest}, supplied={expected_predecessor}"
                )
            if expected_generation is not None and expected_generation != self._generation:
                raise RollbackRejectedError(
                    f"stale generation: current={self._generation}, supplied={expected_generation}"
                )

            decision = self.gate.evaluate(obs)
            if decision.status != DecisionStatus.AUTHORIZED or decision.decoded_symbol is None:
                refusal = RefusalReceipt(
                    stage="evidence_refused",
                    decision=decision,
                    pinned_generation=self._generation,
                    pinned_state_digest=self._high_water_digest,
                )
                self._refusals.append(refusal)
                self._processed[observation_digest] = (target_register, refusal)
                return refusal

            next_registers = dict(self._registers)
            next_registers[target_register] = decision.decoded_symbol
            next_generation = self._generation + 1
            next_state_digest = sha256_digest(
                {
                    "generation": next_generation,
                    "predecessor_digest": self._high_water_digest,
                    "registers": next_registers,
                    "decision_digest": decision.digest(),
                }
            )
            record = LineageRecord(
                generation=next_generation,
                predecessor_digest=self._high_water_digest,
                state_digest=next_state_digest,
                decision_digest=decision.digest(),
                observation_digest=observation_digest,
                symbol_tick=obs.symbol_tick,
                decoded_symbol=decision.decoded_symbol,
            )
            self._registers = next_registers
            self._generation = next_generation
            self._high_water_digest = next_state_digest
            self._history.append(record)
            receipt = CommitReceipt(
                stage="applied",
                lineage=record,
                registers=dict(self._registers),
            )
            self._processed[observation_digest] = (target_register, receipt)
            return receipt
