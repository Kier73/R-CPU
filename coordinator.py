"""Digital authority plane: E-CPU-style gated commit and recovery lineage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .address_space import PhysicalObservation, sha256_digest
from .qam_gate import DecisionStatus, GateDecision, QAMRefusalGate


class RollbackRejectedError(RuntimeError):
    """Raised when a commit attempts to build on a stale predecessor digest."""


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class CommitReceipt:
    stage: str
    lineage: LineageRecord
    registers: dict[str, str]


@dataclass(frozen=True)
class RefusalReceipt:
    stage: str
    decision: GateDecision
    pinned_generation: int
    pinned_state_digest: str


class RCPUCoordinator:
    """Separates physical wave observation from authorized VM state commits."""

    GENESIS_DIGEST = "GENESIS-RCPU-V0.1"

    def __init__(self, gate: QAMRefusalGate) -> None:
        self.gate = gate
        self._registers: dict[str, str] = {}
        self._generation: int = 0
        self._high_water_digest: str = self.GENESIS_DIGEST
        self._history: list[LineageRecord] = []
        self._refusals: list[RefusalReceipt] = []

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def high_water_digest(self) -> str:
        return self._high_water_digest

    @property
    def registers(self) -> dict[str, str]:
        return dict(self._registers)

    @property
    def history(self) -> tuple[LineageRecord, ...]:
        return tuple(self._history)

    @property
    def refusals(self) -> tuple[RefusalReceipt, ...]:
        return tuple(self._refusals)

    def process_observation(
        self,
        obs: PhysicalObservation,
        *,
        target_register: str,
        expected_predecessor: str | None = None,
    ) -> CommitReceipt | RefusalReceipt:
        """Evaluate a returned physical observation and commit only if AUTHORIZED."""
        if (
            expected_predecessor is not None
            and expected_predecessor != self._high_water_digest
        ):
            raise RollbackRejectedError(
                f"stale_predecessor_rollback_blocked: expected {self._high_water_digest}, "
                f"got {expected_predecessor}"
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
            observation_digest=obs.digest(),
            symbol_tick=obs.symbol_tick,
            decoded_symbol=decision.decoded_symbol,
        )
        self._registers = next_registers
        self._generation = next_generation
        self._high_water_digest = next_state_digest
        self._history.append(record)

        return CommitReceipt(
            stage="applied",
            lineage=record,
            registers=dict(self._registers),
        )
