"""Rayleigh Uncertainty-Ball SNR Refusal Gate Coupled to Lossless 4-Valued Belnap-Dunn Logic.

Aligns R-CPU's physical-signal refusal geometry (`QAMRefusalGate`, `SimIQBus`) with
`VLMath.Core.OperationalLogic`, `VLMath.Core.OperationalLTS`, and
`Virtual-Ground-Interpreter` (`vgi.belnap`) without collapsing underdetermination
(`neither`) into contradiction (`conflict`).

Governing Equations:
  1. Belnap-Dunn 4-valued bilattice B_4 = {(supports, refutes) in {0,1}^2}:
       (0, 0) = neither  (absence / low SNR / insufficient quorum / single boundary straddle)
       (1, 0) = true     (certified open-disk containment with exact quorum & SNR >= SNR_min)
       (0, 1) = false    (clean off-lattice or wrong-symbol refutation outside null disk)
       (1, 1) = conflict (destructive null zone, over-quorum, multi-disk overlap, or opposing merge)
  2. Lossless injective projection Phi: B_4 -> K_3 x {0, 1}:
       Phi(neither)  = (unknown, False),   Phi(true)     = (true,  False),
       Phi(false)    = (false,   False),   Phi(conflict) = (unknown, True).
  3. Rayleigh closed uncertainty ball B(y, r) under 2D AWGN:
       r = k * sigma,   P(|n| <= r) = 1 - exp(-k^2 / 2),   SNR = |y|^2 / (2 * sigma^2).
  4. Guarded reversible execution law:
       step(ev, x) = Accept(U_P(x))  iff  ev == true  (supports & ~refutes),
       else Refuse(reason(ev)) with 0 register mutation (preserving exact reversibility).

Honest scope: This is a software-verified epistemic admission and reversible algebra
coupling. It does NOT claim physical hardware execution or authenticated RF emitters.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .address_space import PhysicalObservation, sha256_digest
from .qam_gate import DecisionStatus, GateDecision, QAMRefusalGate
from .triplet import TwoIElement
from .triplet_compiler import CompiledTwoITripletProgram


class Kleene3(str, Enum):
    """Three-valued Kleene logic aligned with `VLMath.Kleene3` and `vgi.belnap.Kleene3`."""

    FALSE = "false"
    UNKNOWN = "unknown"
    TRUE = "true"


class EpistemicStatus(str, Enum):
    """Canonical 4-valued Belnap-Dunn epistemic states."""

    NEITHER = "neither"
    TRUE = "true"
    FALSE = "false"
    CONFLICT = "conflict"

    @property
    def vlmath_status(self) -> str:
        return {
            EpistemicStatus.NEITHER: "neither",
            EpistemicStatus.TRUE: "supportOnly",
            EpistemicStatus.FALSE: "refutationOnly",
            EpistemicStatus.CONFLICT: "conflict",
        }[self]


class RefusalReason(str, Enum):
    """Distinct fail-closed refusal reasons (`VLMath.RefusalReason`)."""

    REFUTED = "refuted"
    NEITHER = "neither"
    CONFLICT = "conflict"


@dataclass(frozen=True, slots=True)
class BelnapEvidence:
    """Lossless 4-valued Belnap-Dunn bilattice element `(supports, refutes)`."""

    supports: bool
    refutes: bool

    def __post_init__(self) -> None:
        if type(self.supports) is not bool or type(self.refutes) is not bool:
            raise ValueError("supports and refutes must be strict bools")

    @property
    def status(self) -> EpistemicStatus:
        if self.supports and self.refutes:
            return EpistemicStatus.CONFLICT
        if self.supports:
            return EpistemicStatus.TRUE
        if self.refutes:
            return EpistemicStatus.FALSE
        return EpistemicStatus.NEITHER

    @property
    def vlmath_status(self) -> str:
        return self.status.vlmath_status

    @property
    def is_true(self) -> bool:
        return self.supports and not self.refutes

    @property
    def is_false(self) -> bool:
        return not self.supports and self.refutes

    @property
    def is_neither(self) -> bool:
        return not self.supports and not self.refutes

    @property
    def is_conflict(self) -> bool:
        return self.supports and self.refutes

    @property
    def admitted(self) -> bool:
        """Fail-closed Boolean admission (`VLMath.Evidence.legacyProjection`)."""
        return self.supports and not self.refutes

    def to_kleene3(self) -> Kleene3:
        if self.is_true:
            return Kleene3.TRUE
        if self.is_false:
            return Kleene3.FALSE
        return Kleene3.UNKNOWN

    def to_kleene3_with_conflict(self) -> tuple[Kleene3, bool]:
        """Lossless injective map Phi: B_4 -> K_3 x {0, 1}."""
        return self.to_kleene3(), self.is_conflict

    @classmethod
    def from_kleene3_with_conflict(cls, kleene3: Kleene3 | str, conflict: bool) -> BelnapEvidence:
        if type(conflict) is not bool:
            raise ValueError("conflict must be bool")
        k3 = kleene3 if isinstance(kleene3, Kleene3) else Kleene3(str(kleene3))
        if conflict:
            if k3 is not Kleene3.UNKNOWN:
                raise ValueError("inconsistent (Kleene3, conflict=True) pair")
            return BELNAP_CONFLICT
        if k3 is Kleene3.TRUE:
            return BELNAP_TRUE
        if k3 is Kleene3.FALSE:
            return BELNAP_FALSE
        return BELNAP_NEITHER

    def refusal_reason(self) -> RefusalReason | None:
        if self.is_true:
            return None
        if self.is_false:
            return RefusalReason.REFUTED
        if self.is_conflict:
            return RefusalReason.CONFLICT
        return RefusalReason.NEITHER

    # Truth-order (<=_t) operations
    def not_(self) -> BelnapEvidence:
        return BelnapEvidence(self.refutes, self.supports)

    def and_(self, other: BelnapEvidence) -> BelnapEvidence:
        return BelnapEvidence(self.supports and other.supports, self.refutes or other.refutes)

    def or_(self, other: BelnapEvidence) -> BelnapEvidence:
        return BelnapEvidence(self.supports or other.supports, self.refutes and other.refutes)

    # Information-order (<=_k) operations
    def oplus(self, other: BelnapEvidence) -> BelnapEvidence:
        return BelnapEvidence(self.supports or other.supports, self.refutes or other.refutes)

    def otimes(self, other: BelnapEvidence) -> BelnapEvidence:
        return BelnapEvidence(self.supports and other.supports, self.refutes and other.refutes)

    # Conflict-preserving guard operations (never silently clear CONFLICT via NEITHER)
    def guard_and(self, other: BelnapEvidence) -> BelnapEvidence:
        if self.is_conflict or other.is_conflict:
            return BELNAP_CONFLICT
        return self.and_(other)

    def guard_or(self, other: BelnapEvidence) -> BelnapEvidence:
        if self.is_conflict or other.is_conflict:
            return BELNAP_CONFLICT
        return self.or_(other)

    def to_dict(self) -> dict[str, Any]:
        k3, conflict = self.to_kleene3_with_conflict()
        reason = self.refusal_reason()
        return {
            "supports": self.supports,
            "refutes": self.refutes,
            "status": self.status.value,
            "vlmath_status": self.vlmath_status,
            "kleene3": k3.value,
            "conflict": conflict,
            "admitted": self.admitted,
            "refusal_reason": None if reason is None else reason.value,
        }


BELNAP_NEITHER = BelnapEvidence(False, False)
BELNAP_TRUE = BelnapEvidence(True, False)
BELNAP_FALSE = BelnapEvidence(False, True)
BELNAP_CONFLICT = BelnapEvidence(True, True)
BELNAP_VALUES: tuple[BelnapEvidence, ...] = (
    BELNAP_NEITHER,
    BELNAP_FALSE,
    BELNAP_TRUE,
    BELNAP_CONFLICT,
)


@dataclass(frozen=True, slots=True)
class RayleighBelnapVerdict:
    """Auditable 4-valued epistemic outcome from the Rayleigh uncertainty-ball SNR gate."""

    evidence: BelnapEvidence
    qam_decision: GateDecision
    decoded_symbol: str | None
    expected_symbol: str | None
    snr_db: float | None
    rayleigh_sigma: float
    uncertainty_radius: float
    rayleigh_coverage: float
    intersected_disks: tuple[str, ...]
    intersects_null_zone: bool
    reason: str
    verdict_digest: str

    @property
    def status(self) -> EpistemicStatus:
        return self.evidence.status

    @property
    def admitted(self) -> bool:
        return self.evidence.admitted

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence": self.evidence.to_dict(),
            "qam_status": self.qam_decision.status.value,
            "decoded_symbol": self.decoded_symbol,
            "expected_symbol": self.expected_symbol,
            "snr_db": None if self.snr_db is None else round(self.snr_db, 6),
            "rayleigh_sigma": round(self.rayleigh_sigma, 9),
            "uncertainty_radius": round(self.uncertainty_radius, 9),
            "rayleigh_coverage": round(self.rayleigh_coverage, 9),
            "intersected_disks": list(self.intersected_disks),
            "intersects_null_zone": self.intersects_null_zone,
            "reason": self.reason,
            "observation_digest": self.qam_decision.observation_digest,
            "policy_digest": self.qam_decision.policy_digest,
            "verdict_digest": self.verdict_digest,
        }


class RayleighBelnapGate:
    """Couples `QAMRefusalGate` + Rayleigh uncertainty-ball SNR floor to lossless Belnap-Dunn 4-valued logic."""

    def __init__(
        self,
        *,
        qam_gate: QAMRefusalGate | None = None,
        min_snr_db: float = 6.0,
        uncertainty_sigma: float = 3.0,
    ) -> None:
        self.qam_gate = qam_gate if qam_gate is not None else QAMRefusalGate()
        if not isinstance(self.qam_gate, QAMRefusalGate):
            raise TypeError("qam_gate must be a QAMRefusalGate")
        min_snr = float(min_snr_db)
        k_sig = float(uncertainty_sigma)
        if not math.isfinite(min_snr):
            raise ValueError("min_snr_db must be finite")
        if not math.isfinite(k_sig) or k_sig <= 0.0:
            raise ValueError("uncertainty_sigma must be finite and positive")
        self.min_snr_db = min_snr
        self.uncertainty_sigma = k_sig

    def _compute_snr_db(self, magnitude: float, uncertainty_radius: float) -> tuple[float | None, float, float]:
        if uncertainty_radius <= 0.0:
            # Zero declared noise radius: ideal noiseless model
            if magnitude > 0.0:
                return 120.0, 0.0, 1.0
            return -120.0, 0.0, 1.0
        sigma = uncertainty_radius / self.uncertainty_sigma
        coverage = 1.0 - math.exp(-0.5 * self.uncertainty_sigma * self.uncertainty_sigma)
        noise_power = 2.0 * sigma * sigma
        signal_power = magnitude * magnitude
        if signal_power <= 0.0:
            return -120.0, sigma, coverage
        snr_lin = signal_power / noise_power
        return 10.0 * math.log10(snr_lin), sigma, coverage

    def evaluate(
        self,
        obs: PhysicalObservation,
        *,
        expected_symbol: str | None = None,
    ) -> RayleighBelnapVerdict:
        """Classify one `PhysicalObservation` losslessly into `{true, false, neither, conflict}`."""
        if expected_symbol is not None and expected_symbol not in self.qam_gate.target_constellation:
            raise ValueError(f"unknown expected_symbol {expected_symbol!r}")

        qam_dec = self.qam_gate.evaluate(obs)
        sample = obs.complex_sample
        mag = abs(sample)
        r = obs.uncertainty_radius
        snr_db, sigma, coverage = self._compute_snr_db(mag, r)

        distinct_count = len(obs.distinct_sources)
        intersects_null = (mag - r) <= self.qam_gate.null_conflict_radius

        contained_disks: list[str] = []
        intersected_disks: list[str] = []
        for label, target in sorted(self.qam_gate.target_constellation.items()):
            dist = abs(sample - target)
            if dist + r < self.qam_gate.acceptance_radius:
                contained_disks.append(label)
            if dist - r < self.qam_gate.acceptance_radius:
                intersected_disks.append(label)

        # 1. Active contradictions -> CONFLICT (supports=True, refutes=True)
        if distinct_count > self.qam_gate.expected_quorum:
            ev = BELNAP_CONFLICT
            reason = f"over_quorum_collision:{distinct_count}>{self.qam_gate.expected_quorum}"
            decoded = None
        elif intersects_null:
            ev = BELNAP_CONFLICT
            reason = (
                "destructive_interference_null_zone"
                if (mag + r <= self.qam_gate.null_conflict_radius)
                else "rayleigh_ball_intersects_null_zone"
            )
            decoded = None
        elif len(intersected_disks) >= 2:
            ev = BELNAP_CONFLICT
            reason = f"rayleigh_ball_multi_disk_collision:{','.join(intersected_disks)}"
            decoded = None
        # 2. Underdetermination / missing evidence -> NEITHER (supports=False, refutes=False)
        elif distinct_count < self.qam_gate.expected_quorum:
            ev = BELNAP_NEITHER
            reason = f"insufficient_quorum:{distinct_count}<{self.qam_gate.expected_quorum}"
            decoded = None
        elif snr_db is not None and snr_db < self.min_snr_db:
            ev = BELNAP_NEITHER
            reason = f"below_rayleigh_snr_floor:{snr_db:.3f}dB<{self.min_snr_db:.3f}dB"
            decoded = None
        elif len(intersected_disks) == 1 and len(contained_disks) == 0:
            ev = BELNAP_NEITHER
            reason = f"rayleigh_ball_straddles_acceptance_boundary:{intersected_disks[0]}"
            decoded = None
        # 3. Strictly contained in a unique acceptance disk at sufficient SNR & exact quorum
        elif len(contained_disks) == 1 and qam_dec.status is DecisionStatus.AUTHORIZED:
            decoded = contained_disks[0]
            if expected_symbol is None or decoded == expected_symbol:
                ev = BELNAP_TRUE
                reason = f"certified_rayleigh_admission:{decoded}"
            else:
                ev = BELNAP_FALSE
                reason = f"symbol_refuted:decoded={decoded},expected={expected_symbol}"
        # 4. Clean off-lattice separation (outside null zone and strictly outside every disk at high SNR) -> FALSE
        else:
            ev = BELNAP_FALSE
            reason = "clean_off_lattice_refutation"
            decoded = None

        core = {
            "evidence": ev.to_dict(),
            "qam_status": qam_dec.status.value,
            "decoded_symbol": decoded,
            "expected_symbol": expected_symbol,
            "snr_db": None if snr_db is None else round(snr_db, 6),
            "rayleigh_sigma": round(sigma, 9),
            "uncertainty_radius": round(r, 9),
            "intersected_disks": intersected_disks,
            "intersects_null_zone": intersects_null,
            "reason": reason,
            "observation_digest": qam_dec.observation_digest,
            "policy_digest": qam_dec.policy_digest,
        }
        v_digest = sha256_digest(core)
        return RayleighBelnapVerdict(
            evidence=ev,
            qam_decision=qam_dec,
            decoded_symbol=decoded,
            expected_symbol=expected_symbol,
            snr_db=snr_db,
            rayleigh_sigma=sigma,
            uncertainty_radius=r,
            rayleigh_coverage=coverage,
            intersected_disks=tuple(intersected_disks),
            intersects_null_zone=intersects_null,
            reason=reason,
            verdict_digest=v_digest,
        )

    def fuse_observations(
        self,
        observations: Sequence[PhysicalObservation],
        *,
        expected_symbol: str | None = None,
        combinator: str = "oplus",
    ) -> dict[str, Any]:
        """Fuse multiple independent Rayleigh observations via Belnap-Dunn bilattice combinators."""
        if not observations:
            raise ValueError("observations must be non-empty")
        verdicts = [self.evaluate(obs, expected_symbol=expected_symbol) for obs in observations]
        if combinator == "oplus":
            acc = BELNAP_NEITHER
            for v in verdicts:
                acc = acc.oplus(v.evidence)
        elif combinator == "otimes":
            acc = BELNAP_CONFLICT
            for v in verdicts:
                acc = acc.otimes(v.evidence)
        elif combinator == "guard_and":
            acc = BELNAP_TRUE
            for v in verdicts:
                acc = acc.guard_and(v.evidence)
        elif combinator == "guard_or":
            acc = BELNAP_FALSE
            for v in verdicts:
                acc = acc.guard_or(v.evidence)
        else:
            raise ValueError(f"unsupported Belnap combinator: {combinator!r}")
        return {
            "combinator": combinator,
            "fused_evidence": acc.to_dict(),
            "verdicts": [v.to_dict() for v in verdicts],
        }


@dataclass(frozen=True, slots=True)
class GuardedTripletStepOutcome:
    """Outcome of coupling a Rayleigh-Belnap gate to a reversible 2I-Triplet program."""

    admitted: bool
    epistemic_status: EpistemicStatus
    refusal_reason: RefusalReason | None
    verdict: RayleighBelnapVerdict
    input_state: tuple[int, ...]
    output_state: tuple[int, ...]
    recovered_state: tuple[int, ...]
    exact_zero_loss_verified: bool
    program_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "epistemic_status": self.epistemic_status.value,
            "vlmath_status": self.epistemic_status.vlmath_status,
            "refusal_reason": None if self.refusal_reason is None else self.refusal_reason.value,
            "verdict": self.verdict.to_dict(),
            "input_state": list(self.input_state),
            "output_state": list(self.output_state),
            "recovered_state": list(self.recovered_state),
            "exact_zero_loss_verified": self.exact_zero_loss_verified,
            "program_digest": self.program_digest,
            "software_verified_only": True,
        }


class GuardedReversibleTripletExecutor:
    """Executes a compiled reversible 2I-Triplet program iff Rayleigh-Belnap evidence is `true`."""

    def __init__(
        self,
        *,
        gate: RayleighBelnapGate,
        program: CompiledTwoITripletProgram,
    ) -> None:
        self.gate = gate
        self.program = program

    def execute_guarded(
        self,
        obs: PhysicalObservation,
        state: Sequence[TwoIElement | int],
        *,
        expected_symbol: str | None = None,
        input_bits: Sequence[bool | int] = (),
    ) -> GuardedTripletStepOutcome:
        verdict = self.gate.evaluate(obs, expected_symbol=expected_symbol)
        init = tuple(
            q.index if isinstance(q, TwoIElement) else TwoIElement.from_index(q).index
            for q in state
        )
        if not verdict.admitted:
            # Fail closed: 0 state mutation, preserving exact reversibility & distinct refusal reason
            return GuardedTripletStepOutcome(
                admitted=False,
                epistemic_status=verdict.status,
                refusal_reason=verdict.evidence.refusal_reason(),
                verdict=verdict,
                input_state=init,
                output_state=init,
                recovered_state=init,
                exact_zero_loss_verified=True,
                program_digest=self.program.digest(),
            )

        fwd = self.program.run_forward(init, input_bits=input_bits)
        rec = self.program.run_inverse(fwd, input_bits=input_bits)
        fwd_idx = tuple(q.index for q in fwd)
        rec_idx = tuple(q.index for q in rec)
        return GuardedTripletStepOutcome(
            admitted=True,
            epistemic_status=verdict.status,
            refusal_reason=None,
            verdict=verdict,
            input_state=init,
            output_state=fwd_idx,
            recovered_state=rec_idx,
            exact_zero_loss_verified=(rec_idx == init),
            program_digest=self.program.digest(),
        )


__all__ = [
    "BELNAP_CONFLICT",
    "BELNAP_FALSE",
    "BELNAP_NEITHER",
    "BELNAP_TRUE",
    "BELNAP_VALUES",
    "BelnapEvidence",
    "EpistemicStatus",
    "GuardedReversibleTripletExecutor",
    "GuardedTripletStepOutcome",
    "Kleene3",
    "RayleighBelnapGate",
    "RayleighBelnapVerdict",
    "RefusalReason",
]
