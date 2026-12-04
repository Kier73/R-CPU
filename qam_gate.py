"""QAM superposition decoder with explicit E-CPU refusal guard bands.

Unlike standard telecom decoders that snap every received IQ point to the
nearest Voronoi constellation point, QAMRefusalGate only authorizes points
that land strictly inside a target constellation disk of radius
`acceptance_radius`. Destructive interference (near origin) or off-lattice
energy resolves explicitly to CONFLICT / evidence_refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .address_space import PhysicalObservation, sha256_digest

# Unit-energy QPSK / 4-QAM quadrant symbols (normalized to radius 1.0)
_INV_SQRT2 = 0.7071067811865475
QPSK_SYMBOLS: dict[str, complex] = {
    "Q0": complex(+_INV_SQRT2, +_INV_SQRT2),  # 45 deg
    "Q1": complex(-_INV_SQRT2, +_INV_SQRT2),  # 135 deg
    "Q2": complex(-_INV_SQRT2, -_INV_SQRT2),  # -135 deg
    "Q3": complex(+_INV_SQRT2, -_INV_SQRT2),  # -45 deg
}


class DecisionStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    CONFLICT = "CONFLICT"
    INSUFFICIENT_QUORUM = "INSUFFICIENT_QUORUM"


@dataclass(frozen=True)
class GateDecision:
    """Auditable outcome of evaluating one physical IQ observation."""

    domain: str
    symbol_tick: int
    status: DecisionStatus
    decoded_symbol: str | None
    distance_to_target: float | None
    reason: str
    observation_digest: str
    policy_digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "domain": self.domain,
            "symbol_tick": self.symbol_tick,
            "status": self.status.value,
            "decoded_symbol": self.decoded_symbol,
            "distance_to_target": (
                None if self.distance_to_target is None else round(self.distance_to_target, 9)
            ),
            "reason": self.reason,
            "observation_digest": self.observation_digest,
            "policy_digest": self.policy_digest,
        }

    def digest(self) -> str:
        return sha256_digest(self.to_dict())


class QAMRefusalGate:
    """Evaluates superposed IQ observations against quorum-scaled targets."""

    def __init__(
        self,
        *,
        expected_quorum: int = 2,
        base_constellation: Mapping[str, complex] = QPSK_SYMBOLS,
        acceptance_radius: float = 0.45,
        null_conflict_radius: float = 0.55,
    ) -> None:
        if expected_quorum < 1:
            raise ValueError("expected_quorum must be >= 1")
        if acceptance_radius <= 0.0:
            raise ValueError("acceptance_radius must be > 0")
        self.expected_quorum = expected_quorum
        self.base_constellation = dict(base_constellation)
        self.acceptance_radius = acceptance_radius
        self.null_conflict_radius = null_conflict_radius
        # Constructive superposition scales ideal target coordinates by quorum count
        self.target_constellation: dict[str, complex] = {
            label: point * expected_quorum
            for label, point in self.base_constellation.items()
        }
        self.policy_digest = sha256_digest(
            {
                "expected_quorum": self.expected_quorum,
                "acceptance_radius": self.acceptance_radius,
                "null_conflict_radius": self.null_conflict_radius,
                "targets": {
                    k: [round(v.real, 9), round(v.imag, 9)]
                    for k, v in sorted(self.target_constellation.items())
                },
            }
        )

    def evaluate(self, obs: PhysicalObservation) -> GateDecision:
        obs_digest = obs.digest()
        if len(obs.contributing_sources) < self.expected_quorum:
            return GateDecision(
                domain=obs.domain,
                symbol_tick=obs.symbol_tick,
                status=DecisionStatus.INSUFFICIENT_QUORUM,
                decoded_symbol=None,
                distance_to_target=None,
                reason=(
                    f"observed {len(obs.contributing_sources)} sources; "
                    f"strict quorum requires {self.expected_quorum}"
                ),
                observation_digest=obs_digest,
                policy_digest=self.policy_digest,
            )

        sample = obs.complex_sample
        if abs(sample) <= self.null_conflict_radius:
            return GateDecision(
                domain=obs.domain,
                symbol_tick=obs.symbol_tick,
                status=DecisionStatus.CONFLICT,
                decoded_symbol=None,
                distance_to_target=abs(sample),
                reason="destructive_interference_null_zone",
                observation_digest=obs_digest,
                policy_digest=self.policy_digest,
            )

        nearest_label: str | None = None
        nearest_dist = float("inf")
        for label, target in self.target_constellation.items():
            dist = abs(sample - target)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_label = label

        if nearest_label is not None and nearest_dist <= self.acceptance_radius:
            return GateDecision(
                domain=obs.domain,
                symbol_tick=obs.symbol_tick,
                status=DecisionStatus.AUTHORIZED,
                decoded_symbol=nearest_label,
                distance_to_target=nearest_dist,
                reason="constructive_superposition_authorized",
                observation_digest=obs_digest,
                policy_digest=self.policy_digest,
            )

        return GateDecision(
            domain=obs.domain,
            symbol_tick=obs.symbol_tick,
            status=DecisionStatus.CONFLICT,
            decoded_symbol=None,
            distance_to_target=nearest_dist,
            reason="guard_band_off_lattice_refusal",
            observation_digest=obs_digest,
            policy_digest=self.policy_digest,
        )
