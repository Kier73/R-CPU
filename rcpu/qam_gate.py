"""QPSK superposition decoder with exact-count quorum and refusal guard bands.

The gate uses source labels supplied by the observation envelope. It does not
authenticate those labels; physical identity and trust admission belong to a
separate receiver-owned authority system.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .address_space import PhysicalObservation, sha256_digest

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
QPSK_SYMBOLS: dict[str, complex] = {
    "Q0": complex(+_INV_SQRT2, +_INV_SQRT2),
    "Q1": complex(-_INV_SQRT2, +_INV_SQRT2),
    "Q2": complex(-_INV_SQRT2, -_INV_SQRT2),
    "Q3": complex(+_INV_SQRT2, -_INV_SQRT2),
}


class DecisionStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    CONFLICT = "CONFLICT"
    INSUFFICIENT_QUORUM = "INSUFFICIENT_QUORUM"


@dataclass(frozen=True, slots=True)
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
                None if self.distance_to_target is None else round(self.distance_to_target, 12)
            ),
            "reason": self.reason,
            "observation_digest": self.observation_digest,
            "policy_digest": self.policy_digest,
        }

    def digest(self) -> str:
        return sha256_digest(self.to_dict())


class QAMRefusalGate:
    """Evaluate observations against non-overlapping quorum-scaled QPSK disks."""

    def __init__(
        self,
        *,
        expected_quorum: int = 2,
        base_constellation: Mapping[str, complex] = QPSK_SYMBOLS,
        acceptance_radius: float = 0.45,
        null_conflict_radius: float = 0.55,
    ) -> None:
        if type(expected_quorum) is not int or expected_quorum < 1:
            raise ValueError("expected_quorum must be a positive integer")
        acceptance_radius = float(acceptance_radius)
        null_conflict_radius = float(null_conflict_radius)
        if not math.isfinite(acceptance_radius) or acceptance_radius <= 0.0:
            raise ValueError("acceptance_radius must be finite and positive")
        if not math.isfinite(null_conflict_radius) or null_conflict_radius < 0.0:
            raise ValueError("null_conflict_radius must be finite and non-negative")
        if not isinstance(base_constellation, Mapping) or not base_constellation:
            raise ValueError("base_constellation must be a non-empty mapping")

        normalized: dict[str, complex] = {}
        for label, point in base_constellation.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError("constellation labels must be non-empty strings")
            z = complex(point)
            if not (math.isfinite(z.real) and math.isfinite(z.imag)) or abs(z) == 0.0:
                raise ValueError(f"constellation point {label!r} must be finite and non-zero")
            normalized[label] = z

        targets = {label: point * expected_quorum for label, point in normalized.items()}
        points = list(targets.values())
        min_separation = min(
            (
                abs(points[i] - points[j])
                for i in range(len(points))
                for j in range(i + 1, len(points))
            ),
            default=math.inf,
        )
        if acceptance_radius * 2.0 >= min_separation:
            raise ValueError("acceptance disks must be disjoint")
        if min(abs(point) for point in points) <= null_conflict_radius + acceptance_radius:
            raise ValueError("null conflict disk must not intersect an acceptance disk")

        self.expected_quorum = expected_quorum
        self.base_constellation = normalized
        self.acceptance_radius = acceptance_radius
        self.null_conflict_radius = null_conflict_radius
        self.target_constellation = targets
        self.policy_digest = sha256_digest(
            {
                "expected_quorum": expected_quorum,
                "acceptance_radius": acceptance_radius,
                "null_conflict_radius": null_conflict_radius,
                "targets": {
                    label: [round(value.real, 12), round(value.imag, 12)]
                    for label, value in sorted(targets.items())
                },
                "quorum_semantics": "exact_distinct_source_count",
                "acceptance_boundary": "strict_open_disk",
                "uncertainty_semantics": "closed_euclidean_ball_containment",
            }
        )

    def _decision(
        self,
        obs: PhysicalObservation,
        status: DecisionStatus,
        reason: str,
        distance: float | None = None,
        symbol: str | None = None,
    ) -> GateDecision:
        return GateDecision(
            domain=obs.domain,
            symbol_tick=obs.symbol_tick,
            status=status,
            decoded_symbol=symbol,
            distance_to_target=distance,
            reason=reason,
            observation_digest=obs.digest(),
            policy_digest=self.policy_digest,
        )

    def evaluate(self, obs: PhysicalObservation) -> GateDecision:
        distinct_count = len(obs.distinct_sources)
        if distinct_count < self.expected_quorum:
            return self._decision(
                obs,
                DecisionStatus.INSUFFICIENT_QUORUM,
                f"observed {distinct_count} distinct source labels; requires exactly {self.expected_quorum}",
            )
        if distinct_count > self.expected_quorum:
            return self._decision(
                obs,
                DecisionStatus.CONFLICT,
                f"observed {distinct_count} distinct source labels; policy expects exactly {self.expected_quorum}",
            )

        sample = obs.complex_sample
        sample_magnitude = abs(sample)
        uncertainty = obs.uncertainty_radius
        if sample_magnitude + uncertainty <= self.null_conflict_radius:
            return self._decision(
                obs,
                DecisionStatus.CONFLICT,
                "destructive_interference_null_zone",
                distance=sample_magnitude,
            )
        if sample_magnitude - uncertainty <= self.null_conflict_radius:
            return self._decision(
                obs,
                DecisionStatus.CONFLICT,
                "uncertainty_intersects_null_zone",
                distance=sample_magnitude,
            )

        nearest_label: str | None = None
        nearest_distance = math.inf
        for label, target in self.target_constellation.items():
            distance = abs(sample - target)
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_label = label

        if nearest_label is not None and nearest_distance + uncertainty < self.acceptance_radius:
            return self._decision(
                obs,
                DecisionStatus.AUTHORIZED,
                "constructive_superposition_authorized",
                distance=nearest_distance,
                symbol=nearest_label,
            )

        reason = (
            "uncertainty_crosses_acceptance_boundary"
            if nearest_distance < self.acceptance_radius
            else "guard_band_off_lattice_refusal"
        )
        return self._decision(
            obs,
            DecisionStatus.CONFLICT,
            reason,
            distance=nearest_distance,
        )
