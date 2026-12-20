"""Finite phase-conditioned transition evidence for discrete R-CPU states.

The model is deliberately finite-window and exact over integer phase bins and
state symbols. It reports ambiguity rather than forcing a prediction when one
address has multiple observed successors.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TransitionModel:
    modulus: int | None
    transitions: dict[tuple[int, ...], tuple[int, ...] | None]
    training_transitions: int
    phase_conditioned: bool

    def predict(self, *key: int) -> int | None:
        return self.transitions.get(tuple(key))


def _validate_samples(samples: Sequence[tuple[int, int]], modulus: int):
    if not isinstance(modulus, int) or isinstance(modulus, bool) or modulus < 2:
        raise ValueError("phase modulus must be an integer >= 2")
    if not isinstance(samples, (list, tuple)) or len(samples) < 2:
        raise ValueError("at least two (phase_bin, state) samples are required")
    normalized = []
    for phase, state in samples:
        if type(phase) is not int or not 0 <= phase < modulus:
            raise ValueError("phase bins must be integers in [0, modulus)")
        if type(state) is not int or state < 0:
            raise ValueError("state symbols must be non-negative integers")
        normalized.append((phase, state))
    return tuple(normalized)


def fit_phase_conditioned_transitions(
    samples: Sequence[tuple[int, int]], modulus: int, *, training_count: int | None = None,
) -> TransitionModel:
    """Fit a deterministic lookup from (phase bin, state) to next state.

    Repeated keys with conflicting successors become explicitly ambiguous.
    training_count counts observations, so only transitions fully contained in
    that prefix are admitted.
    """
    values = _validate_samples(samples, modulus)
    count = len(values) if training_count is None else training_count
    if type(count) is not int or not 2 <= count <= len(values):
        raise ValueError("training_count must be between 2 and sample count")
    outcomes: dict[tuple[int, ...], set[int]] = defaultdict(set)
    for index in range(count - 1):
        phase, state = values[index]
        outcomes[(phase, state)].add(values[index + 1][1])
    transitions = {
        key: next(iter(successors)) if len(successors) == 1 else None
        for key, successors in outcomes.items()
    }
    return TransitionModel(modulus, transitions, count - 1, True)


def fit_state_only_transitions(
    samples: Sequence[tuple[int, int]], modulus: int, *, training_count: int | None = None,
) -> TransitionModel:
    """Baseline that deliberately ignores phase."""
    values = _validate_samples(samples, modulus)
    count = len(values) if training_count is None else training_count
    if type(count) is not int or not 2 <= count <= len(values):
        raise ValueError("training_count must be between 2 and sample count")
    outcomes: dict[tuple[int, ...], set[int]] = defaultdict(set)
    for index in range(count - 1):
        _, state = values[index]
        outcomes[(state,)].add(values[index + 1][1])
    transitions = {
        key: next(iter(successors)) if len(successors) == 1 else None
        for key, successors in outcomes.items()
    }
    return TransitionModel(None, transitions, count - 1, False)


def evaluate_held_out(
    model: TransitionModel, samples: Sequence[tuple[int, int]], *,
    start_index: int, modulus: int,
) -> dict:
    """Score only transitions after the training prefix."""
    values = _validate_samples(samples, modulus)
    if type(start_index) is not int or not 0 <= start_index < len(values) - 1:
        raise ValueError("start_index must identify a transition with a successor")
    resolved = correct = unresolved = 0
    for index in range(start_index, len(values) - 1):
        phase, state = values[index]
        prediction = model.predict(phase, state) if model.phase_conditioned else model.predict(state)
        if prediction is None:
            unresolved += 1
            continue
        resolved += 1
        correct += prediction == values[index + 1][1]
    return {
        "phase_conditioned": model.phase_conditioned,
        "held_out_transitions": len(values) - 1 - start_index,
        "resolved_transitions": resolved,
        "unresolved_transitions": unresolved,
        "correct_resolved_transitions": correct,
        "accuracy_on_resolved": correct / resolved if resolved else None,
        "scope": "held-out transitions in this finite synthetic or observed window only",
    }
