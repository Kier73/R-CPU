# Structural evidence for phase-conditioned transitions

Date: 2026-12-20

## Existing foundation

R-CPU's Triplet implementation deliberately separates exact arithmetic in the
binary icosahedral group, floating-point geometric execution, phase-addressed
Feistel instructions and physical observation/return assessment. Preserve
that separation.

The BSD-inspired work suggests a useful research direction: compare observed
transition sequences with phase-conditioned recurrence hypotheses and measure
whether new observation channels add independent structural information.

## Three evidence layers

1. **Exact discrete layer:** exact state transitions and algebraic invariants
   within the declared finite group.
2. **Geometric estimate layer:** floating phase, rotor and residual values
   with explicit tolerance and numerical error.
3. **Physical observation layer:** measured signal, freshness, SNR, channel
   drift and return assessment.

Never promote a floating phase estimate into an exact group invariant without
an explicit quantization/admission proof.

## Proposed experiment

- Record phase-conditioned transition windows.
- Fit candidate recurrences on a training prefix.
- Evaluate all available equations and retain unresolved windows.
- Hold out later transitions for prediction evaluation.
- Compare candidate feature channels using exact rank only where the
  representation is genuinely rational and discrete.
- Use a second-moment participation ratio only as a descriptive redundancy
  statistic.
- Preserve exact algebraic state and measured physical evidence as distinct
  provenance-bearing records.

The shared structural-rank implementation is in
[In-Formation-Space](https://github.com/Kier73/In-Formation-Space/tree/bsd-structural-transfer-20261220/experiments/bsd-structural-transfer).

## Executable finite-window experiment

The branch adds `rcpu/phase_evidence.py`, which learns a finite transition
lookup keyed by `(phase_bin, state)` and compares it with a state-only baseline.
Conflicting successors are marked ambiguous; held-out scoring reports unresolved
transitions separately from incorrect resolved predictions. This is an exact
integer-bin experiment, not a physical phase estimator or a claim about a
continuous acoustic signal.

Run it with `python -m unittest discover -s tests -p test_phase_evidence.py -v`.

## Success criterion

The experiment succeeds only if phase-conditioned models improve held-out
transition prediction over a non-phase baseline without violating exact
discrete invariants or exceeding declared physical drift tolerances.
