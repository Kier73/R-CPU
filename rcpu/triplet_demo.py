"""Triplet software demonstration: vibration innovation, execution and uncompute.

This is a deterministic software emulation using synthetic IMU-style data.
It does not actuate, capture, or compute inside a physical vibrating medium.
"""
from __future__ import annotations

import json
import math

from .triplet import (
    DriftContract,
    PhaseClock,
    ProgramInstruction,
    Quaternion,
    QuaternionOpcode,
    TripletProgram,
    TwoIBranchInstruction,
    TwoIBranchProgram,
    assess_pair_return,
    derive_innovation,
    two_i_group,
)


def main() -> None:
    # Synthesize one measured orientation as grounded continuation + innovation.
    previous = Quaternion.identity()
    elapsed_s = 0.05
    angular_velocity = (0.0, 0.0, 1.1)
    expected = Quaternion.from_rotation_vector(
        tuple(component * elapsed_s for component in angular_velocity)
    )
    physical_deviation = Quaternion.from_rotation_vector((0.001, -0.002, 0.0005))
    observed = expected.multiply(physical_deviation).normalized()
    innovation = derive_innovation(
        previous,
        angular_velocity,
        elapsed_s,
        observed,
        uncertainty_bound_rad=0.0005,
    )

    # COLLAPSE is intentionally many-to-one. The pair Feistel state remains
    # bijective, so the original vibration innovation can be uncomputed.
    contract = DriftContract(
        max_input_error_rad=0.02,
        max_return_error_rad=0.02,
        max_amplification=1.5,
        disturbance_bound_rad=0.0002,
        identity_tolerance_rad=1e-7,
        rebase_threshold_rad=0.08,
    )
    program = TripletProgram((
        ProgramInstruction(
            0, QuaternionOpcode.PHASE_RIGHT,
            axis=(0.0, 0.0, 1.0), gain_rad=0.03,
            phase_advance_rad=0.4, contract=contract,
            label="phase-addressed-transport",
        ),
        ProgramInstruction(
            1, QuaternionOpcode.SCALAR_PHASE,
            axis=(1.0, 0.0, 0.0), gain_rad=0.12,
            phase_advance_rad=0.2, contract=contract,
            label="innovation-dependent-turn",
        ),
        ProgramInstruction(
            2, QuaternionOpcode.COLLAPSE,
            contract=contract, label="lossy-local-operation",
        ),
    ))

    initial_state = (
        innovation.innovation,
        Quaternion.from_rotation_vector((0.04, 0.01, -0.02)),
    )
    clock = PhaseClock(0.35)
    trace = program.execute(
        initial_state,
        clock,
        initial_error_bound_rad=innovation.uncertainty_bound_rad,
    )

    restored = program.reverse(trace, clock=clock)
    return_result = assess_pair_return(
        initial_state,
        restored,
        DriftContract(
            max_input_error_rad=0.02,
            max_return_error_rad=0.02,
            max_amplification=1.0,
            disturbance_bound_rad=0.0,
            identity_tolerance_rad=1e-7,
            rebase_threshold_rad=0.08,
        ),
    )
    register_error = math.sqrt(
        initial_state[0].angular_distance(restored[0]) ** 2
        + initial_state[1].angular_distance(restored[1]) ** 2
    )

    # Demonstrate exact Boolean branching in 2I and embed its group word as
    # a constant (therefore lossy) F inside a second Feistel pair.
    exact_group = two_i_group()
    branch_program = TwoIBranchProgram((
        TwoIBranchInstruction(0, 0, 2, 7, "input-a"),
        TwoIBranchInstruction(1, 1, 31, 12, "input-b"),
        TwoIBranchInstruction(2, 2, 10, 44, "input-c"),
    ))
    branch_bits = (True, False, True)
    exact_initial = (exact_group[19], exact_group[81])
    exact_trace = branch_program.execute_pair(exact_initial, branch_bits)
    exact_restored = branch_program.reverse_pair(exact_trace)

    print(json.dumps({
        "demo_kind": "synthetic-software-emulation",
        "innovation_rotation_vector_rad": innovation.rotation_vector_rad,
        "innovation_uncertainty_bound_rad": innovation.uncertainty_bound_rad,
        "program_digest_sha256": trace.program_digest,
        "instructions_executed": len(trace.steps),
        "execution_status": trace.status.value,
        "return_status": return_result.status.value,
        "register_pair_return_error_rad": register_error,
        "phase_restored": math.isclose(clock.unwrapped_phase_rad, 0.35, abs_tol=1e-12),
        "two_i_program_digest_sha256": exact_trace.evaluation.program_digest,
        "two_i_input_bits": branch_bits,
        "two_i_selected_group_word_index": exact_trace.evaluation.group_word.index,
        "two_i_feistel_round_trip_exact": exact_restored == exact_initial,
        "physical_computation_claimed": False,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
