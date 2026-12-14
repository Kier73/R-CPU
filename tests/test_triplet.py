from __future__ import annotations

import math
import random
import unittest

from rcpu.psa import ChannelDescriptor, FeatureFlag, FeatureFrame

from rcpu.triplet import (
    DriftContract,
    PhaseClock,
    Quaternion,
    QuaternionMetric,
    ReturnStatus,
    TripletInstruction,
    TripletInterpreter,
    TripletProgram,
    BranchAmbiguityError,
    ProgramInstruction,
    QuaternionOpcode,
    TwoIElement,
    TwoIInstruction,
    TwoIInterpreter,
    TwoIBranchInstruction,
    TwoIBranchProgram,
    assess_return,
    assess_pair_return,
    derive_innovation,
    derive_innovation_from_feature_frame,
    estimate_local_amplification,
    estimate_feistel_round_amplification,
    feistel_inverse,
    feistel_round,
    quaternion_pair_to_iq,
    two_i_group,
    two_i_multiplication_table,
)


class BinaryIcosahedralTests(unittest.TestCase):
    def test_group_has_120_exact_unit_quaternions(self) -> None:
        group = two_i_group()
        self.assertEqual(len(group), 120)
        self.assertEqual(len({element.coordinates for element in group}), 120)
        for element in group:
            self.assertAlmostEqual(element.to_float().norm_squared, 1.0, places=12)

    def test_exact_multiplication_table_is_closed_and_has_identity(self) -> None:
        group = two_i_group()
        table = two_i_multiplication_table()
        self.assertEqual(len(table), 120)
        self.assertTrue(all(len(row) == 120 for row in table))
        identity = TwoIElement.identity()
        for i, left in enumerate(group):
            self.assertEqual(left.multiply(identity), left)
            self.assertEqual(identity.multiply(left), left)
            self.assertEqual(left.multiply(left.inverse()), identity)
            self.assertEqual(left.inverse().multiply(left), identity)
            for j, right in enumerate(group):
                self.assertEqual(left.multiply(right).index, table[i][j])

    def test_exact_group_associativity(self) -> None:
        group = two_i_group()
        rng = random.Random(20261209)
        for _ in range(500):
            a, b, c = (group[rng.randrange(len(group))] for _ in range(3))
            self.assertEqual(a.multiply(b).multiply(c), a.multiply(b.multiply(c)))

    def test_noninjective_feistel_instruction_is_still_reversible(self) -> None:
        group = two_i_group()
        constant_map = lambda _value: TwoIElement.identity()
        rng = random.Random(42)
        for _ in range(250):
            original = (group[rng.randrange(120)], group[rng.randrange(120)])
            encrypted = feistel_round(*original, constant_map)
            recovered = feistel_inverse(*encrypted, constant_map)
            self.assertEqual(recovered, original)


    def test_phase_addressed_2i_interpreter_uncomputes_registers_and_clock(self) -> None:
        group = two_i_group()

        def phase_map(value: TwoIElement, phase):
            # Deliberately many-to-one: ignore value and select by retained address.
            return group[(phase.program_counter + phase.epoch * 7) % 120]

        instructions = (
            TwoIInstruction(5, phase_map, phase_advance_rad=0.4, label="phase-map-a"),
            TwoIInstruction(6, phase_map, phase_advance_rad=0.7, label="phase-map-b"),
        )
        interpreter = TwoIInterpreter(instructions)
        initial = (group[17], group[91])
        clock = PhaseClock(6.0)
        trace = interpreter.execute(initial, clock)
        self.assertEqual(trace.status, ReturnStatus.ACCEPT)
        self.assertEqual(len(trace.steps), 2)
        self.assertEqual(trace.steps[0].phase.program_counter, 5)
        self.assertEqual(trace.steps[1].phase.program_counter, 6)
        recovered = interpreter.reverse(trace, clock=clock)
        self.assertEqual(recovered, initial)
        self.assertAlmostEqual(clock.unwrapped_phase_rad, 6.0, places=12)


class TwoIBranchProgramTests(unittest.TestCase):
    def setUp(self) -> None:
        self.group = two_i_group()
        self.program = TwoIBranchProgram((
            TwoIBranchInstruction(0, 0, 2, 7, "read-a"),
            TwoIBranchInstruction(1, 1, 31, 12, "read-b"),
            TwoIBranchInstruction(2, 2, 10, 44, "read-c"),
        ))
        self.bits = (True, False, True)

    def test_ordered_noncommutative_group_word_is_exact(self) -> None:
        evaluation = self.program.evaluate(self.bits)
        expected = (
            self.group[7]
            .multiply(self.group[31])
            .multiply(self.group[44])
        )
        reverse_order = (
            self.group[44]
            .multiply(self.group[31])
            .multiply(self.group[7])
        )
        self.assertEqual(evaluation.group_word, expected)
        self.assertNotEqual(evaluation.group_word, reverse_order)
        self.assertEqual(
            evaluation.selected_elements,
            (self.group[7], self.group[31], self.group[44]),
        )

    def test_group_word_drives_a_lossy_feistel_round_that_uncomputes_exactly(self) -> None:
        initial = (self.group[19], self.group[81])
        trace = self.program.execute_pair(initial, self.bits)
        expected_after = (
            initial[1],
            initial[0].multiply(self.program.evaluate(self.bits).group_word),
        )
        self.assertEqual(trace.final_state, expected_after)
        self.assertEqual(
            self.program.reverse_pair(trace),
            initial,
        )
        self.assertEqual(trace.evaluation.input_bits, self.bits)

    def test_branch_program_json_round_trip_and_digest(self) -> None:
        encoded = self.program.to_json()
        decoded = TwoIBranchProgram.from_json(encoded)
        self.assertEqual(decoded.to_json(), encoded)
        self.assertEqual(decoded.digest(), self.program.digest())
        self.assertEqual(decoded.evaluate(self.bits), self.program.evaluate(self.bits))

    def test_branch_program_requires_valid_input_bits_and_indices(self) -> None:
        with self.assertRaises(ValueError):
            self.program.evaluate((True, False))
        with self.assertRaises(ValueError):
            self.program.evaluate((True, 2, False))
        with self.assertRaises(ValueError):
            TwoIBranchInstruction(0, 0, 120, 1)

    def test_branch_trace_rejects_a_different_program(self) -> None:
        trace = self.program.execute_pair(
            (self.group[3], self.group[50]), self.bits
        )
        changed = TwoIBranchProgram((
            TwoIBranchInstruction(0, 0, 2, 8, "read-a"),
            TwoIBranchInstruction(1, 1, 31, 12, "read-b"),
            TwoIBranchInstruction(2, 2, 10, 44, "read-c"),
        ))
        with self.assertRaises(ValueError):
            changed.reverse_pair(trace)


class DeclarativeProgramTests(unittest.TestCase):
    def test_program_json_round_trip_has_canonical_digest(self) -> None:
        program = TripletProgram((
            ProgramInstruction(
                0, QuaternionOpcode.COLLAPSE, phase_advance_rad=0.25,
                label="discard-working-value",
            ),
            ProgramInstruction(
                1, QuaternionOpcode.PHASE_RIGHT, axis=(0.0, 0.0, 2.0),
                gain_rad=0.05, phase_advance_rad=0.5, label="phase-turn",
            ),
            ProgramInstruction(
                2, QuaternionOpcode.RIGHT_MULTIPLY,
                constant=(1.0, 0.0, 0.0, 0.0), label="identity-product",
            ),
        ))
        encoded = program.to_json()
        decoded = TripletProgram.from_json(encoded)
        self.assertEqual(decoded.to_json(), encoded)
        self.assertEqual(decoded.digest(), program.digest())
        self.assertEqual(decoded.version, "triplet-0.1")

    def test_serialized_program_executes_and_uncomputes_pair_and_phase(self) -> None:
        program = TripletProgram((
            ProgramInstruction(
                0, QuaternionOpcode.COLLAPSE,
                phase_advance_rad=0.4, label="lossy-collapse",
            ),
            ProgramInstruction(
                1, QuaternionOpcode.PHASE_RIGHT,
                axis=(0.0, 0.0, 1.0), gain_rad=0.04,
                phase_advance_rad=0.7, label="phase-addressed-turn",
            ),
            ProgramInstruction(
                2, QuaternionOpcode.SCALAR_PHASE,
                axis=(1.0, 0.0, 0.0), gain_rad=0.2,
                label="state-dependent-turn",
            ),
        ))
        replayed_program = TripletProgram.from_json(program.to_json())
        initial = (
            Quaternion.from_rotation_vector((0.1, -0.2, 0.3)),
            Quaternion.from_rotation_vector((-0.2, 0.05, 0.17)),
        )
        clock = PhaseClock(6.0)
        trace = replayed_program.execute(
            initial, clock, initial_error_bound_rad=0.001
        )
        self.assertEqual(trace.status, ReturnStatus.ACCEPT)
        self.assertEqual(trace.program_digest, replayed_program.digest())
        self.assertEqual(len(trace.steps), 3)
        recovered = replayed_program.reverse(trace, clock=clock)
        self.assertLess(recovered[0].angular_distance(initial[0]), 1e-11)
        self.assertLess(recovered[1].angular_distance(initial[1]), 1e-11)
        self.assertAlmostEqual(clock.unwrapped_phase_rad, 6.0, places=12)

    def test_program_reverse_rejects_a_different_program_digest(self) -> None:
        program = TripletProgram((
            ProgramInstruction(0, QuaternionOpcode.IDENTITY, label="same-op"),
        ))
        changed = TripletProgram((
            ProgramInstruction(0, QuaternionOpcode.IDENTITY, label="different-label"),
        ))
        state = (Quaternion.identity(), Quaternion.identity())
        trace = program.execute(state, PhaseClock(0.0))
        with self.assertRaises(ValueError):
            changed.reverse(trace)

    def test_hemisphere_branch_guard_defers_without_partial_commit(self) -> None:
        instruction = ProgramInstruction(
            0, QuaternionOpcode.HEMISPHERE_SELECT,
            constant=(1.0, 0.0, 0.0, 0.0),
            alternate=(0.0, 1.0, 0.0, 0.0),
            branch_guard_abs_w=0.1,
            contract=DriftContract(metric=QuaternionMetric.S3),
        )
        program = TripletProgram((instruction,))
        initial = (
            Quaternion.identity(),
            Quaternion(0.05, math.sqrt(1.0 - 0.05**2), 0.0, 0.0),
        )
        clock = PhaseClock(0.75)
        trace = program.execute(initial, clock)
        self.assertEqual(trace.status, ReturnStatus.DEFER)
        self.assertEqual(trace.steps, ())
        self.assertEqual(trace.final_state, initial)
        self.assertAlmostEqual(clock.unwrapped_phase_rad, 0.75, places=12)

    def test_hemisphere_select_is_explicitly_branching(self) -> None:
        positive = Quaternion.identity()
        negative = Quaternion(-0.1, math.sqrt(0.99), 0.0, 0.0)
        instruction = ProgramInstruction(
            4, QuaternionOpcode.HEMISPHERE_SELECT,
            constant=(1.0, 0.0, 0.0, 0.0),
            alternate=(0.0, 1.0, 0.0, 0.0),
            contract=DriftContract(metric=QuaternionMetric.S3),
        )
        self.assertAlmostEqual(
            instruction.branch_guard_abs_w, 2.0 * math.sin(0.05 / 2.0), places=12
        )
        phase = PhaseClock(0.0).snapshot(4)
        self.assertEqual(instruction.apply(positive, phase), positive)
        self.assertEqual(
            instruction.apply(negative, phase),
            Quaternion(0.0, 1.0, 0.0, 0.0),
        )

    def test_explicit_branch_guard_cannot_understate_contract_uncertainty(self) -> None:
        contract = DriftContract(
            max_input_error_rad=0.2,
            max_return_error_rad=0.02,
            max_amplification=1.0,
            disturbance_bound_rad=0.0,
            identity_tolerance_rad=1e-6,
            rebase_threshold_rad=0.15,
            metric=QuaternionMetric.S3,
        )
        with self.assertRaises(ValueError):
            ProgramInstruction(
                0, QuaternionOpcode.HEMISPHERE_SELECT,
                constant=(1.0, 0.0, 0.0, 0.0),
                alternate=(0.0, 1.0, 0.0, 0.0),
                branch_guard_abs_w=0.01,
                contract=contract,
            )

    def test_hemisphere_select_rejects_so3_metric(self) -> None:
        with self.assertRaises(ValueError):
            ProgramInstruction(
                0, QuaternionOpcode.HEMISPHERE_SELECT,
                constant=(1.0, 0.0, 0.0, 0.0),
                alternate=(0.0, 1.0, 0.0, 0.0),
                contract=DriftContract(metric=QuaternionMetric.SO3),
            )

    def test_s3_hemisphere_guard_uses_s3_uncertainty_geometry(self) -> None:
        contract = DriftContract(
            max_input_error_rad=0.2,
            max_return_error_rad=0.02,
            max_amplification=1.0,
            disturbance_bound_rad=0.0,
            identity_tolerance_rad=1e-6,
            rebase_threshold_rad=0.15,
            metric=QuaternionMetric.S3,
        )
        instruction = ProgramInstruction(
            0, QuaternionOpcode.HEMISPHERE_SELECT,
            constant=(1.0, 0.0, 0.0, 0.0),
            alternate=(0.0, 1.0, 0.0, 0.0),
            contract=contract,
        )
        self.assertAlmostEqual(
            instruction.branch_guard_abs_w, 2.0 * math.sin(0.2 / 2.0), places=12
        )

    def test_hemisphere_selection_rejects_unbounded_input_uncertainty(self) -> None:
        contract = DriftContract(
            max_input_error_rad=2.1,
            max_return_error_rad=0.02,
            max_amplification=1.0,
            disturbance_bound_rad=0.0,
            identity_tolerance_rad=1e-6,
            rebase_threshold_rad=0.15,
            metric=QuaternionMetric.S3,
        )
        with self.assertRaises(ValueError):
            ProgramInstruction(
                0, QuaternionOpcode.HEMISPHERE_SELECT,
                constant=(1.0, 0.0, 0.0, 0.0),
                alternate=(0.0, 1.0, 0.0, 0.0),
                contract=contract,
            )

    def test_parser_rejects_unknown_opcodes_fields_duplicate_keys_and_invalid_units(self) -> None:
        with self.assertRaises(ValueError):
            TripletProgram.from_json(
                '{"version":"triplet-0.1","instructions":[{"address":0,"opcode":"EXEC_PYTHON"}]}'
            )
        with self.assertRaises(ValueError):
            TripletProgram.from_json(
                '{"version":"triplet-0.1","unknown":1,"instructions":[]}'
            )
        with self.assertRaises(ValueError):
            TripletProgram.from_json(
                '{"version":"triplet-0.1","version":"triplet-0.1","instructions":[]}'
            )
        with self.assertRaises(ValueError):
            TripletProgram((
                ProgramInstruction(
                    0, QuaternionOpcode.CONSTANT, constant=(2.0, 0.0, 0.0, 0.0)
                ),
            ))

class ContinuousQuaternionTests(unittest.TestCase):
    def test_quaternion_feistel_round_trip_with_lossy_transform(self) -> None:
        left = Quaternion.from_rotation_vector((0.2, -0.1, 0.4))
        right = Quaternion.from_rotation_vector((-0.3, 0.5, 0.1))
        constant_map = lambda _value: Quaternion.identity()
        output = feistel_round(left, right, constant_map)
        recovered = feistel_inverse(*output, constant_map)
        self.assertLess(recovered[0].angular_distance(left), 1e-12)
        self.assertLess(recovered[1].angular_distance(right), 1e-12)

    def test_s3_quaternion_exponential_and_logarithm(self) -> None:
        vector = (0.12, -0.31, 0.07)
        recovered = Quaternion.from_rotation_vector(vector).rotation_vector()
        for actual, expected in zip(recovered, vector):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_s3_distance_preserves_spinor_sign_while_so3_distance_does_not(self) -> None:
        q = Quaternion.from_rotation_vector((0.4, -0.2, 0.1))
        minus_q = Quaternion(-q.w, -q.x, -q.y, -q.z)
        self.assertAlmostEqual(q.angular_distance(minus_q), 0.0, places=12)
        self.assertAlmostEqual(q.s3_distance(minus_q), math.pi, places=12)

    def test_imu_innovation_is_invariant_to_quaternion_lift_sign(self) -> None:
        previous = Quaternion.identity()
        rate = (0.0, 0.0, 0.4)
        increment = Quaternion.from_rotation_vector((0.0, 0.0, 0.02))
        observed = increment
        positive = derive_innovation(
            previous, rate, 0.05, observed, uncertainty_bound_rad=0.0
        )
        negative = derive_innovation(
            previous, rate, 0.05,
            Quaternion(-observed.w, -observed.x, -observed.y, -observed.z),
            uncertainty_bound_rad=0.0,
        )
        self.assertEqual(positive.innovation, negative.innovation)
        self.assertAlmostEqual(
            positive.innovation.angular_distance(negative.innovation), 0.0, places=12
        )

    def test_s3_exponential_and_logarithm_round_trip(self) -> None:
        tangent = (0.12, -0.31, 0.07)
        quaternion = Quaternion.from_s3_tangent(tangent)
        recovered = quaternion.s3_log_vector()
        for actual, expected in zip(recovered, tangent):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_q_and_minus_q_are_same_so3_orientation(self) -> None:
        q = Quaternion.from_rotation_vector((0.4, -0.2, 0.1))
        minus_q = Quaternion(-q.w, -q.x, -q.y, -q.z)
        self.assertAlmostEqual(q.angular_distance(minus_q), 0.0, places=12)
        self.assertAlmostEqual(
            math.sqrt(sum(v*v for v in minus_q.rotation_vector())),
            math.sqrt(sum(v*v for v in q.rotation_vector())),
            places=12,
        )

    def test_two_complex_channels_encode_four_quaternion_coordinates(self) -> None:
        q = Quaternion.from_rotation_vector((0.25, 0.1, -0.3))
        pair = q.to_iq_pair()
        decoded = Quaternion.from_iq_pair(*pair)
        self.assertLess(q.angular_distance(decoded), 1e-12)
        indexed = quaternion_pair_to_iq(q, channels=(4, 9))
        self.assertEqual(indexed[0][0], 4)
        self.assertEqual(indexed[1][0], 9)
        with self.assertRaises(ValueError):
            quaternion_pair_to_iq(q, channels=(1, 1))

    def test_innovation_is_deviation_from_geodesic_prediction(self) -> None:
        previous = Quaternion.identity()
        observed_increment = Quaternion.from_rotation_vector((0.012, -0.004, 0.006))
        expected_increment = Quaternion.from_rotation_vector((0.0, 0.0, 0.5))
        observed = expected_increment.multiply(observed_increment)
        result = derive_innovation(
            previous, (0.0, 0.0, 0.5), 1.0, observed,
            uncertainty_bound_rad=0.002,
        )
        self.assertAlmostEqual(result.rotation_vector_rad[0], 0.012, places=10)
        self.assertAlmostEqual(result.rotation_vector_rad[1], -0.004, places=10)
        self.assertAlmostEqual(result.rotation_vector_rad[2], 0.006, places=10)
        self.assertEqual(result.uncertainty_bound_rad, 0.002)

    def test_local_amplification_for_identity_and_constant_maps(self) -> None:
        state = Quaternion.from_rotation_vector((0.1, 0.2, -0.1))
        phase = PhaseClock(0.3).snapshot(0)
        identity = lambda q, _phase: q
        constant = lambda _q, _phase: Quaternion.identity()
        self.assertAlmostEqual(
            estimate_local_amplification(identity, state, phase), 1.0, places=5
        )
        self.assertLess(
            estimate_local_amplification(constant, state, phase), 1e-8
        )


    def test_full_feistel_round_amplification_includes_both_registers(self) -> None:
        left = Quaternion.from_rotation_vector((0.1, -0.2, 0.05))
        right = Quaternion.from_rotation_vector((-0.3, 0.12, 0.2))
        phase = PhaseClock(0.4).snapshot(0)
        identity = lambda q, _phase: q
        constant = lambda _q, _phase: Quaternion.identity()
        self.assertAlmostEqual(
            estimate_feistel_round_amplification(left, right, identity, phase),
            (1.0 + math.sqrt(5.0)) / 2.0, places=5,
        )
        self.assertAlmostEqual(
            estimate_feistel_round_amplification(left, right, constant, phase),
            1.0, places=5,
        )
        self.assertAlmostEqual(
            estimate_feistel_round_amplification(
                left, right, identity, phase, metric=QuaternionMetric.S3
            ), (1.0 + math.sqrt(5.0)) / 2.0, places=5,
        )


    def test_psa_feature_frame_enters_ground_innovation_path_with_provenance(self) -> None:
        descriptor = ChannelDescriptor(
            channel_id=23, source_kind="imu", unit="rad/s",
            nominal_rate_hz=100.0, max_age_ns=2_000_000_000,
            calibration_id="imu-cal-v1",
        )
        expected = Quaternion.from_rotation_vector((0.0, 0.0, 0.5))
        observed = expected.multiply(
            Quaternion.from_rotation_vector((0.01, -0.004, 0.002))
        )
        frame = FeatureFrame(
            timestamp_ns=1_000_000_000,
            channel_id=23,
            source_digest="imu-window-digest",
            feature_names=("omega_x_rad_s", "omega_y_rad_s", "omega_z_rad_s"),
            values=(0.0, 0.0, 0.5),
            uncertainty=(0.001, 0.001, 0.002),
            confidence=1.0,
        )
        result = derive_innovation_from_feature_frame(
            Quaternion.identity(), 0, frame, descriptor, observed,
            now_ns=1_000_000_000,
            orientation_uncertainty_bound_rad=0.0005,
        )
        self.assertAlmostEqual(result.rotation_vector_rad[0], 0.01, places=10)
        self.assertAlmostEqual(result.rotation_vector_rad[1], -0.004, places=10)
        expected_error = math.sqrt(0.001**2 + 0.001**2 + 0.002**2) + 0.0005
        self.assertAlmostEqual(result.uncertainty_bound_rad, expected_error, places=12)
        self.assertEqual(result.source_digest, "imu-window-digest")
        self.assertEqual(result.channel_id, 23)
        self.assertAlmostEqual(
            result.s3_uncertainty_bound_rad, expected_error / 2.0, places=12
        )
        self.assertEqual(result.timestamp_ns, 1_000_000_000)

    def test_psa_adapter_refuses_partial_data_and_wrong_units(self) -> None:
        descriptor = ChannelDescriptor(
            channel_id=23, source_kind="imu", unit="rad/s",
            nominal_rate_hz=100.0, max_age_ns=2_000_000_000,
            calibration_id="imu-cal-v1",
        )
        partial = FeatureFrame(
            timestamp_ns=1_000_000_000, channel_id=23, source_digest="d",
            feature_names=("omega_x_rad_s", "omega_y_rad_s", "omega_z_rad_s"),
            values=(0.0, 0.0, 0.5), uncertainty=(0.0, 0.0, 0.0),
            confidence=2/3, flags=FeatureFlag.MISSING_SAMPLES,
        )
        with self.assertRaises(ValueError):
            derive_innovation_from_feature_frame(
                Quaternion.identity(), 0, partial, descriptor, Quaternion.identity(),
                now_ns=1_000_000_000,
            )
        wrong_units = ChannelDescriptor(
            channel_id=23, source_kind="imu", unit="deg/s",
            nominal_rate_hz=100.0, max_age_ns=2_000_000_000,
            calibration_id="imu-cal-v1",
        )
        with self.assertRaises(ValueError):
            derive_innovation_from_feature_frame(
                Quaternion.identity(), 0, partial, wrong_units, Quaternion.identity(),
                now_ns=1_000_000_000, allow_partial=True,
            )

        low_coverage_without_flag = FeatureFrame(
            timestamp_ns=1_000_000_000, channel_id=23, source_digest="d2",
            feature_names=("omega_x_rad_s", "omega_y_rad_s", "omega_z_rad_s"),
            values=(0.0, 0.0, 0.5), uncertainty=(0.0, 0.0, 0.0),
            confidence=0.5, flags=FeatureFlag.NONE,
        )
        with self.assertRaises(ValueError):
            derive_innovation_from_feature_frame(
                Quaternion.identity(), 0, low_coverage_without_flag, descriptor,
                Quaternion.identity(), now_ns=1_000_000_000,
            )


class PhaseAndInterpreterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = DriftContract(
            max_input_error_rad=0.1,
            max_return_error_rad=0.08,
            max_amplification=1.1,
            disturbance_bound_rad=0.001,
            identity_tolerance_rad=1e-7,
            rebase_threshold_rad=0.2,
        )

    @staticmethod
    def phase_rotation(q: Quaternion, phase) -> Quaternion:
        operation = Quaternion.from_rotation_vector((0.0, 0.0, 0.2 * phase.phase_rad))
        return operation.multiply(q).normalized()

    def test_phase_snapshot_is_retained_for_reverse_execution(self) -> None:
        instructions = (
            TripletInstruction(0, self.phase_rotation, self.contract, 0.8, label="phase-0"),
            TripletInstruction(1, self.phase_rotation, self.contract, 1.1, label="phase-1"),
            TripletInstruction(2, self.phase_rotation, self.contract, 0.0, label="phase-2"),
        )
        interpreter = TripletInterpreter(instructions)
        initial = (
            Quaternion.from_rotation_vector((0.1, 0.2, -0.3)),
            Quaternion.from_rotation_vector((-0.2, 0.1, 0.15)),
        )
        clock = PhaseClock(5.9)
        trace = interpreter.execute(initial, clock, initial_error_bound_rad=0.002)
        self.assertEqual(trace.status, ReturnStatus.ACCEPT)
        self.assertEqual(len(trace.steps), 3)
        self.assertEqual(trace.steps[0].phase.epoch, 0)
        self.assertEqual(trace.steps[1].phase.epoch, 1)
        restored = interpreter.reverse(trace, clock=clock)
        self.assertAlmostEqual(clock.unwrapped_phase_rad, 5.9, places=12)
        self.assertLess(restored[0].angular_distance(initial[0]), 1e-11)
        self.assertLess(restored[1].angular_distance(initial[1]), 1e-11)

    def test_execution_defers_when_input_or_phase_is_outside_contract(self) -> None:
        instruction = TripletInstruction(
            0, self.phase_rotation, self.contract, phase_window=(1.0, 2.0)
        )
        interpreter = TripletInterpreter((instruction,))
        initial = (Quaternion.identity(), Quaternion.identity())
        clock = PhaseClock(0.2)
        trace = interpreter.execute(initial, clock, initial_error_bound_rad=0.0)
        self.assertEqual(trace.status, ReturnStatus.DEFER)
        self.assertEqual(trace.steps, ())
        self.assertEqual(trace.final_state, initial)

        clock = PhaseClock(1.2)
        trace = interpreter.execute(initial, clock, initial_error_bound_rad=0.11)
        self.assertEqual(trace.status, ReturnStatus.DEFER)
        self.assertEqual(trace.steps, ())

    def test_wrapping_phase_window(self) -> None:
        instruction = TripletInstruction(
            7, self.phase_rotation, self.contract, phase_window=(5.5, 0.5)
        )
        self.assertTrue(instruction.accepts_phase(0.2))
        self.assertTrue(instruction.accepts_phase(5.8))
        self.assertFalse(instruction.accepts_phase(3.0))

    def test_unwrapped_phase_clock_preserves_epoch(self) -> None:
        clock = PhaseClock(2.0 * math.pi - 0.1)
        before = clock.snapshot(3)
        clock.advance(0.2)
        after = clock.snapshot(4)
        self.assertEqual(before.epoch, 0)
        self.assertEqual(after.epoch, 1)
        self.assertAlmostEqual(after.phase_rad, 0.1, places=12)

    def test_interpreter_rejects_duplicate_instruction_addresses(self) -> None:
        instruction = TripletInstruction(2, self.phase_rotation, self.contract)
        with self.assertRaises(ValueError):
            TripletInterpreter((instruction, instruction))


class DriftContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = DriftContract(
            max_input_error_rad=0.05,
            max_return_error_rad=0.02,
            max_amplification=2.0,
            disturbance_bound_rad=0.001,
            identity_tolerance_rad=1e-6,
            rebase_threshold_rad=0.15,
        )

    def test_error_budget_composes(self) -> None:
        self.assertAlmostEqual(self.contract.propagate(0.01), 0.021)
        self.assertGreater(
            self.contract.propagate(self.contract.propagate(0.01)),
            self.contract.propagate(0.01),
        )

    def test_return_classification_identity_accept_rebase_defer_diverge(self) -> None:
        expected = Quaternion.identity()

        identity = assess_return(expected, expected, self.contract)
        self.assertEqual(identity.status, ReturnStatus.IDENTITY)

        close = Quaternion.from_rotation_vector((0.0, 0.0, 0.01))
        accepted = assess_return(expected, close, self.contract)
        self.assertEqual(accepted.status, ReturnStatus.ACCEPT)

        displaced = Quaternion.from_rotation_vector((0.0, 0.0, 0.08))
        rebase = assess_return(expected, displaced, self.contract)
        self.assertEqual(rebase.status, ReturnStatus.REBASE)

        absent = assess_return(
            expected, close, self.contract, quality_sufficient=False
        )
        self.assertEqual(absent.status, ReturnStatus.DEFER)

        far = Quaternion.from_rotation_vector((0.0, 0.0, 0.3))
        diverged = assess_return(expected, far, self.contract)
        self.assertEqual(diverged.status, ReturnStatus.DIVERGE)

    def test_return_contract_selects_so3_or_s3_antipodal_semantics(self) -> None:
        identity = Quaternion.identity()
        antipode = Quaternion(-1.0, 0.0, 0.0, 0.0)
        so3 = DriftContract()
        s3 = DriftContract(metric=QuaternionMetric.S3)
        self.assertEqual(
            assess_return(identity, antipode, so3).status, ReturnStatus.IDENTITY
        )
        spinor_result = assess_return(identity, antipode, s3)
        self.assertEqual(spinor_result.status, ReturnStatus.DIVERGE)
        self.assertAlmostEqual(spinor_result.residual_angle_rad, math.pi, places=12)

    def test_pair_return_s3_metric_preserves_antipodal_register_difference(self) -> None:
        expected = (Quaternion.identity(), Quaternion.identity())
        received = (Quaternion(-1.0, 0.0, 0.0, 0.0), Quaternion.identity())
        contract = DriftContract(metric=QuaternionMetric.S3)
        result = assess_pair_return(expected, received, contract)
        self.assertEqual(result.status, ReturnStatus.DIVERGE)
        self.assertAlmostEqual(result.residual_norm_rad, math.pi, places=12)

    def test_pair_return_assessment_uses_product_manifold_residual(self) -> None:
        expected = (Quaternion.identity(), Quaternion.identity())
        received = (
            Quaternion.from_rotation_vector((0.01, 0.0, 0.0)),
            Quaternion.from_rotation_vector((0.0, 0.02, 0.0)),
        )
        contract = DriftContract(
            max_input_error_rad=0.05, max_return_error_rad=0.03,
            max_amplification=1.0, disturbance_bound_rad=0.0,
            identity_tolerance_rad=1e-6, rebase_threshold_rad=0.15,
        )
        result = assess_pair_return(expected, received, contract)
        self.assertEqual(result.status, ReturnStatus.ACCEPT)
        self.assertAlmostEqual(
            result.residual_norm_rad, math.sqrt(0.01**2 + 0.02**2), places=10
        )
        self.assertEqual(len(result.residual_vectors_rad), 2)

    def test_predicted_error_can_require_rebase_even_when_measurement_is_small(self) -> None:
        contract = DriftContract(
            max_input_error_rad=0.05,
            max_return_error_rad=0.02,
            max_amplification=2.0,
            disturbance_bound_rad=0.0,
            identity_tolerance_rad=1e-6,
            rebase_threshold_rad=0.15,
        )
        small = Quaternion.from_rotation_vector((0.0, 0.0, 0.005))
        assessment = assess_return(
            Quaternion.identity(), small, contract, input_error_bound_rad=0.02
        )
        self.assertEqual(assessment.status, ReturnStatus.REBASE)

    def test_contract_rejects_inconsistent_tolerances(self) -> None:
        with self.assertRaises(ValueError):
            DriftContract(
                max_return_error_rad=0.01,
                identity_tolerance_rad=0.02,
            )


if __name__ == "__main__":
    unittest.main()
