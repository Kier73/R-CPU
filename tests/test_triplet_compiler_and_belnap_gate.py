"""Tests for Reversible 2I-Triplet Compiler & Rayleigh-to-Belnap Epistemic Gate."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import unittest
from itertools import product

from rcpu.address_space import PhysicalObservation
from rcpu.belnap_gate import (
    BELNAP_CONFLICT,
    BELNAP_FALSE,
    BELNAP_NEITHER,
    BELNAP_TRUE,
    BELNAP_VALUES,
    BelnapEvidence,
    EpistemicStatus,
    GuardedReversibleTripletExecutor,
    Kleene3,
    RayleighBelnapGate,
    RefusalReason,
)
from rcpu.capability_entrypoints import (
    run_rayleigh_belnap_gate,
    run_reversible_triplet_compiler,
)
from rcpu.qam_gate import QPSK_SYMBOLS, QAMRefusalGate
from rcpu.triplet import TwoIElement
from rcpu.triplet_compiler import (
    TwoITripletCompiler,
    compile_boolean_ast_to_two_i_branch,
    eval_boolean_ast,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _make_obs(
    sample: complex,
    *,
    sources: tuple[str, ...] = ("tx_a", "tx_b"),
    uncertainty: float = 0.05,
    tick: int = 1,
) -> PhysicalObservation:
    mag = abs(sample)
    phase = math.atan2(sample.imag, sample.real) if mag > 0.0 else 0.0
    return PhysicalObservation(
        domain="sim.iq",
        symbol_tick=tick,
        monotonic_ns=1_000_000 + tick,
        raw_i=sample.real,
        raw_q=sample.imag,
        phase_rad=phase,
        magnitude=mag,
        contributing_sources=sources,
        uncertainty_radius=uncertainty,
    )


class TestReversibleTwoITripletCompiler(unittest.TestCase):
    def test_barrington_boolean_ast_compiler_exhaustive_truth_table(self):
        # 4-variable policy: ((x0 AND (NOT x1)) OR (x2 XOR x3))
        ast = {
            "op": "OR",
            "left": {
                "op": "AND",
                "left": {"op": "VAR", "var": 0},
                "right": {"op": "NOT", "child": {"op": "VAR", "var": 1}},
            },
            "right": {
                "op": "XOR",
                "left": {"op": "VAR", "var": 2},
                "right": {"op": "VAR", "var": 3},
            },
        }
        prog, sigma = compile_boolean_ast_to_two_i_branch(ast)
        id_idx = TwoIElement.identity().index
        self.assertNotEqual(sigma, id_idx)

        for bits in product((0, 1), repeat=4):
            expected = eval_boolean_ast(ast, bits)
            ev = prog.evaluate(bits)
            self.assertEqual(
                ev.group_word.index,
                sigma if expected else id_idx,
                msg=f"Barrington mismatch for bits={bits}",
            )

    def test_multigate_program_exact_zero_loss_inversion_64_inputs(self):
        gates = [
            {"op": "MOD120_ADD", "src": 0, "dst": 1, "label": "arith_mod120"},
            {"op": "GROUP_ADD", "src": 1, "dst": 2, "label": "group_compose"},
            {"op": "PHASE_SHIFT", "reg": 2, "steps": 3, "label": "order10_phase"},
            {"op": "CONJUGATE_BY", "reg": 3, "elem": 19, "label": "inner_automorphism"},
            {"op": "FEISTEL_2I", "left": 0, "right": 1, "f_kind": "COMMUTATOR", "param": 37},
            {"op": "FEISTEL_2I", "left": 2, "right": 3, "f_kind": "SQUARE_TWIST", "param": 53},
            {"op": "FEISTEL_2I", "left": 1, "right": 2, "f_kind": "PHASE_MIX", "param": 4},
            {
                "op": "CTRL_MUL",
                "ctrl": 0,
                "target": 3,
                "predicate_indices": list(range(60)),
                "g_true": 41,
                "g_false": 73,
            },
            {"op": "PERM_CYCLE", "registers": [0, 1, 2, 3]},
            {"op": "LEFT_MUL", "reg": 0, "elem": 89},
            {"op": "RIGHT_MUL", "reg": 3, "elem": 91},
            {"op": "INV", "reg": 2},
            {"op": "SWAP", "a": 0, "b": 3},
            {
                "op": "BARRINGTON_CTRL",
                "left": 1,
                "right": 2,
                "ast": {
                    "op": "AND",
                    "left": {"op": "VAR", "var": 0},
                    "right": {"op": "OR", "left": {"op": "VAR", "var": 1}, "right": {"op": "NOT", "child": {"op": "VAR", "var": 2}}},
                },
            },
        ]
        prog = TwoITripletCompiler.compile(4, gates)
        self.assertEqual(len(prog.gates), len(gates))
        self.assertEqual(len(prog.inverse_gates), len(gates))

        states = [
            [(i * 7 + 3) % 120, (i * 19 + 11) % 120, (i * 31 + 23) % 120, (i * 47 + 59) % 120]
            for i in range(64)
        ]
        bits_list = [[(i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(64)]

        report = prog.verify_exact_reversibility(states, input_bits_list=bits_list)
        self.assertTrue(report["exact_zero_loss"])
        self.assertTrue(report["software_verified_only"])
        self.assertEqual(report["cases_tested"], 64)
        self.assertEqual(report["forward_roundtrip_passed"], 64)
        self.assertEqual(report["backward_roundtrip_passed"], 64)
        self.assertEqual(report["max_coordinate_error"], 0)
        self.assertEqual(len(report["program_digest"]), 64)
        self.assertEqual(len(report["verification_sha256"]), 64)

        # Verify distinct inputs map to distinct outputs (injectivity on test batch)
        fwd_set = {
            tuple(q.index for q in prog.run_forward(states[i], input_bits=bits_list[i]))
            for i in range(64)
        }
        self.assertEqual(len(fwd_set), 64)

    def test_non_bijective_same_register_rejected_fail_closed(self):
        for bad in (
            [{"op": "SWAP", "a": 1, "b": 1}],
            [{"op": "MOD120_ADD", "src": 0, "dst": 0}],
            [{"op": "GROUP_ADD", "src": 2, "dst": 2}],
            [{"op": "FEISTEL_2I", "left": 1, "right": 1, "f_kind": "COMMUTATOR", "param": 5}],
            [{"op": "CTRL_MUL", "ctrl": 0, "target": 0, "predicate_indices": [1], "g_true": 2}],
        ):
            with self.assertRaises(ValueError):
                TwoITripletCompiler.compile(3, bad)

    def test_capability_entrypoint_compiler(self):
        out = run_reversible_triplet_compiler(
            {
                "num_registers": 3,
                "gates": [
                    {"op": "MOD120_ADD", "src": 0, "dst": 1},
                    {"op": "FEISTEL_2I", "left": 1, "right": 2, "f_kind": "COMMUTATOR", "param": 17},
                    {"op": "PHASE_SHIFT", "reg": 0, "steps": 4},
                ],
                "test_states": [[1, 2, 3], [17, 43, 99], [0, 119, 60]],
            }
        )
        self.assertEqual(out["status"], "verified")
        self.assertTrue(out["exact_zero_loss"])
        self.assertEqual(out["cases_tested"], 3)


class TestRayleighBelnapGateAndCoupledExecution(unittest.TestCase):
    def test_belnap_bilattice_laws_and_lossless_projection(self):
        # Lossless injective round-trip Phi: B_4 <-> K_3 x {0, 1}
        projected = [ev.to_kleene3_with_conflict() for ev in BELNAP_VALUES]
        self.assertEqual(len(set(projected)), 4)
        for ev in BELNAP_VALUES:
            k3, conflict = ev.to_kleene3_with_conflict()
            self.assertEqual(BelnapEvidence.from_kleene3_with_conflict(k3, conflict), ev)
            self.assertEqual(ev.not_().not_(), ev)

        # Impossible pairs rejected
        with self.assertRaises(ValueError):
            BelnapEvidence.from_kleene3_with_conflict(Kleene3.TRUE, True)
        with self.assertRaises(ValueError):
            BelnapEvidence.from_kleene3_with_conflict(Kleene3.FALSE, True)

        # Exhaustive bilattice commutativity, associativity, distributivity
        ops = (
            lambda x, y: x.and_(y),
            lambda x, y: x.or_(y),
            lambda x, y: x.oplus(y),
            lambda x, y: x.otimes(y),
        )
        for op in ops:
            for a, b in product(BELNAP_VALUES, repeat=2):
                self.assertEqual(op(a, b), op(b, a))
            for a, b, c in product(BELNAP_VALUES, repeat=3):
                self.assertEqual(op(op(a, b), c), op(a, op(b, c)))

        # Conflict-preserving guards never clear CONFLICT via NEITHER
        self.assertEqual(BELNAP_NEITHER.guard_and(BELNAP_CONFLICT), BELNAP_CONFLICT)
        self.assertEqual(BELNAP_NEITHER.guard_or(BELNAP_CONFLICT), BELNAP_CONFLICT)
        self.assertEqual(BELNAP_TRUE.oplus(BELNAP_FALSE), BELNAP_CONFLICT)

    def test_all_four_physical_rayleigh_epistemic_regimes_distinct(self):
        qam = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45, null_conflict_radius=0.55)
        gate = RayleighBelnapGate(qam_gate=qam, min_snr_db=6.0, uncertainty_sigma=3.0)
        t_q0 = QPSK_SYMBOLS["Q0"] * 2.0
        t_q1 = QPSK_SYMBOLS["Q1"] * 2.0

        # 1. TRUE: clean constructive Q0 inside open disk with high SNR & exact quorum
        v_true = gate.evaluate(_make_obs(t_q0 + 0.02 + 0.01j, uncertainty=0.08), expected_symbol="Q0")
        self.assertEqual(v_true.evidence, BELNAP_TRUE)
        self.assertEqual(v_true.status, EpistemicStatus.TRUE)
        self.assertEqual(v_true.evidence.vlmath_status, "supportOnly")
        self.assertEqual(v_true.evidence.to_kleene3_with_conflict(), (Kleene3.TRUE, False))
        self.assertTrue(v_true.admitted)

        # 2. FALSE: (a) clean wrong symbol Q1 when expecting Q0, and (b) clean off-lattice high-SNR
        v_wrong = gate.evaluate(_make_obs(t_q1, uncertainty=0.05), expected_symbol="Q0")
        self.assertEqual(v_wrong.evidence, BELNAP_FALSE)
        self.assertEqual(v_wrong.evidence.refusal_reason(), RefusalReason.REFUTED)
        self.assertEqual(v_wrong.evidence.vlmath_status, "refutationOnly")

        v_off = gate.evaluate(_make_obs(complex(2.0, 0.0), uncertainty=0.05))
        self.assertEqual(v_off.evidence, BELNAP_FALSE)
        self.assertEqual(v_off.evidence.to_kleene3_with_conflict(), (Kleene3.FALSE, False))

        # 3. NEITHER: (a) insufficient quorum, (b) boundary straddle, (c) below SNR floor
        v_lowq = gate.evaluate(_make_obs(t_q0, sources=("tx_a",), uncertainty=0.05))
        self.assertEqual(v_lowq.evidence, BELNAP_NEITHER)
        self.assertEqual(v_lowq.evidence.refusal_reason(), RefusalReason.NEITHER)
        self.assertEqual(v_lowq.evidence.to_kleene3_with_conflict(), (Kleene3.UNKNOWN, False))

        v_straddle = gate.evaluate(_make_obs(t_q0 + 0.42, uncertainty=0.08))
        self.assertEqual(v_straddle.evidence, BELNAP_NEITHER)

        strict_snr_gate = RayleighBelnapGate(qam_gate=qam, min_snr_db=35.0, uncertainty_sigma=3.0)
        v_low_snr = strict_snr_gate.evaluate(_make_obs(t_q0, uncertainty=0.25))
        self.assertEqual(v_low_snr.evidence, BELNAP_NEITHER)

        # 4. CONFLICT: (a) destructive null zone, (b) over-quorum, (c) multi-disk overlap, (d) opposing oplus merge
        v_null = gate.evaluate(_make_obs(complex(0.05, -0.05), uncertainty=0.05))
        self.assertEqual(v_null.evidence, BELNAP_CONFLICT)
        self.assertEqual(v_null.evidence.refusal_reason(), RefusalReason.CONFLICT)
        self.assertEqual(v_null.evidence.to_kleene3_with_conflict(), (Kleene3.UNKNOWN, True))

        v_overq = gate.evaluate(_make_obs(t_q0, sources=("tx_a", "tx_b", "tx_c"), uncertainty=0.05))
        self.assertEqual(v_overq.evidence, BELNAP_CONFLICT)

        # Midpoint between Q0 and Q1 with large radius hits both acceptance disks -> CONFLICT
        midpoint = 0.5 * (t_q0 + t_q1)
        v_multidisk = gate.evaluate(_make_obs(midpoint, uncertainty=1.10))
        self.assertEqual(v_multidisk.evidence, BELNAP_CONFLICT)

        fused = gate.fuse_observations(
            [_make_obs(t_q0, uncertainty=0.05), _make_obs(t_q1, uncertainty=0.05)],
            expected_symbol="Q0",
            combinator="oplus",
        )
        self.assertEqual(fused["fused_evidence"]["status"], "conflict")
        self.assertTrue(fused["fused_evidence"]["conflict"])

    def test_guarded_reversible_triplet_executor_couples_belnap_and_2i(self):
        gate = RayleighBelnapGate(min_snr_db=6.0)
        prog = TwoITripletCompiler.compile(
            2,
            [
                {"op": "MOD120_ADD", "src": 0, "dst": 1},
                {"op": "FEISTEL_2I", "left": 0, "right": 1, "f_kind": "COMMUTATOR", "param": 23},
            ],
        )
        executor = GuardedReversibleTripletExecutor(gate=gate, program=prog)
        t_q0 = QPSK_SYMBOLS["Q0"] * 2.0

        # Admitted on TRUE -> executes forward & proves 0-loss inverse
        ok = executor.execute_guarded(_make_obs(t_q0, uncertainty=0.05), [7, 29], expected_symbol="Q0")
        self.assertTrue(ok.admitted)
        self.assertEqual(ok.epistemic_status, EpistemicStatus.TRUE)
        self.assertIsNone(ok.refusal_reason)
        self.assertNotEqual(ok.output_state, (7, 29))
        self.assertEqual(ok.recovered_state, (7, 29))
        self.assertTrue(ok.exact_zero_loss_verified)

        # Refused on NEITHER -> 0 state mutation, refusal_reason == NEITHER
        nei = executor.execute_guarded(_make_obs(t_q0, sources=("tx_a",), uncertainty=0.05), [7, 29])
        self.assertFalse(nei.admitted)
        self.assertEqual(nei.refusal_reason, RefusalReason.NEITHER)
        self.assertEqual(nei.output_state, (7, 29))

        # Refused on CONFLICT -> 0 state mutation, refusal_reason == CONFLICT
        con = executor.execute_guarded(_make_obs(complex(0.0, 0.0), uncertainty=0.05), [7, 29])
        self.assertFalse(con.admitted)
        self.assertEqual(con.refusal_reason, RefusalReason.CONFLICT)
        self.assertEqual(con.output_state, (7, 29))

        # Refused on FALSE -> 0 state mutation, refusal_reason == REFUTED
        fal = executor.execute_guarded(_make_obs(complex(2.0, 0.0), uncertainty=0.05), [7, 29])
        self.assertFalse(fal.admitted)
        self.assertEqual(fal.refusal_reason, RefusalReason.REFUTED)
        self.assertEqual(fal.output_state, (7, 29))

    def test_capability_entrypoint_rayleigh_belnap_coupled(self):
        t_q0 = QPSK_SYMBOLS["Q0"] * 2.0
        res = run_rayleigh_belnap_gate(
            {
                "observation": {
                    "raw_i": t_q0.real,
                    "raw_q": t_q0.imag,
                    "contributing_sources": ["tx_a", "tx_b"],
                    "uncertainty_radius": 0.05,
                },
                "expected_symbol": "Q0",
                "guarded_triplet_program": {
                    "num_registers": 2,
                    "gates": [
                        {"op": "FEISTEL_2I", "left": 0, "right": 1, "f_kind": "COMMUTATOR", "param": 11}
                    ],
                    "initial_state": [5, 19],
                },
            }
        )
        self.assertEqual(res["status"], "admitted")
        self.assertEqual(res["epistemic_status"], "true")
        self.assertTrue(res["guarded_execution"]["exact_zero_loss_verified"])

    def test_capability_entrypoint_accepts_exact_integer_scaled_thresholds(self):
        """Mathematics: verify integer-scaled thresholds preserve the same gate decision."""
        t_q0 = QPSK_SYMBOLS["Q0"] * 2.0
        payload = {
            "observation": {
                "raw_i": t_q0.real,
                "raw_q": t_q0.imag,
                "contributing_sources": ["tx_a", "tx_b"],
                "uncertainty_radius": 0.05,
            },
            "expected_symbol": "Q0",
            "acceptance_radius_ppm": 450_000,
            "null_conflict_radius_ppm": 550_000,
            "min_snr_millidecibels": 6_000,
            "uncertainty_sigma_milli": 3_000,
        }
        result = run_rayleigh_belnap_gate(payload)
        self.assertEqual(result["status"], "admitted")
        self.assertEqual(result["epistemic_status"], "true")

        invalid = dict(payload)
        invalid["acceptance_radius_ppm"] = 450_000.0
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            run_rayleigh_belnap_gate(invalid)

    def test_capability_manifests_present_and_valid_15_keys(self):
        for fname in (
            "rcpu.reversible-triplet-compiler.capability.json",
            "rcpu.rayleigh-belnap-gate.capability.json",
        ):
            fp = REPO_ROOT / "capabilities" / fname
            self.assertTrue(fp.is_file(), msg=f"missing {fname}")
            env = json.loads(fp.read_text(encoding="utf-8"))
            self.assertEqual(len(env.keys()), 15)
            self.assertEqual(env["schema"], "vl.capability-envelope.v1")
            for art in env["executable_artifacts"]:
                ap = REPO_ROOT / art["path"]
                self.assertTrue(ap.is_file())
                self.assertEqual(hashlib.sha256(ap.read_bytes()).hexdigest(), art["sha256"])


if __name__ == "__main__":
    unittest.main()
