from __future__ import annotations

import math
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from rcpu.address_space import PhysicalObservation
from rcpu.channel_est import PilotSample, estimate_channel
from rcpu.coordinator import ReplayRejectedError
from rcpu.qam_gate import DecisionStatus, QAMRefusalGate, QPSK_SYMBOLS
from rcpu.sim_iq import EmitterBurst, SimIQBus
from rcpu.vl_bridge import (
    Tier4CommitReceipt,
    Tier4RefusalReceipt,
    VirtualLayerAuthorityBridge,
    to_ecpu_phase_observation,
)

# Resolve sibling Virtual Layer and E-CPU repositories if present alongside R-CPU-main.
_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_VL_PYTHON = _WORKSPACE_ROOT / "The Virtual Layer" / "python"
_ECPU_ROOT = _WORKSPACE_ROOT / "E-CPU-main"

if _VL_PYTHON.is_dir() and str(_VL_PYTHON) not in sys.path:
    sys.path.insert(0, str(_VL_PYTHON))
if _ECPU_ROOT.is_dir() and str(_ECPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_ECPU_ROOT))

try:
    from vl.authority import (
        AuthorityRefusedError,
        CasQuantumRegister,
        Ed25519QuorumCluster,
        EffectLedger,
        ReceiverHypervisor,
    )
    from vl.canonical import Ed25519Keypair
    from vl.ground import NavigationCostVector
    from vl.signal import SIGNAL8_GROUND, Signal8Backend, SignalPhasorValue
    from vl.triad import EpistemicStatus

    _HAS_VIRTUAL_LAYER = True
except ImportError:
    _HAS_VIRTUAL_LAYER = False

try:
    from mailcpu.observation import PhaseObservation

    _HAS_ECPU = True
except ImportError:
    _HAS_ECPU = False


def _obs(
    sample: complex,
    sources: tuple[str, ...] = ("a", "b"),
    tick: int = 1,
    uncertainty_radius: float = 0.05,
) -> PhysicalObservation:
    return PhysicalObservation(
        domain="sim.iq",
        symbol_tick=tick,
        monotonic_ns=tick + 1,
        raw_i=sample.real,
        raw_q=sample.imag,
        phase_rad=math.atan2(sample.imag, sample.real) if abs(sample) else 0.0,
        magnitude=abs(sample),
        contributing_sources=sources,
        uncertainty_radius=uncertainty_radius,
    )


class StandaloneBridgeContractTests(unittest.TestCase):
    """Prove VirtualLayerAuthorityBridge works with pure structural injection (no VL dependency)."""

    def test_minimal_injected_doubles_admit_and_replay_idempotently(self) -> None:
        class FakeVerdict:
            def __init__(self, decision: str, reason: str, digest: str) -> None:
                self.decision = decision
                self.reason = reason
                self.receipt_digest = digest

        class FakeHypervisor:
            def evaluate(self, **kwargs: Any) -> FakeVerdict:
                if kwargs["epistemic_status"] == "certified_ground":
                    return FakeVerdict("ALLOW", "ok", "v" * 64)
                return FakeVerdict("REFUSE", "uncertified", "r" * 64)

        class FakeLedger:
            def __init__(self) -> None:
                self._committed: dict[str, tuple[Any, Any]] = {}

            def execute_idempotent(self, op_id: str, intent: Any, fn: Any) -> tuple[Any, bool]:
                if op_id in self._committed:
                    prev_intent, prev_res = self._committed[op_id]
                    if prev_intent != intent:
                        raise PermissionError("conflicting intent replay")
                    return prev_res, False
                res = fn()
                self._committed[op_id] = (intent, res)
                return res, True

        class FakeCas:
            def __init__(self) -> None:
                self.epoch = 0
                self.state_digest = "0" * 64

            def cas_advance(
                self, *, expected_epoch: int, expected_state_digest: str, new_state_digest: str
            ) -> int:
                if expected_epoch != self.epoch or expected_state_digest != self.state_digest:
                    raise PermissionError("stale cas")
                self.epoch += 1
                self.state_digest = new_state_digest
                return self.epoch

        bridge = VirtualLayerAuthorityBridge(
            gate=QAMRefusalGate(expected_quorum=2),
            hypervisor=FakeHypervisor(),
            effect_ledger=FakeLedger(),
            cas_register=FakeCas(),
            ground_fingerprint="g" * 64,
        )
        sample = _obs(2.0 * QPSK_SYMBOLS["Q1"], ("a", "b"), tick=1, uncertainty_radius=0.05)

        first = bridge.admit_observation(
            sample,
            target_register="phase_reg",
            epistemic_status="certified_ground",
            cost={"ops": 1},
            expected_epoch=0,
        )
        self.assertIsInstance(first, Tier4CommitReceipt)
        self.assertEqual(first.stage, "committed")
        self.assertTrue(first.executed_now)
        self.assertEqual(first.decoded_symbol, "Q1")
        self.assertEqual(first.signal8_coordinate, 3)
        self.assertEqual(first.epoch, 1)

        # Idempotent retry with the same expected_epoch=0 must succeed even when
        # the injected ledger does not implement .is_committed().
        second = bridge.admit_observation(
            sample,
            target_register="phase_reg",
            epistemic_status="certified_ground",
            cost={"ops": 1},
            expected_epoch=0,
        )
        self.assertIsInstance(second, Tier4CommitReceipt)
        self.assertEqual(second.stage, "replayed_idempotent")
        self.assertFalse(second.executed_now)
        self.assertEqual(second.epoch, 1)

        with self.assertRaises(PermissionError):
            bridge.admit_observation(
                sample,
                target_register="other_reg",
                epistemic_status="certified_ground",
                cost={"ops": 1},
            )

    def test_minimal_ledger_without_intent_check_rejects_cross_register_replay(self) -> None:
        class FakeVerdict:
            def __init__(self, decision: str, reason: str, digest: str) -> None:
                self.decision = decision
                self.reason = reason
                self.receipt_digest = digest

        class FakeHypervisor:
            def evaluate(self, **kwargs: Any) -> FakeVerdict:
                return FakeVerdict("ALLOW", "ok", "v" * 64)

        class MinimalNoIntentCheckLedger:
            """Custom ledger that caches solely by op_id without comparing intent payloads."""

            def __init__(self) -> None:
                self._committed: dict[str, Any] = {}

            def execute_idempotent(self, op_id: str, intent: Any, fn: Any) -> tuple[Any, bool]:
                if op_id in self._committed:
                    return self._committed[op_id], False
                res = fn()
                self._committed[op_id] = res
                return res, True

        class FakeCas:
            def __init__(self) -> None:
                self.epoch = 0
                self.state_digest = "0" * 64

            def cas_advance(
                self, *, expected_epoch: int, expected_state_digest: str, new_state_digest: str
            ) -> int:
                if expected_epoch != self.epoch or expected_state_digest != self.state_digest:
                    raise PermissionError("stale cas")
                self.epoch += 1
                self.state_digest = new_state_digest
                return self.epoch

        ledger = MinimalNoIntentCheckLedger()
        cas = FakeCas()
        bridge = VirtualLayerAuthorityBridge(
            gate=QAMRefusalGate(expected_quorum=2),
            hypervisor=FakeHypervisor(),
            effect_ledger=ledger,
            cas_register=cas,
            ground_fingerprint="g" * 64,
            observer=1,
        )
        sample = _obs(2.0 * QPSK_SYMBOLS["Q1"], ("a", "b"), tick=1, uncertainty_radius=0.05)

        first = bridge.admit_observation(
            sample,
            target_register="phase_reg",
            epistemic_status="certified_ground",
            cost={"ops": 1},
        )
        self.assertIsInstance(first, Tier4CommitReceipt)
        self.assertEqual(bridge.registers, {"phase_reg": "Q1"})

        # Replaying the same observation for a different register against a ledger that
        # skips intent-digest checks must raise ReplayRejectedError without mutating registers.
        with self.assertRaises(ReplayRejectedError):
            bridge.admit_observation(
                sample,
                target_register="hijacked_reg",
                epistemic_status="certified_ground",
                cost={"ops": 1},
            )
        self.assertEqual(bridge.registers, {"phase_reg": "Q1"})

        # Replaying under a different observer (expected signal8_coordinate = (3*3)%8 = 1 != 3)
        # must also raise ReplayRejectedError rather than returning an inconsistent receipt.
        bridge_obs3 = VirtualLayerAuthorityBridge(
            gate=QAMRefusalGate(expected_quorum=2),
            hypervisor=FakeHypervisor(),
            effect_ledger=ledger,
            cas_register=cas,
            ground_fingerprint="g" * 64,
            observer=3,
        )
        with self.assertRaises(ReplayRejectedError):
            bridge_obs3.admit_observation(
                sample,
                target_register="phase_reg",
                epistemic_status="certified_ground",
                cost={"ops": 1},
            )
        self.assertEqual(bridge_obs3.registers, {})

        # Retrying with the original target_register and observer still succeeds idempotently.
        replayed = bridge.admit_observation(
            sample,
            target_register="phase_reg",
            epistemic_status="certified_ground",
            cost={"ops": 1},
        )
        self.assertIsInstance(replayed, Tier4CommitReceipt)
        self.assertFalse(replayed.executed_now)
        self.assertEqual(replayed.target_register, "phase_reg")
        self.assertEqual(bridge.registers, {"phase_reg": "Q1"})

        # Corrupted custom ledger records (non-string target_register=None vs "None", or wrong
        # decoded_symbol) must also be rejected with zero register corruption.
        sample_none = _obs(2.0 * QPSK_SYMBOLS["Q1"], ("a", "b"), tick=2, uncertainty_radius=0.05)
        committed_none = bridge.admit_observation(
            sample_none,
            target_register="None",
            epistemic_status="certified_ground",
            cost={"ops": 1},
        )
        self.assertIsInstance(committed_none, Tier4CommitReceipt)
        assert isinstance(committed_none, Tier4CommitReceipt)
        ledger._committed[committed_none.operation_id]["target_register"] = None
        with self.assertRaises(ReplayRejectedError):
            bridge.admit_observation(
                sample_none,
                target_register="None",
                epistemic_status="certified_ground",
                cost={"ops": 1},
            )
        ledger._committed[committed_none.operation_id]["target_register"] = "None"
        ledger._committed[committed_none.operation_id]["decoded_symbol"] = "Q3"
        with self.assertRaises(ReplayRejectedError):
            bridge.admit_observation(
                sample_none,
                target_register="None",
                epistemic_status="certified_ground",
                cost={"ops": 1},
            )
        self.assertEqual(bridge.registers, {"phase_reg": "Q1", "None": "Q1"})

    def test_refusal_receipts_capture_atomic_cas_snapshot_under_concurrent_commit(self) -> None:
        class FakeVerdict:
            def __init__(self, decision: str, reason: str, digest: str) -> None:
                self.decision = decision
                self.reason = reason
                self.receipt_digest = digest

        class FakeHypervisor:
            def evaluate(self, **kwargs: Any) -> FakeVerdict:
                if kwargs["epistemic_status"] == "certified_ground":
                    return FakeVerdict("ALLOW", "ok", "v" * 64)
                return FakeVerdict("REFUSE", "uncertified", "r" * 64)

        class FakeLedger:
            def __init__(self) -> None:
                self._committed: dict[str, Any] = {}

            def execute_idempotent(self, op_id: str, intent: Any, fn: Any) -> tuple[Any, bool]:
                if op_id in self._committed:
                    return self._committed[op_id], False
                res = fn()
                self._committed[op_id] = res
                return res, True

        class SlowTwoStepCas:
            """Splits epoch and state_digest updates across a window to expose torn reads."""

            def __init__(self) -> None:
                self.epoch = 0
                self.state_digest = "epoch-0"
                self.mid_commit = threading.Event()
                self.release_commit = threading.Event()

            def cas_advance(
                self, *, expected_epoch: int, expected_state_digest: str, new_state_digest: str
            ) -> int:
                if expected_epoch != self.epoch or expected_state_digest != self.state_digest:
                    raise PermissionError("stale cas")
                self.epoch += 1
                self.mid_commit.set()
                self.release_commit.wait(timeout=1.0)
                self.state_digest = f"epoch-{self.epoch}"
                return self.epoch

        class FakePhasor:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class MismatchSignalBackend:
            def __init__(self, mode: str) -> None:
                self.mode = mode

            def observe_symbol(self, phasor: Any) -> int:
                if self.mode == "raise":
                    raise ValueError("ambiguous sector")
                return 7  # mismatch against Q0 (expected coord 1)

        scenarios = [
            (
                "signal_gate_refused",
                "signal_gate_refused",
                "",
                None,
                _obs(0j, ("a", "b"), tick=10, uncertainty_radius=0.05),
                {"epistemic_status": "certified_ground"},
            ),
            (
                "signal8_refused_components",
                "signal8_refused",
                "phase_error_bound",
                None,
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=11, uncertainty_radius=0.0),
                {"epistemic_status": "certified_ground"},
            ),
            (
                "signal8_refused_backend_error",
                "signal8_refused",
                "signal8_ambiguous",
                "raise",
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=12, uncertainty_radius=0.05),
                {"epistemic_status": "certified_ground"},
            ),
            (
                "signal8_refused_coord_mismatch",
                "signal8_refused",
                "signal8_coordinate_mismatch",
                "mismatch",
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=13, uncertainty_radius=0.05),
                {"epistemic_status": "certified_ground"},
            ),
            (
                "hypervisor_refused",
                "hypervisor_refused",
                "REFUSE",
                None,
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=14, uncertainty_radius=0.05),
                {"epistemic_status": "fitted"},
            ),
        ]

        for name, expected_stage, expected_reason_substr, backend_mode, refusal_obs, extra_kwargs in scenarios:
            with self.subTest(scenario=name):
                cas = SlowTwoStepCas()
                # For backend scenarios, only trigger backend failure on the refusal thread;
                # commit thread uses Q3 (coord 7) which matches MismatchSignalBackend("mismatch").
                backend = (
                    MismatchSignalBackend(backend_mode) if backend_mode == "mismatch" else None
                )
                bridge = VirtualLayerAuthorityBridge(
                    gate=QAMRefusalGate(expected_quorum=2),
                    hypervisor=FakeHypervisor(),
                    effect_ledger=FakeLedger(),
                    cas_register=cas,
                    ground_fingerprint="g" * 64,
                    signal_phasor_type=FakePhasor if backend is not None else None,
                    signal_backend=backend,
                )
                commit_obs = _obs(
                    2.0 * QPSK_SYMBOLS["Q3"], ("a", "b"), tick=1, uncertainty_radius=0.05
                )

                commit_result: list[Any] = []
                refusal_result: list[Any] = []
                refusal_entered = threading.Event()
                refusal_done = threading.Event()

                def do_commit() -> None:
                    commit_result.append(
                        bridge.admit_observation(
                            commit_obs,
                            target_register="r_ok",
                            epistemic_status="certified_ground",
                            cost={"ops": 1},
                        )
                    )

                def do_refusal() -> None:
                    self.assertTrue(cas.mid_commit.wait(timeout=2.0))
                    if backend_mode == "raise":
                        bridge.signal_phasor_type = FakePhasor
                        bridge.signal_backend = MismatchSignalBackend("raise")
                    refusal_entered.set()
                    refusal_result.append(
                        bridge.admit_observation(
                            refusal_obs,
                            target_register="r_bad",
                            cost={"ops": 1},
                            **extra_kwargs,
                        )
                    )
                    refusal_done.set()

                t_commit = threading.Thread(target=do_commit)
                t_refusal = threading.Thread(target=do_refusal)
                t_commit.start()
                t_refusal.start()
                self.assertTrue(cas.mid_commit.wait(timeout=2.0))
                self.assertTrue(refusal_entered.wait(timeout=2.0))
                # Refusal must remain blocked on bridge._lock while commit is mid-flight,
                # proving it cannot read the torn (epoch=1, state_digest="epoch-0") pair.
                self.assertFalse(refusal_done.wait(timeout=0.05))
                cas.release_commit.set()
                t_commit.join(timeout=3.0)
                t_refusal.join(timeout=3.0)

                self.assertEqual(len(commit_result), 1)
                self.assertIsInstance(commit_result[0], Tier4CommitReceipt)
                self.assertEqual(len(refusal_result), 1)
                refusal = refusal_result[0]
                self.assertIsInstance(refusal, Tier4RefusalReceipt)
                self.assertEqual(refusal.stage, expected_stage)
                if expected_reason_substr:
                    self.assertIn(expected_reason_substr, refusal.reason)
                # Must never observe torn (epoch=1, state_digest="epoch-0").
                self.assertEqual(refusal.pinned_state_digest, f"epoch-{refusal.pinned_epoch}")
                self.assertEqual(refusal.pinned_epoch, 1)


@unittest.skipUnless(_HAS_VIRTUAL_LAYER, "sibling The Virtual Layer python package not available")
class RealVirtualLayerIntegrationTests(unittest.TestCase):
    def _make_bridge(
        self,
        wal_path: Path,
        *,
        observer: int = 1,
        with_quorum: bool = True,
        acceptance_radius: float = 0.45,
        admitted_grounds: set[str] | None = None,
    ) -> tuple[VirtualLayerAuthorityBridge, EffectLedger, CasQuantumRegister]:
        fp = SIGNAL8_GROUND.fingerprint
        hypervisor = ReceiverHypervisor(
            cost_ceiling=NavigationCostVector(
                latency_ms=100.0,
                compute_ops=1000.0,
                bytes_moved=4096.0,
                verification_ops=100.0,
                probe_count=10.0,
            ),
            admitted_ground_fingerprints={fp} if admitted_grounds is None else admitted_grounds,
        )
        ledger = EffectLedger(wal_path)
        cas = CasQuantumRegister()
        quorum = None
        if with_quorum:
            signers = {
                "auth-1": Ed25519Keypair.from_seed(bytes([1] * 32)),
                "auth-2": Ed25519Keypair.from_seed(bytes([2] * 32)),
                "auth-3": Ed25519Keypair.from_seed(bytes([3] * 32)),
            }
            quorum = Ed25519QuorumCluster("rcpu.tier4.test", signers)
        bridge = VirtualLayerAuthorityBridge(
            gate=QAMRefusalGate(expected_quorum=2, acceptance_radius=acceptance_radius),
            hypervisor=hypervisor,
            effect_ledger=ledger,
            cas_register=cas,
            ground_fingerprint=fp,
            lineage_id="rcpu.tier4.test",
            quorum=quorum,
            signal_phasor_type=SignalPhasorValue,
            signal_backend=Signal8Backend(),
            observer=observer,
        )
        return bridge, ledger, cas

    def test_end_to_end_sim_pilot_equalization_into_vl_authority_and_ed25519_quorum(self) -> None:
        bus = SimIQBus(medium_gain=0.75, medium_phase_rad=0.95, noise_std=0.015, seed=55)
        pilots = []
        for tick, label in enumerate(("Q0", "Q1", "Q2", "Q3")):
            sym = QPSK_SYMBOLS[label]
            bus.excite(EmitterBurst("emitter-a", tick, sym))
            bus.excite(EmitterBurst("emitter-b", tick, sym))
            pilots.append(PilotSample(2.0 * sym, bus.observe(tick)))
        est = estimate_channel(pilots)

        bus.excite(EmitterBurst("emitter-a", 4, QPSK_SYMBOLS["Q3"]))
        bus.excite(EmitterBurst("emitter-b", 4, QPSK_SYMBOLS["Q3"]))
        eq_obs = est.equalize(bus.observe(4))

        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "effect_wal.jsonl"
            bridge, _, cas = self._make_bridge(wal_path, observer=1, with_quorum=True)
            receipt = bridge.admit_observation(
                eq_obs,
                target_register="phase_out",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=NavigationCostVector(latency_ms=2.0, compute_ops=50.0),
            )
            self.assertIsInstance(receipt, Tier4CommitReceipt)
            self.assertEqual(receipt.stage, "committed")
            self.assertTrue(receipt.executed_now)
            self.assertEqual(receipt.decoded_symbol, "Q3")
            self.assertEqual(receipt.signal8_coordinate, 7)
            self.assertEqual(receipt.epoch, 1)
            self.assertEqual(cas.epoch, 1)
            self.assertEqual(cas.state_digest, receipt.state_digest)
            self.assertIsNotNone(receipt.quorum_certificate_digest)
            self.assertEqual(receipt.quorum_certificate["quorum_size"], 2)
            self.assertEqual(len(receipt.quorum_certificate["votes"]), 2)

            # Simulate process restart with a fresh EffectLedger reading the SAME WAL on disk!
            bridge2, _, cas2 = self._make_bridge(wal_path, observer=1, with_quorum=True)
            replayed = bridge2.admit_observation(
                eq_obs,
                target_register="phase_out",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=NavigationCostVector(latency_ms=2.0, compute_ops=50.0),
            )
            self.assertIsInstance(replayed, Tier4CommitReceipt)
            self.assertEqual(replayed.stage, "replayed_idempotent")
            self.assertFalse(replayed.executed_now)
            self.assertEqual(replayed.state_digest, receipt.state_digest)
            self.assertEqual(cas2.epoch, 0)  # effect was NOT re-executed on disk replay!

            # Replaying the SAME observation for a DIFFERENT register must fail durably!
            with self.assertRaises(AuthorityRefusedError):
                bridge2.admit_observation(
                    eq_obs,
                    target_register="hijacked_register",
                    epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                    cost=NavigationCostVector(latency_ms=2.0, compute_ops=50.0),
                )

    def test_observer_covariant_signal8_coordinates_for_non_unit_observers(self) -> None:
        for observer, expected_q0_coord in ((1, 1), (3, 3), (5, 5), (7, 7)):
            with tempfile.TemporaryDirectory() as tmp:
                bridge, _, _ = self._make_bridge(
                    Path(tmp) / "wal.jsonl", observer=observer, with_quorum=False
                )
                obs = _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=1, uncertainty_radius=0.05)
                receipt = bridge.admit_observation(
                    obs,
                    target_register="reg",
                    epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                    cost=NavigationCostVector(),
                )
                self.assertIsInstance(receipt, Tier4CommitReceipt)
                self.assertEqual(receipt.signal8_coordinate, expected_q0_coord)

    def test_refusal_paths_leave_cas_and_wal_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "wal.jsonl"
            bridge, _, cas = self._make_bridge(wal_path, with_quorum=True)
            cost = NavigationCostVector(latency_ms=1.0)

            # 1. Signal gate refusal (destructive null)
            r_null = bridge.admit_observation(
                _obs(0j, ("a", "b"), tick=1, uncertainty_radius=0.05),
                target_register="r",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=cost,
            )
            self.assertIsInstance(r_null, Tier4RefusalReceipt)
            self.assertEqual(r_null.stage, "signal_gate_refused")

            # 2. Signal8 Voronoi sector ambiguity (explicit phase_error_bound >= pi/8)
            r_ambig = bridge.admit_observation(
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=2, uncertainty_radius=0.05),
                target_register="r",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=cost,
                phase_error_bound=math.pi / 6.0,
            )
            self.assertIsInstance(r_ambig, Tier4RefusalReceipt)
            self.assertEqual(r_ambig.stage, "signal8_refused")

            # 3. Hypervisor epistemic refusal (FITTED != CERTIFIED_GROUND)
            r_fitted = bridge.admit_observation(
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=3, uncertainty_radius=0.05),
                target_register="r",
                epistemic_status=EpistemicStatus.FITTED,
                cost=cost,
            )
            self.assertIsInstance(r_fitted, Tier4RefusalReceipt)
            self.assertEqual(r_fitted.stage, "hypervisor_refused")
            self.assertIn("REFUSE", r_fitted.reason)

            # 4. Hypervisor cost ceiling refusal
            r_cost = bridge.admit_observation(
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=4, uncertainty_radius=0.05),
                target_register="r",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=NavigationCostVector(latency_ms=999.0),
            )
            self.assertIsInstance(r_cost, Tier4RefusalReceipt)
            self.assertEqual(r_cost.stage, "hypervisor_refused")

            # 5. Hypervisor ambiguous margin -> ESCALATE -> refused
            r_esc = bridge.admit_observation(
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=5, uncertainty_radius=0.05),
                target_register="r",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=cost,
                ambiguous_margin=True,
            )
            self.assertIsInstance(r_esc, Tier4RefusalReceipt)
            self.assertEqual(r_esc.stage, "hypervisor_refused")
            self.assertIn("ESCALATE", r_esc.reason)

            # 6. Foreign ground fingerprint refusal
            bridge_foreign, _, _ = self._make_bridge(
                Path(tmp) / "wal_foreign.jsonl",
                admitted_grounds={"other-ground-fingerprint"},
            )
            r_foreign = bridge_foreign.admit_observation(
                _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=6, uncertainty_radius=0.05),
                target_register="r",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=cost,
            )
            self.assertIsInstance(r_foreign, Tier4RefusalReceipt)
            self.assertEqual(r_foreign.stage, "hypervisor_refused")

            # None of the refusals advanced CAS or wrote WAL records!
            self.assertEqual(cas.epoch, 0)
            self.assertFalse(wal_path.exists())

    def test_stale_cas_predecessor_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "wal.jsonl"
            bridge, _, cas = self._make_bridge(wal_path, with_quorum=True)
            with self.assertRaises(AuthorityRefusedError):
                bridge.admit_observation(
                    _obs(2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=1, uncertainty_radius=0.05),
                    target_register="r",
                    epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                    cost=NavigationCostVector(),
                    expected_epoch=99,
                )
            self.assertEqual(cas.epoch, 0)
            self.assertFalse(wal_path.exists())

    def test_concurrent_admission_serializes_cas_with_zero_stranded_wal_intents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "concurrent_wal.jsonl"
            bridge, _, cas = self._make_bridge(wal_path, with_quorum=True)
            barrier = threading.Barrier(8)
            committed_count = 0
            refused_count = 0
            count_lock = threading.Lock()

            def worker(idx: int) -> None:
                nonlocal committed_count, refused_count
                obs = _obs(
                    2.0 * QPSK_SYMBOLS["Q0"], ("a", "b"), tick=idx + 1, uncertainty_radius=0.05
                )
                barrier.wait()
                try:
                    rc = bridge.admit_observation(
                        obs,
                        target_register=f"r{idx}",
                        epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                        cost=NavigationCostVector(),
                        expected_epoch=0,
                    )
                    self.assertIsInstance(rc, Tier4CommitReceipt)
                    with count_lock:
                        committed_count += 1
                except AuthorityRefusedError:
                    with count_lock:
                        refused_count += 1

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            self.assertEqual(committed_count, 1)
            self.assertEqual(refused_count, 7)
            self.assertEqual(cas.epoch, 1)
            lines = wal_path.read_text(encoding="utf-8").strip().splitlines()
            intents = sum(1 for line in lines if '"INTENT"' in line)
            commits = sum(1 for line in lines if '"COMMIT"' in line)
            self.assertEqual(intents, 1)
            self.assertEqual(commits, 1)

    def test_invalid_quorum_args_refused_before_wal_and_receipt_cert_is_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "quorum_wal.jsonl"
            bridge, _, cas = self._make_bridge(wal_path, with_quorum=True)
            obs = _obs(2.0 * QPSK_SYMBOLS["Q1"], ("a", "b"), tick=1, uncertainty_radius=0.05)

            # Insufficient voters -> AuthorityRefusedError with ZERO WAL writes.
            with self.assertRaises(AuthorityRefusedError):
                bridge.admit_observation(
                    obs,
                    target_register="r",
                    epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                    cost=NavigationCostVector(),
                    participating_voters=["auth-1"],
                )
            # Unknown proposer -> AuthorityRefusedError with ZERO WAL writes.
            with self.assertRaises(AuthorityRefusedError):
                bridge.admit_observation(
                    obs,
                    target_register="r",
                    epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                    cost=NavigationCostVector(),
                    proposer_id="rogue-node",
                )
            self.assertEqual(cas.epoch, 0)
            self.assertFalse(wal_path.exists())

            # Valid commit produces a deeply immutable quorum certificate.
            rc = bridge.admit_observation(
                obs,
                target_register="r",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=NavigationCostVector(),
            )
            self.assertIsInstance(rc, Tier4CommitReceipt)
            assert rc.quorum_certificate is not None
            with self.assertRaises(TypeError):
                rc.quorum_certificate["quorum_size"] = 999  # type: ignore[index]

    def test_wal_crash_recovery_with_preexisting_uncommitted_intent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "crash_wal.jsonl"
            bridge1, ledger1, cas1 = self._make_bridge(wal_path, with_quorum=True)
            obs = _obs(2.0 * QPSK_SYMBOLS["Q2"], ("a", "b"), tick=1, uncertainty_radius=0.05)

            # Inject a crash right inside cas_advance on attempt 1 so EffectLedger writes
            # INTENT to disk without COMMIT.
            original_cas_advance = cas1.cas_advance

            def crash_once(**kwargs: Any) -> int:
                raise RuntimeError("simulated power loss after WAL INTENT")

            cas1.cas_advance = crash_once  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                bridge1.admit_observation(
                    obs,
                    target_register="recovered_reg",
                    epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                    cost=NavigationCostVector(latency_ms=1.0),
                )
            cas1.cas_advance = original_cas_advance  # type: ignore[method-assign]

            lines = wal_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('"INTENT"', lines[0])

            # Restart with fresh bridge reading the crashed WAL: conflicting register must fail,
            # while retrying the exact same intent must complete and persist COMMIT.
            bridge2, _, cas2 = self._make_bridge(wal_path, with_quorum=True)
            with self.assertRaises(AuthorityRefusedError):
                bridge2.admit_observation(
                    obs,
                    target_register="different_reg",
                    epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                    cost=NavigationCostVector(latency_ms=1.0),
                )
            recovered = bridge2.admit_observation(
                obs,
                target_register="recovered_reg",
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=NavigationCostVector(latency_ms=1.0),
            )
            self.assertIsInstance(recovered, Tier4CommitReceipt)
            self.assertTrue(recovered.executed_now)
            self.assertEqual(cas2.epoch, 1)
            self.assertEqual(bridge2.registers["recovered_reg"], "Q2")


@unittest.skipUnless(_HAS_ECPU, "sibling E-CPU mailcpu package not available")
class RealECPUProjectionTests(unittest.TestCase):
    def test_authorized_qpsk_projects_to_valid_ecpu_phase_observation(self) -> None:
        gate = QAMRefusalGate(expected_quorum=2)
        for tick, (label, expected_quad) in enumerate(
            (("Q0", 0), ("Q1", 1), ("Q2", 2), ("Q3", 3)), start=1
        ):
            obs = _obs(2.0 * QPSK_SYMBOLS[label], ("a", "b"), tick=tick, uncertainty_radius=0.05)
            dec = gate.evaluate(obs)
            self.assertEqual(dec.status, DecisionStatus.AUTHORIZED)

            ecpu_obs = to_ecpu_phase_observation(obs, dec, PhaseObservation)
            self.assertEqual(ecpu_obs.phase_quadrant, expected_quad)
            self.assertEqual(ecpu_obs.logical_time, tick)
            self.assertEqual(ecpu_obs.source, "sim.iq")
            self.assertEqual(ecpu_obs.register_values()["phase_quadrant"], expected_quad)
            # Round-trip through E-CPU's canonical payload codec
            rebuilt = PhaseObservation.from_payload(ecpu_obs.to_payload())
            self.assertEqual(rebuilt, ecpu_obs)

    def test_refused_decision_cannot_project_to_ecpu(self) -> None:
        gate = QAMRefusalGate(expected_quorum=2)
        obs = _obs(0j, ("a", "b"), tick=1, uncertainty_radius=0.05)
        dec = gate.evaluate(obs)
        self.assertEqual(dec.status, DecisionStatus.CONFLICT)
        with self.assertRaises(ValueError):
            to_ecpu_phase_observation(obs, dec, PhaseObservation)


if __name__ == "__main__":
    unittest.main()
