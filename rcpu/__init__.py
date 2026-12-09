"""R-CPU: a physical-signal substrate with evidence-gated state transitions."""

from .address_space import AddressDomain, LocalhostAddressSpace, PhysicalObservation
from .coordinator import (
    CommitReceipt, LineageRecord, RCPUCoordinator, RefusalReceipt,
    ReplayRejectedError, RollbackRejectedError,
)
from .qam_gate import DecisionStatus, GateDecision, QAMRefusalGate, QPSK_SYMBOLS
from .signal8 import (
    QPSK_TO_SIGNAL8, Signal8Components, qpsk_symbol_to_signal8_coordinate,
    signal8_components, signal8_coordinate_to_qpsk_symbol,
)
from .sim_iq import ChannelImpairments, EmitterBurst, SimIQBus
from .psa import (
    ChannelDescriptor, FeatureFlag, FeatureFrame, SparseCoupling, StaleFrameError,
    StateBlock, TimedScalarSample, diff, dot, encode_scalar_window, energy, leak,
    mac, q16_16_add, q16_16_dot, q16_16_from_float, q16_16_mac,
    q16_16_mul, q16_16_sub, q16_16_to_float, validate_frame_freshness,
)
from .triplet import (
    DriftContract, ExecutionStep, ExecutionTrace, PhaseClock, PhaseSnapshot,
    Quaternion, PairReturnAssessment, ReturnAssessment, ReturnStatus, TripletInstruction,
    TripletInterpreter, TwoIElement, VibrationInnovation, assess_return,
    derive_innovation, estimate_local_amplification,
    estimate_feistel_round_amplification, assess_pair_return, feistel_inverse,
    feistel_round, quaternion_pair_to_iq, two_i_group,
    two_i_multiplication_table, derive_innovation_from_feature_frame,
    TwoIInstruction, TwoIExecutionStep, TwoIExecutionTrace, TwoIInterpreter,
    TwoIBranchInstruction, TwoIBranchEvaluation, TwoIBranchExecutionTrace,
    TwoIBranchProgram, QuaternionMetric, QuaternionOpcode, ProgramInstruction,
    TripletProgram, BranchAmbiguityError,
)

from .thermal import (
    CaptureSample, ThermalCapture, ThermalPoint, ThermalRCEvaluation,
    ThermalWindowBatch, ThermalZoneReading, capture_passive_session,
    cpu_busy_fraction, encode_thermal_windows, fit_thermal_rc_baseline,
    read_capture, read_cpu_counters, thermal_points, write_capture,
)

__all__ = [
    "AddressDomain", "ChannelImpairments", "CommitReceipt", "DecisionStatus",
    "EmitterBurst", "GateDecision", "LineageRecord", "LocalhostAddressSpace",
    "PhysicalObservation", "QAMRefusalGate", "QPSK_SYMBOLS", "QPSK_TO_SIGNAL8",
    "RCPUCoordinator", "ReplayRejectedError", "RefusalReceipt",
    "RollbackRejectedError", "Signal8Components", "SimIQBus",
    "qpsk_symbol_to_signal8_coordinate", "signal8_components",
    "signal8_coordinate_to_qpsk_symbol", "ChannelDescriptor", "FeatureFlag",
    "FeatureFrame", "SparseCoupling", "StaleFrameError", "StateBlock",
    "TimedScalarSample", "diff", "dot", "encode_scalar_window", "energy",
    "leak", "mac", "q16_16_add", "q16_16_dot", "q16_16_from_float",
    "q16_16_mac", "q16_16_mul", "q16_16_sub", "q16_16_to_float",
    "validate_frame_freshness", "DriftContract", "ExecutionStep",
    "ExecutionTrace", "PhaseClock", "PhaseSnapshot", "Quaternion",
    "PairReturnAssessment", "ReturnAssessment", "ReturnStatus", "TripletInstruction",
    "TripletInterpreter", "TwoIElement", "VibrationInnovation",
    "assess_return", "assess_pair_return", "derive_innovation",
    "estimate_local_amplification", "estimate_feistel_round_amplification",
    "feistel_inverse", "feistel_round", "quaternion_pair_to_iq",
    "two_i_group", "two_i_multiplication_table",
    "derive_innovation_from_feature_frame", "TwoIInstruction",
    "TwoIExecutionStep", "TwoIExecutionTrace", "TwoIInterpreter",
    "TwoIBranchInstruction", "TwoIBranchEvaluation", "TwoIBranchExecutionTrace",
    "TwoIBranchProgram", "QuaternionMetric", "QuaternionOpcode",
    "ProgramInstruction", "TripletProgram",
    "BranchAmbiguityError", "CaptureSample",
    "ThermalCapture", "ThermalPoint", "ThermalRCEvaluation",
    "ThermalWindowBatch", "ThermalZoneReading", "capture_passive_session",
    "cpu_busy_fraction", "encode_thermal_windows", "fit_thermal_rc_baseline",
    "read_capture", "read_cpu_counters", "thermal_points", "write_capture",
]
