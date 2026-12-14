"""R-CPU: a physical-signal substrate with evidence-gated state transitions."""

from .acoustic import (
    DEFAULT_PILOT_PREAMBLE,
    AcousticCaptureError,
    AcousticCaptureSubstrate,
    AcousticFrameConfig,
    DemodulatedSymbol,
    capture_live_acoustic_loopback,
    demodulate_qpsk_wav,
    demodulate_symbol_window,
    find_frame_start,
    generate_framed_qpsk_samples,
    generate_framed_qpsk_wav,
    list_audio_devices,
    load_acoustic_wav_substrate,
    read_mono_wav,
    simulate_acoustic_channel,
    write_mono_wav,
)
from .address_space import AddressDomain, LocalhostAddressSpace, PhysicalObservation
from .channel_est import (
    ChannelEstimate,
    ChannelEstimationError,
    PilotChannelTracker,
    PilotSample,
    estimate_channel,
)
from .coordinator import (
    CommitReceipt, LineageRecord, RCPUCoordinator, RefusalReceipt,
    ReplayRejectedError, RollbackRejectedError,
)
from .m17_fec import (
    GOLAY_DECODE_MATRIX,
    GOLAY_ENCODE_MATRIX,
    M17_GOLAY_MIN_MARGIN,
    M17_SYNC_PKT,
    RRC_TAPS_10,
    complex_to_soft_dibit,
    demodulate_rrc_48khz_loopback,
    encode_golay_to_qpsk_burst,
    golay24_chase2_sdecode,
    golay24_encode,
    golay24_hard_decode,
    m17_interleave_index,
    synthesize_rrc_48khz_wav,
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
from .vl_bridge import (
    QPSK_TO_QUADRANT,
    Tier4CommitReceipt,
    Tier4RefusalReceipt,
    VirtualLayerAuthorityBridge,
    to_ecpu_phase_observation,
)

__all__ = [
    "AcousticCaptureError", "AcousticCaptureSubstrate", "AcousticFrameConfig",
    "AddressDomain", "ChannelEstimate", "ChannelEstimationError",
    "ChannelImpairments", "CommitReceipt", "DEFAULT_PILOT_PREAMBLE",
    "DecisionStatus", "DemodulatedSymbol",
    "EmitterBurst", "GateDecision", "LineageRecord", "LocalhostAddressSpace",
    "PhysicalObservation", "PilotChannelTracker", "PilotSample",
    "QAMRefusalGate", "QPSK_SYMBOLS", "QPSK_TO_QUADRANT", "QPSK_TO_SIGNAL8",
    "RCPUCoordinator", "ReplayRejectedError", "RefusalReceipt",
    "RollbackRejectedError", "Signal8Components", "SimIQBus",
    "Tier4CommitReceipt", "Tier4RefusalReceipt", "VirtualLayerAuthorityBridge",
    "capture_live_acoustic_loopback", "demodulate_qpsk_wav",
    "demodulate_symbol_window", "estimate_channel", "find_frame_start",
    "generate_framed_qpsk_samples", "generate_framed_qpsk_wav",
    "list_audio_devices", "load_acoustic_wav_substrate",
    "qpsk_symbol_to_signal8_coordinate", "read_mono_wav", "signal8_components",
    "signal8_coordinate_to_qpsk_symbol", "simulate_acoustic_channel",
    "to_ecpu_phase_observation", "write_mono_wav",
    "ChannelDescriptor", "FeatureFlag",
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
    "GOLAY_DECODE_MATRIX", "GOLAY_ENCODE_MATRIX", "M17_GOLAY_MIN_MARGIN",
    "M17_SYNC_PKT", "RRC_TAPS_10", "complex_to_soft_dibit",
    "demodulate_rrc_48khz_loopback", "encode_golay_to_qpsk_burst",
    "golay24_chase2_sdecode", "golay24_encode", "golay24_hard_decode",
    "m17_interleave_index", "synthesize_rrc_48khz_wav",
]
