"""R-CPU: Real-Substrate Localhost Virtual Machine."""

from .address_space import AddressDomain, LocalhostAddressSpace, PhysicalObservation
from .coordinator import (
    CommitReceipt,
    LineageRecord,
    RCPUCoordinator,
    RefusalReceipt,
    RollbackRejectedError,
)
from .qam_gate import DecisionStatus, GateDecision, QAMRefusalGate, QPSK_SYMBOLS
from .sim_iq import ChannelImpairments, EmitterBurst, SimIQBus

__all__ = [
    "AddressDomain",
    "ChannelImpairments",
    "CommitReceipt",
    "DecisionStatus",
    "EmitterBurst",
    "GateDecision",
    "LineageRecord",
    "LocalhostAddressSpace",
    "PhysicalObservation",
    "QAMRefusalGate",
    "QPSK_SYMBOLS",
    "RCPUCoordinator",
    "RefusalReceipt",
    "RollbackRejectedError",
    "SimIQBus",
]
