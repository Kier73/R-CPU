"""End-to-end Tier 0 R-CPU demonstration: superposition, conflict refusal, and lineage."""

from __future__ import annotations

import json
from rcpu import (
    ChannelImpairments,
    EmitterBurst,
    LocalhostAddressSpace,
    QAMRefusalGate,
    QPSK_SYMBOLS,
    RCPUCoordinator,
    SimIQBus,
)


def main() -> None:
    space = LocalhostAddressSpace()
    bus = SimIQBus(noise_std=0.05, seed=7)
    space.mount(bus)

    gate = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45, null_conflict_radius=0.55)
    coord = RCPUCoordinator(gate)

    print("1. Calibration:", json.dumps(space.calibrate_all()))

    # Tick 1: Constructive agreement (both observers emit Q0)
    bus.excite(EmitterBurst("OBSERVER_A", 1, QPSK_SYMBOLS["Q0"]))
    bus.excite(EmitterBurst("OBSERVER_B", 1, QPSK_SYMBOLS["Q0"], ChannelImpairments(phase_offset_rad=0.04)))
    obs1 = bus.observe(1)
    res1 = coord.process_observation(obs1, target_register="phase_quadrant")
    print(f"2. Tick 1 (Constructive Q0+Q0): stage={res1.stage}, gen={coord.generation}, regs={coord.registers}")

    # Tick 2: Destructive conflict (OBSERVER_A emits Q0, OBSERVER_B emits Q2 = -Q0)
    bus.excite(EmitterBurst("OBSERVER_A", 2, QPSK_SYMBOLS["Q0"]))
    bus.excite(EmitterBurst("OBSERVER_B", 2, QPSK_SYMBOLS["Q2"]))
    obs2 = bus.observe(2)
    res2 = coord.process_observation(obs2, target_register="phase_quadrant")
    print(
        f"3. Tick 2 (Destructive Q0+Q2): stage={res2.stage}, reason={res2.decision.reason}, "
        f"gen={coord.generation}, regs={coord.registers}"
    )

    # Tick 3: Guard-band off-lattice refusal (Q0 + Q1 cancel I-axis, landing on +j axis)
    bus.excite(EmitterBurst("OBSERVER_A", 3, QPSK_SYMBOLS["Q0"]))
    bus.excite(EmitterBurst("OBSERVER_B", 3, QPSK_SYMBOLS["Q1"]))
    obs3 = bus.observe(3)
    res3 = coord.process_observation(obs3, target_register="phase_quadrant")
    print(
        f"4. Tick 3 (Off-lattice Q0+Q1): stage={res3.stage}, reason={res3.decision.reason}, "
        f"gen={coord.generation}, regs={coord.registers}"
    )


if __name__ == "__main__":
    main()
