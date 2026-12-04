"""End-to-end Tier 0 R-CPU demonstration."""

from __future__ import annotations

import json

from .address_space import LocalhostAddressSpace
from .coordinator import RCPUCoordinator
from .qam_gate import QAMRefusalGate, QPSK_SYMBOLS
from .sim_iq import ChannelImpairments, EmitterBurst, SimIQBus


def main() -> None:
    space = LocalhostAddressSpace()
    bus = SimIQBus(noise_std=0.05, seed=7)
    space.mount(bus)
    gate = QAMRefusalGate(expected_quorum=2, acceptance_radius=0.45, null_conflict_radius=0.55)
    coordinator = RCPUCoordinator(gate)

    print("Calibration:", json.dumps(space.calibrate_all(), sort_keys=True))
    scenarios = (
        (1, QPSK_SYMBOLS["Q0"], QPSK_SYMBOLS["Q0"]),
        (2, QPSK_SYMBOLS["Q0"], QPSK_SYMBOLS["Q2"]),
        (3, QPSK_SYMBOLS["Q0"], QPSK_SYMBOLS["Q1"]),
    )
    for tick, left, right in scenarios:
        bus.excite(EmitterBurst("OBSERVER_A", tick, left))
        bus.excite(
            EmitterBurst(
                "OBSERVER_B",
                tick,
                right,
                ChannelImpairments(phase_offset_rad=0.04 if tick == 1 else 0.0),
            )
        )
        observation = bus.observe(tick)
        result = coordinator.process_observation(
            observation,
            target_register="phase_quadrant",
            expected_predecessor=coordinator.high_water_digest,
            expected_generation=coordinator.generation,
        )
        print(
            json.dumps(
                {
                    "tick": tick,
                    "stage": result.stage,
                    "generation": coordinator.generation,
                    "registers": coordinator.registers,
                    "reason": getattr(getattr(result, "decision", None), "reason", None),
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
