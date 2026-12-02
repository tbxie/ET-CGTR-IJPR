from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple


@dataclass(frozen=True)
class MuxDecision:
    source: str
    linear_mps: float
    angular_radps: float


class CommandMux:
    """Select exactly one controller command before the safety filter."""

    def select(
        self,
        candidates: Mapping[str, Optional[Tuple[float, float]]],
    ) -> MuxDecision:
        active = [
            (source, command)
            for source, command in candidates.items()
            if command is not None
        ]
        if len(active) != 1:
            raise RuntimeError(
                f"cmd_vel mux requires exactly one active source, got {len(active)}"
            )
        source, command = active[0]
        assert command is not None
        return MuxDecision(source, float(command[0]), float(command[1]))
