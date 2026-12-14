"""Korak agentske petlje i memorija (istorija koraka)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Step:
    """Jedan (Thought, Action, Observation) ciklus."""

    thought: str
    action: dict[str, Any] | None  # {"name": str, "args": dict} ili None
    observation: str | None
    tool_ok: bool | None = None  # da li je poziv prošao validaciju i izvršavanje
    parse_error: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    ts: float = field(default_factory=time.time)


@dataclass
class Memory:
    """Lista koraka sa ograničenjem dužine opservacije.

    Namerno minimalno: dugačke opservacije se skraćuju. Sažimanje istorije
    pomoću LLM-a nije implementirano jer ne spada u predmet merenja rada
    (zadaci su kratki i staju u kontekst prozor).
    """

    max_observation_chars: int = 2000
    steps: list[Step] = field(default_factory=list)

    def add(self, step: Step) -> None:
        if step.observation and len(step.observation) > self.max_observation_chars:
            step.observation = step.observation[: self.max_observation_chars] + " …[skraćeno]"
        self.steps.append(step)

    def __len__(self) -> int:
        return len(self.steps)
