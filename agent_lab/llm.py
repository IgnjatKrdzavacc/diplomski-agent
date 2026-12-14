"""Tanak, provajder-agnostičan LLM wrapper (korak 1 iz plana izrade).

Cilj je da ostatak sistema zavisi samo od interfejsa ``LLMClient``:
poruke unutra, tekst + broj tokena napolje. Time se (a) izbegava vezivanje
za jednog provajdera i (b) omogućava deterministično testiranje agentske
petlje pomoću ``MockLLM`` bez ijednog API poziva.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Message:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def __iadd__(self, other: "Usage") -> "Usage":
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls
        return self

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class LLMResponse:
    text: str
    usage: Usage = field(default_factory=lambda: Usage(calls=1))


class LLMClient(Protocol):
    def complete(self, system: str, messages: Sequence[Message]) -> LLMResponse: ...


# ---------------------------------------------------------------------------
# Mock — za testove i razvoj bez API ključa
# ---------------------------------------------------------------------------
class MockLLM:
    """Vraća unapred zadate odgovore redom. Beleži sve primljene pozive."""

    def __init__(self, scripted: Sequence[str]):
        self._scripted = list(scripted)
        self.calls: list[tuple[str, list[Message]]] = []

    def complete(self, system: str, messages: Sequence[Message]) -> LLMResponse:
        self.calls.append((system, list(messages)))
        if not self._scripted:
            raise RuntimeError("MockLLM: nema više skriptovanih odgovora")
        text = self._scripted.pop(0)
        # Gruba procena tokena (karakteri/4) — dovoljna za testiranje logike troška.
        in_tok = sum(len(m.content) for m in messages) // 4 + len(system) // 4
        return LLMResponse(text, Usage(in_tok, len(text) // 4, 1))


# ---------------------------------------------------------------------------
# Pravi provajderi — biblioteke se uvoze lenjo da testovi ne zavise od njih
# ---------------------------------------------------------------------------
class AnthropicClient:
    def __init__(self, model: str, max_tokens: int = 1024, temperature: float = 0.0):
        import anthropic  # noqa: PLC0415

        self._client = anthropic.Anthropic()  # čita ANTHROPIC_API_KEY iz okruženja
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature

    def complete(self, system: str, messages: Sequence[Message]) -> LLMResponse:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": m.role, "content": m.content} for m in messages],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return LLMResponse(
            text, Usage(resp.usage.input_tokens, resp.usage.output_tokens, 1)
        )


class OpenAIClient:
    def __init__(self, model: str, max_tokens: int = 1024, temperature: float = 0.0):
        import openai  # noqa: PLC0415

        self._client = openai.OpenAI()  # čita OPENAI_API_KEY iz okruženja
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature

    def complete(self, system: str, messages: Sequence[Message]) -> LLMResponse:
        import time

        delay = 2.0
        for attempt in range(5):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_completion_tokens=self.max_tokens,
                    messages=[{"role": "system", "content": system}]
                    + [{"role": m.role, "content": m.content} for m in messages],
                )
                break
            except Exception as exc:
                # Privremene greške (ograničenje brzine, prekid) ne smeju da obore ceo eksperiment.
                if attempt == 4 or getattr(exc, "status_code", None) not in {408, 409, 429, 500, 502, 503}:
                    raise
                time.sleep(delay)
                delay *= 2
        u = resp.usage
        return LLMResponse(
            resp.choices[0].message.content or "",
            Usage(u.prompt_tokens, u.completion_tokens, 1),
        )
