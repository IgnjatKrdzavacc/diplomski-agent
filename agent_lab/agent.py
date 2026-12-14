"""ReAct agentska petlja implementirana od nule (korak 3 iz plana izrade).

Protokol: model u svakom koraku vraća jedan JSON objekat, bilo
    {"thought": "...", "action": {"name": "...", "args": {...}}}
ili
    {"thought": "...", "final_answer": "..."}
Strukturisan izlaz u običnom tekstu je namerno izabran umesto
provajder-specifičnog tool-calling API-ja: isti kod radi sa bilo kojim
modelom, a greške parsiranja postaju merljiv događaj.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .llm import LLMClient, LLMResponse, Message, Usage
from .memory import Memory, Step
from .tools import ToolRegistry

SYSTEM_TEMPLATE = """Ti si agent koji rešava zadatke korak po korak.

U SVAKOM odgovoru vrati TAČNO JEDAN JSON objekat i ništa drugo.

{tools_section}

Format odgovora:
{format_section}

Pravila:
- "thought" je kratko obrazloženje sledećeg koraka.
- Finalni odgovor treba da bude kratak i konkretan (broj, naziv ili jedna rečenica).
- Ne izmišljaj činjenice koje ne možeš da proveriš."""

_TOOLS_WITH = "Dostupni alati:\n{tools}"
_FORMAT_WITH = (
    '1) Poziv alata:   {{"thought": "...", "action": {{"name": "<alat>", "args": {{...}}}}}}\n'
    '2) Finalni odgovor: {{"thought": "...", "final_answer": "..."}}'
)
_TOOLS_NONE = "Nemaš nikakve alate. Odgovori direktno na osnovu sopstvenog znanja."
_FORMAT_NONE = '{{"thought": "...", "final_answer": "..."}}'


@dataclass
class Parsed:
    thought: str = ""
    action: dict[str, Any] | None = None
    final_answer: str | None = None
    error: str | None = None


def extract_json(text: str) -> dict[str, Any] | None:
    """Vadi prvi balansirani JSON objekat iz teksta (tolerantno na ``` ograde)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def _tok(resp: LLMResponse) -> dict[str, int]:
    return {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}


def parse_response(text: str) -> Parsed:
    obj = extract_json(text)
    if obj is None:
        return Parsed(error="Odgovor ne sadrži ispravan JSON objekat")
    thought = str(obj.get("thought", ""))
    if "final_answer" in obj:
        return Parsed(thought=thought, final_answer=str(obj["final_answer"]))
    action = obj.get("action")
    if isinstance(action, dict) and "name" in action:
        return Parsed(
            thought=thought,
            action={"name": action["name"], "args": action.get("args", {})},
        )
    return Parsed(thought=thought, error='JSON mora imati "action" ili "final_answer"')


@dataclass
class RunResult:
    answer: str | None
    finished: bool  # True ako je agent sam dao finalni odgovor
    steps: list[Step]
    usage: Usage
    stop_reason: str  # "final_answer" | "max_steps"
    extra: dict[str, Any] = field(default_factory=dict)


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry | None = None,
        max_steps: int = 8,
        memory_factory=Memory,
        system: str | None = None,
    ):
        self.llm = llm
        self.tools = tools if tools is not None else ToolRegistry()
        self.max_steps = max_steps
        self._memory_factory = memory_factory
        self._system = system

    # -- prompt ------------------------------------------------------------
    def system_prompt(self) -> str:
        if self._system is not None:
            return self._system
        if len(self.tools):
            return SYSTEM_TEMPLATE.format(
                tools_section=_TOOLS_WITH.format(tools=self.tools.describe()),
                format_section=_FORMAT_WITH.format(),
            )
        return SYSTEM_TEMPLATE.format(
            tools_section=_TOOLS_NONE, format_section=_FORMAT_NONE.format()
        )

    def build_messages(self, task: str, history: list[Message]) -> list[Message]:
        return [Message("user", f"Zadatak: {task}")] + history

    # -- petlja ------------------------------------------------------------
    def run(self, task: str) -> RunResult:
        memory = self._memory_factory()
        usage = Usage()
        history: list[Message] = []
        system = self.system_prompt()

        for _ in range(self.max_steps):
            resp = self.llm.complete(system, self.build_messages(task, history))
            usage += resp.usage
            history.append(Message("assistant", resp.text))
            parsed = parse_response(resp.text)

            if parsed.final_answer is not None:
                memory.add(Step(parsed.thought, None, None, **_tok(resp)))
                return RunResult(
                    parsed.final_answer, True, memory.steps, usage, "final_answer"
                )

            if parsed.error:
                obs = f"Greška formata: {parsed.error}. Vrati ispravan JSON."
                memory.add(
                    Step(parsed.thought, None, obs, tool_ok=False, parse_error=True, **_tok(resp))
                )
                history.append(Message("user", f"Observation: {obs}"))
                continue

            assert parsed.action is not None
            obs, ok = self.tools.execute(parsed.action["name"], parsed.action["args"])
            memory.add(Step(parsed.thought, parsed.action, obs, tool_ok=ok, **_tok(resp)))
            history.append(Message("user", f"Observation: {obs}"))

        return RunResult(None, False, memory.steps, usage, "max_steps")


# ---------------------------------------------------------------------------
# v3 — refleksija (Reflexion): neuspešan pokušaj ostavlja verbalni zapis,
# sledeći pokušaj počinje sa tim zapisom u kontekstu. Evaluator vraća samo
# uspeh/neuspeh i nikad očekivani odgovor.
# ---------------------------------------------------------------------------
_REFLECT_SYSTEM = """Ti pišeš kratku refleksiju o neuspešnom pokušaju agenta.
Ne nagađaj tačan odgovor i ne izmišljaj činjenice kojih nema u trajektoriji.
U SVAKOM odgovoru vrati TAČNO JEDAN JSON objekat i ništa drugo:
{"reflection": "šta je pošlo naopako i šta u sledećem pokušaju uraditi drugačije"}"""


def _reflection_text(raw: str) -> str:
    obj = extract_json(raw)
    if isinstance(obj, dict) and obj.get("reflection"):
        return str(obj["reflection"]).strip()
    return raw.strip()[:500]


class ReflectiveAgent:
    """Jedan ReAct agent plus najviše jedan ponovni pokušaj posle neuspeha."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry | None = None,
        max_steps: int = 8,
        max_attempts: int = 2,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts mora biti bar 1")
        self.llm = llm
        self.tools = tools if tools is not None else ToolRegistry()
        self.max_steps = max_steps
        self.max_attempts = max_attempts
        self._evaluate = None  # Callable[[str | None], bool] | None

    def set_evaluator(self, evaluate) -> None:
        """Postavlja proveru koja vraća samo da li je odgovor prihvaćen."""
        self._evaluate = evaluate

    def _succeeded(self, result: RunResult) -> bool:
        if not result.finished:
            return False
        if self._evaluate is None:
            return True
        return bool(self._evaluate(result.answer))

    def _with_memory(self, task: str, reflections: list[str]) -> str:
        if not reflections:
            return task
        lines = "\n".join(f"{i}. {text}" for i, text in enumerate(reflections, 1))
        return (
            f"{task}\n\nIz epizodne memorije (refleksije o prethodnim neuspešnim pokušajima):\n{lines}"
        )

    def _reflect(self, task: str, result: RunResult) -> LLMResponse:
        parts = [f"Zadatak: {task}", f"Odgovor: {result.answer}", "Ishod: neuspešan.", "Trajektorija:"]
        for step in result.steps:
            parts.append(
                f"thought: {step.thought}\naction: {step.action}\nobservation: {step.observation}"
            )
        return self.llm.complete(_REFLECT_SYSTEM, [Message("user", "\n".join(parts))])

    def run(self, task: str) -> RunResult:
        reflections: list[str] = []
        all_steps: list[Step] = []
        usage = Usage()
        last: RunResult | None = None
        for attempt in range(self.max_attempts):
            last = Agent(self.llm, self.tools, self.max_steps).run(
                self._with_memory(task, reflections)
            )
            usage += last.usage
            all_steps.extend(last.steps)
            if self._succeeded(last) or attempt + 1 == self.max_attempts:
                break
            reflected = self._reflect(task, last)
            usage += reflected.usage
            text = _reflection_text(reflected.text)
            reflections.append(text)
            all_steps.append(
                Step(
                    text,
                    None,
                    "refleksija sačuvana u epizodnoj memoriji",
                    **_tok(reflected),
                )
            )
        assert last is not None
        last.steps = all_steps
        last.usage = usage
        last.extra["reflections"] = list(reflections)
        last.extra["attempts"] = len(reflections) + 1
        return last
