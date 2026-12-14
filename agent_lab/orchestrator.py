"""Orkestrator i radnici (iteracija v4).

Orkestrator razlaže zadatak, svakom radniku šalje poruku (cilj, format
izlaza, alati, granice) i od njihovih odgovora sastavlja konačan odgovor.
Radnici ne dele kontekst: svaki je svež ReAct agent, a orkestrator vidi
samo konačan odgovor radnika. Radnici su agent iz iteracije v2, bez
refleksije, da bi merena razlika bila koordinacija.
"""

from __future__ import annotations

from .agent import (
    SYSTEM_TEMPLATE,
    Agent,
    RunResult,
    _FORMAT_WITH,
    _TOOLS_WITH,
    _tok,
    extract_json,
    parse_response,
)
from .llm import LLMClient, LLMResponse, Message, Usage
from .memory import Step
from .tools import Calculator, ToolRegistry

_DECOMPOSE_SYSTEM = """Ti si orkestrator. Razloži zadatak na najviše 3 pod-zadatka koja radnici mogu da reše nezavisno.
Ne rešavaj zadatak sam i ne izmišljaj činjenice.
U SVAKOM odgovoru vrati TAČNO JEDAN JSON objekat i ništa drugo:
{"thought": "...", "subtasks": [
  {"goal": "...", "output_format": "...", "tools": ["search_docs"], "bounds": "..."}
]}
Dozvoljeni alati su isključivo "search_docs" (pretraga dokumenata) i "calculator" (aritmetika).
Ako je zadatak prost, vrati tačno jedan pod-zadatak."""

_SYNTH_SYSTEM = """Ti si orkestrator. Od odgovora radnika sastavi kratak konačan odgovor na zadatak.
Ne dodaj činjenice kojih nema u odgovorima radnika. Ako radnici nisu pronašli podatak, reci da podatak ne postoji.
U SVAKOM odgovoru vrati TAČNO JEDAN JSON objekat i ništa drugo:
{"thought": "...", "final_answer": "..."}"""

_SYNTH_CALC_PREAMBLE = """Ti si orkestrator. Od odgovora radnika sastavi kratak konačan odgovor na zadatak.
Smeš da pozoveš samo kalkulator, i to samo nad brojevima koji se već pojavljuju u odgovorima radnika.
Ne smeš da uvedeš broj ili činjenicu kojih nema u tim odgovorima.
Ako radnici nisu pronašli podatak, reci da podatak ne postoji.
"""


def calculator_synthesis_prompt() -> str:
    registry = ToolRegistry()
    registry.register(Calculator())
    return _SYNTH_CALC_PREAMBLE + "\n" + SYSTEM_TEMPLATE.format(
        tools_section=_TOOLS_WITH.format(tools=registry.describe()),
        format_section=_FORMAT_WITH,
    )


def _worker_message(sub: dict) -> str:
    return (
        f"Cilj: {sub['goal']}\n"
        f"Format izlaza: {sub['output_format']}\n"
        f"Granice: {sub['bounds']}\n"
        "Reši samo ovaj cilj. Ako podatak ne postoji u dokumentima, reci da ne postoji."
    )


def normalize_subtasks(obj: dict | None, limit: int) -> list[dict] | None:
    if not isinstance(obj, dict):
        return None
    raw = obj.get("subtasks")
    if not isinstance(raw, list):
        return None
    clean = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("goal", "")).strip():
            continue
        tools = item.get("tools", [])
        if isinstance(tools, str):
            tools = [tools]
        if not isinstance(tools, list):
            tools = []
        clean.append(
            {
                "goal": str(item["goal"]).strip(),
                "output_format": str(item.get("output_format") or "kratak odgovor").strip(),
                "tools": [str(name) for name in tools if isinstance(name, str)],
                "bounds": str(item.get("bounds") or "Ne izlazi van cilja.").strip(),
            }
        )
        if len(clean) >= limit:
            break
    return clean or None


class Orchestrator:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry | None = None,
        max_workers: int = 3,
        worker_steps: int = 6,
        allow_calculator: bool = False,
    ):
        self.llm = llm
        self.tools = tools if tools is not None else ToolRegistry()
        self.max_workers = max_workers
        self.worker_steps = worker_steps
        self.allow_calculator = allow_calculator

    def decompose(self, task: str) -> tuple[LLMResponse, list[dict]]:
        resp = self.llm.complete(_DECOMPOSE_SYSTEM, [Message("user", f"Zadatak: {task}")])
        subtasks = normalize_subtasks(extract_json(resp.text), self.max_workers)
        if not subtasks:
            subtasks = [
                {
                    "goal": task,
                    "output_format": "kratak konkretan odgovor ili rečenica da podatak ne postoji",
                    "tools": [],
                    "bounds": "Ceo zadatak. Ne izmišljaj činjenice.",
                }
            ]
        return resp, subtasks

    def spawn_worker(self, subtask: dict) -> Agent:
        wanted = subtask["tools"]
        chosen = [self.tools.get(name) for name in wanted]
        chosen = [tool for tool in chosen if tool is not None]
        if not chosen:
            chosen = [self.tools.get(name) for name in self.tools.names()]
        registry = ToolRegistry()
        for tool in chosen:
            registry.register(tool)
        return Agent(self.llm, registry, max_steps=self.worker_steps)

    def _report_text(self, task: str, reports: list[tuple[dict, RunResult]]) -> str:
        lines = [f"Zadatak: {task}", "Odgovori radnika:"]
        for i, (sub, result) in enumerate(reports, 1):
            answer = result.answer if result.answer is not None else "Radnik nije dao konačan odgovor."
            lines.append(f"{i}. Cilj: {sub['goal']}\nOdgovor: {answer}")
        return "\n".join(lines)

    def synthesize(self, task: str, reports: list[tuple[dict, RunResult]]) -> LLMResponse:
        return self.llm.complete(_SYNTH_SYSTEM, [Message("user", self._report_text(task, reports))])

    def synthesize_with_calculator(self, task: str, reports: list[tuple[dict, RunResult]]) -> RunResult:
        """Sinteza sme da sabere ili pomnoži samo brojeve koje su radnici već vratili."""
        registry = ToolRegistry()
        registry.register(Calculator())
        return Agent(
            self.llm, registry, max_steps=3, system=calculator_synthesis_prompt()
        ).run(self._report_text(task, reports))

    def run(self, task: str) -> RunResult:
        usage = Usage()
        steps: list[Step] = []
        dec_resp, subtasks = self.decompose(task)
        usage += dec_resp.usage
        plan = "\n".join(f"- {sub['goal']}" for sub in subtasks)
        steps.append(Step("razlaganje zadatka", None, plan, **_tok(dec_resp)))

        reports: list[tuple[dict, RunResult]] = []
        for sub in subtasks:
            result = self.spawn_worker(sub).run(_worker_message(sub))
            usage += result.usage
            steps.extend(result.steps)
            reports.append((sub, result))

        if self.allow_calculator:
            synth_run = self.synthesize_with_calculator(task, reports)
            usage += synth_run.usage
            steps.extend(synth_run.steps)
            answer = synth_run.answer
            stop = synth_run.stop_reason
        else:
            synth = self.synthesize(task, reports)
            usage += synth.usage
            parsed = parse_response(synth.text)
            answer = parsed.final_answer
            steps.append(Step(parsed.thought, None, None, **_tok(synth)))
            stop = "final_answer" if answer is not None else "max_steps"
        return RunResult(
            answer,
            answer is not None,
            steps,
            usage,
            stop,
            extra={"n_workers": len(subtasks), "calculator_synthesis": self.allow_calculator},
        )
