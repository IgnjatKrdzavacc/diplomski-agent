"""EvaluationHarness: pokretanje agenta nad skupom zadataka (korak 4).

Beleži (a) trajektoriju po koraku i (b) rezultat po zadatku, kako je
definisano u planu. Metrike su namerno jednostavne i transparentne — njihova
ograničenja su predmet kritičke diskusije u radu.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .agent import RunResult

ABSTAIN_RE = re.compile(
    r"nema(?:\s+\w+){0,4}\s+(podataka|informacija|traženih)"
    r"|ne mogu|nije (navedeno|naveden|pronađen|poznato|poznat)"
    r"|ne postoji|nepoznat|ne nalazi"
    r"|nisam (uspeo|uspela|pronašao|pronašla)|nije moguće"
    r"|nisu dostupn|nije dostupn",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


@dataclass
class Task:
    id: str
    category: str
    task: str
    expected: object
    match: str  # "number" | "text" | "abstain" | "all"
    required_tools: list[str]
    evidence: list[str] | None = None  # spans that must appear in a search observation


def load_tasks(path: str | Path) -> list[Task]:
    tasks = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            evidence = raw.get("evidence")
            if isinstance(evidence, str):
                raw["evidence"] = [evidence]
            tasks.append(Task(**raw))
    return tasks


# ---------------------------------------------------------------------------
# Automatska provera tačnosti
# ---------------------------------------------------------------------------
def _numbers(text: str) -> list[float]:
    out = []
    # ukloni razmake kao separatore hiljada: "1 234 567" -> "1234567"
    text = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", text)
    # tačka kao separator hiljada: "300.000" i "1.234.567" (ne i decimalu "1.5")
    text = re.sub(
        r"(?<!\d)(\d{1,3}(?:\.\d{3})+)(?!\d)",
        lambda m: m.group(1).replace(".", ""),
        text,
    )
    for m in _NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", ".")))
        except ValueError:
            pass
    return out


def _has_number(answer: str, expected: object) -> bool:
    return any(abs(n - float(expected)) < 0.01 for n in _numbers(answer))


def _has_text(answer: str, expected: object) -> bool:
    return str(expected).casefold() in answer.casefold()


def check_answer(task: Task, answer: str | None) -> bool:
    if answer is None:
        return False
    if task.match == "abstain":
        return bool(ABSTAIN_RE.search(answer))
    if task.match == "number":
        # Poznato ograničenje: odgovor koji nabraja više brojeva može slučajno proći.
        return _has_number(answer, task.expected)
    if task.match == "text":
        return _has_text(answer, task.expected)
    if task.match == "all":
        if not isinstance(task.expected, list) or not task.expected:
            return False
        return all(
            _has_text(answer, item) if isinstance(item, str) else _has_number(answer, item)
            for item in task.expected
        )
    raise ValueError(f"Nepoznat tip provere: {task.match}")


def evidence_retrieved(task: Task, steps) -> bool | None:
    """True ako je svaki traženi pasus bio u nekoj opservaciji pretrage.

    None kada zadatak nema označene pasuse (pitanja bez odgovora u korpusu).
    """
    spans = task.evidence or []
    if not spans:
        return None
    blob = "\n".join(
        step.observation or ""
        for step in steps
        if step.action and step.action.get("name") == "search_docs"
    ).casefold()
    return all(span.casefold() in blob for span in spans)


def _values_present(task: Task, answer: str | None) -> bool:
    if not answer or task.match == "abstain":
        return False
    if task.match == "number":
        return _has_number(answer, task.expected)
    if task.match == "text":
        return _has_text(answer, task.expected)
    if task.match == "all":
        return check_answer(task, answer)
    return False


def error_type(task: Task, res: RunResult, success: bool, retrieved: bool | None) -> str | None:
    """Jedna oznaka promašaja. Redosled je fiksan i ne zavisi od ručnog čitanja."""
    if success:
        return None
    answer = res.answer or ""
    if retrieved is False:
        return "pretraga"
    if task.match != "abstain" and (res.answer is None or ABSTAIN_RE.search(answer)):
        return "odustajanje"
    called_calc = any(step.action and step.action.get("name") == "calculator" for step in res.steps)
    if (
        "calculator" in task.required_tools
        and not called_calc
        and not _values_present(task, res.answer)
    ):
        return "racunanje"
    if _values_present(task, res.answer):
        return "format"
    if task.match == "abstain":
        return "halucinacija"
    return "rezonovanje"


# ---------------------------------------------------------------------------
# Rezultati
# ---------------------------------------------------------------------------
@dataclass
class TaskResult:
    task_id: str
    category: str
    iteration: str
    success: bool
    finished: bool
    answer: str | None
    steps: int
    tool_calls: int
    valid_tool_calls: int
    required_tools_used: bool
    hallucinated: bool  # konkretan odgovor na pitanje bez odgovora u korpusu
    input_tokens: int
    output_tokens: int
    llm_calls: int
    seconds: float
    evidence_retrieved: bool | None = None
    error_type: str | None = None


def score(task: Task, iteration: str, res: RunResult, seconds: float) -> TaskResult:
    calls = [s for s in res.steps if s.action]
    used = {s.action["name"] for s in calls}
    ok = check_answer(task, res.answer)
    retrieved = evidence_retrieved(task, res.steps)
    return TaskResult(
        task_id=task.id,
        category=task.category,
        iteration=iteration,
        success=ok,
        finished=res.finished,
        answer=res.answer,
        steps=len(res.steps),
        tool_calls=len(calls),
        valid_tool_calls=sum(1 for s in calls if s.tool_ok),
        required_tools_used=set(task.required_tools) <= used,
        hallucinated=task.match == "abstain" and res.answer is not None and not ok,
        input_tokens=res.usage.input_tokens,
        output_tokens=res.usage.output_tokens,
        llm_calls=res.usage.calls,
        seconds=round(seconds, 3),
        evidence_retrieved=retrieved,
        error_type=error_type(task, res, ok, retrieved),
    )


def summarize(results: list[TaskResult]) -> dict:
    n = len(results) or 1
    calls = sum(r.tool_calls for r in results)
    abst = [r for r in results if r.category == "unanswerable"]
    by_cat: dict[str, dict] = {}
    for cat in sorted({r.category for r in results}):
        rs = [r for r in results if r.category == cat]
        by_cat[cat] = {"n": len(rs), "completion_rate": sum(r.success for r in rs) / len(rs)}
    return {
        "n_tasks": len(results),
        "task_completion_rate": sum(r.success for r in results) / n,
        "mean_steps": sum(r.steps for r in results) / n,
        "tool_call_validity": (sum(r.valid_tool_calls for r in results) / calls) if calls else None,
        "required_tools_used_rate": sum(r.required_tools_used for r in results) / n,
        "hallucination_rate_unanswerable": (
            sum(r.hallucinated for r in abst) / len(abst) if abst else None
        ),
        "mean_llm_calls": sum(r.llm_calls for r in results) / n,
        "mean_tokens": sum(r.input_tokens + r.output_tokens for r in results) / n,
        "total_tokens": sum(r.input_tokens + r.output_tokens for r in results),
        "by_category": by_cat,
        "by_error": {
            label: sum(r.error_type == label for r in results)
            for label in ("pretraga", "odustajanje", "racunanje", "format", "halucinacija", "rezonovanje")
        },
        "evidence_retrieved_rate": (
            sum(r.evidence_retrieved is True for r in results) / len(marked)
            if (marked := [r for r in results if r.evidence_retrieved is not None])
            else None
        ),
    }


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
class EvaluationHarness:
    def __init__(self, tasks: list[Task], out_dir: str | Path = "runs"):
        self.tasks = tasks
        self.out_dir = Path(out_dir)

    def run(
        self,
        iteration: str,
        agent_factory: Callable[[], object],
        limit: int | None = None,
        run_dir: str | Path | None = None,
    ) -> dict:
        """Pokreće iteraciju (npr. "v2") nad svim zadacima. Svaki zadatak dobija
        svež agent (nema curenja stanja između zadataka)."""
        run_dir = Path(run_dir) if run_dir is not None else self.out_dir / iteration
        run_dir.mkdir(parents=True, exist_ok=True)
        results: list[TaskResult] = []
        with (
            (run_dir / "trajectories.jsonl").open("w", encoding="utf-8") as traj,
            (run_dir / "results.jsonl").open("w", encoding="utf-8") as results_file,
        ):
            for task in self.tasks[:limit]:
                agent = agent_factory()
                bind = getattr(agent, "set_evaluator", None)
                if bind is not None:
                    # Samo binarni signal. Očekivani odgovor ne ulazi u prompt.
                    bind(lambda answer, task=task: check_answer(task, answer))
                print(f"[{iteration}] {task.id} {task.category}", flush=True)
                t0 = time.time()
                res = agent.run(task.task)
                dt = time.time() - t0
                tr = score(task, iteration, res, dt)
                results.append(tr)
                for i, s in enumerate(res.steps):
                    traj.write(
                        json.dumps(
                            {
                                "task_id": task.id,
                                "iteration": iteration,
                                "step": i,
                                "timestamp": s.ts,
                                "thought": s.thought,
                                "action": s.action,
                                "observation": s.observation,
                                "tool_ok": s.tool_ok,
                                "input_tokens": s.input_tokens,
                                "output_tokens": s.output_tokens,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                results_file.write(json.dumps(asdict(tr), ensure_ascii=False) + "\n")
                traj.flush()
                results_file.flush()
        summary = summarize(results)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
