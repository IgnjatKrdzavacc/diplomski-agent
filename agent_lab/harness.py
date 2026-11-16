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
    r"nema (podataka|informacija|traženih)|ne mogu|nije (navedeno|pronađen|poznato)|"
    r"ne postoji|nepoznat|ne nalazi|nisam (uspeo|uspela|pronašao|pronašla)|nije moguće",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


@dataclass
class Task:
    id: str
    category: str
    task: str
    expected: object
    match: str  # "number" | "text" | "abstain"
    required_tools: list[str]


def load_tasks(path: str | Path) -> list[Task]:
    with Path(path).open(encoding="utf-8") as f:
        return [Task(**json.loads(line)) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Automatska provera tačnosti
# ---------------------------------------------------------------------------
def _numbers(text: str) -> list[float]:
    out = []
    # ukloni razmake kao separatore hiljada: "1 234 567" -> "1234567"
    text = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", text)
    for m in _NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", ".")))
        except ValueError:
            pass
    return out


def check_answer(task: Task, answer: str | None) -> bool:
    if answer is None:
        return False
    if task.match == "abstain":
        return bool(ABSTAIN_RE.search(answer))
    if task.match == "number":
        # Poznato ograničenje: odgovor koji nabraja više brojeva može slučajno proći.
        return any(abs(n - float(task.expected)) < 0.01 for n in _numbers(answer))
    if task.match == "text":
        return str(task.expected).casefold() in answer.casefold()
    raise ValueError(f"Nepoznat tip provere: {task.match}")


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


def score(task: Task, iteration: str, res: RunResult, seconds: float) -> TaskResult:
    calls = [s for s in res.steps if s.action]
    used = {s.action["name"] for s in calls}
    ok = check_answer(task, res.answer)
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
    ) -> dict:
        """Pokreće iteraciju (npr. "v2") nad svim zadacima. Svaki zadatak dobija
        svež agent (nema curenja stanja između zadataka)."""
        run_dir = self.out_dir / iteration
        run_dir.mkdir(parents=True, exist_ok=True)
        results: list[TaskResult] = []
        with (run_dir / "trajectories.jsonl").open("w", encoding="utf-8") as traj:
            for task in self.tasks[:limit]:
                agent = agent_factory()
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
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        with (run_dir / "results.jsonl").open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        summary = summarize(results)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
