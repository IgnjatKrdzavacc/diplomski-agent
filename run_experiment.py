"""Pokretanje iteracije eksperimenta.

Primeri:
    python run_experiment.py v1 --provider openai --model gpt-4o-mini
    python run_experiment.py v2 --provider openai --model gpt-4o-mini --limit 5
    python run_experiment.py v3 --provider openai --model gpt-4o-mini
    python run_experiment.py v4 --provider openai --model gpt-4o-mini
    python run_experiment.py v4b --provider openai --model gpt-4o-mini --repeat 5 --temperature 0

Ključ se čita iz okruženja ili iz .env (ANTHROPIC_API_KEY / OPENAI_API_KEY).
Fajl .env se ne čuva u repou.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

from agent_lab.agent import Agent, ReflectiveAgent
from agent_lab.harness import EvaluationHarness, load_tasks
from agent_lab.llm import AnthropicClient, OpenAIClient
from agent_lab.orchestrator import Orchestrator
from agent_lab.prompts import write_prompt_appendix
from agent_lab.tools import Calculator, SearchDocs, ToolRegistry

ROOT = Path(__file__).parent


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def make_llm(provider: str, model: str, temperature: float):
    if provider == "anthropic":
        return AnthropicClient(model, temperature=temperature)
    if provider == "openai":
        return OpenAIClient(model, temperature=temperature)
    raise SystemExit(f"Nepoznat provajder: {provider}")


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def make_registry(corpus: Path) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(SearchDocs(corpus))
    reg.register(Calculator())
    return reg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("iteration", choices=["v1", "v2", "v3", "v4", "v4b"])
    ap.add_argument("--provider", required=True, choices=["anthropic", "openai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tasks", default="tasks/tasks.jsonl")
    ap.add_argument("--corpus", default="tasks/corpus")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat mora biti bar 1")

    load_env(ROOT / ".env")
    tasks_path = resolve(args.tasks)
    corpus = resolve(args.corpus)
    out = resolve(args.out)
    llm = make_llm(args.provider, args.model, args.temperature)
    if args.iteration == "v1":
        factory = lambda: Agent(llm, tools=None, max_steps=1)  # noqa: E731  bez alata
    elif args.iteration == "v2":
        factory = lambda: Agent(llm, tools=make_registry(corpus), max_steps=8)  # noqa: E731
    elif args.iteration == "v3":
        factory = lambda: ReflectiveAgent(llm, make_registry(corpus), max_steps=8, max_attempts=2)  # noqa: E731
    elif args.iteration == "v4":
        factory = lambda: Orchestrator(llm, make_registry(corpus), max_workers=3, worker_steps=6)  # noqa: E731
    else:
        factory = lambda: Orchestrator(  # noqa: E731
            llm, make_registry(corpus), max_workers=3, worker_steps=6, allow_calculator=True
        )

    harness = EvaluationHarness(load_tasks(tasks_path), out)
    write_prompt_appendix(ROOT / "thesis" / "appendix" / "prompts.tex", corpus)
    summaries = []
    for n in range(1, args.repeat + 1):
        dest = out / args.iteration if args.repeat == 1 else out / args.iteration / f"r{n}"
        print(f"[{args.iteration}] repeat {n}/{args.repeat} -> {dest}", flush=True)
        summary = harness.run(args.iteration, factory, limit=args.limit, run_dir=dest)
        summaries.append(summary)
        meta = {
            "iteration": args.iteration,
            "provider": args.provider,
            "model": args.model,
            "temperature": args.temperature,
            "max_tokens": 1024,
            "date": date.today().isoformat(),
            "repeat": n,
            "n_repeats": args.repeat,
            "n_tasks": summary["n_tasks"],
            "tasks": str(tasks_path.relative_to(ROOT)) if tasks_path.is_relative_to(ROOT) else str(tasks_path),
            "corpus": str(corpus.relative_to(ROOT)) if corpus.is_relative_to(ROOT) else str(corpus),
        }
        (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.repeat > 1:
        rates = [s["task_completion_rate"] for s in summaries]
        tokens = [s["total_tokens"] for s in summaries]
        aggregate = {
            "iteration": args.iteration,
            "n_repeats": args.repeat,
            "temperature": args.temperature,
            "model": args.model,
            "mean_task_completion_rate": sum(rates) / len(rates),
            "min_task_completion_rate": min(rates),
            "max_task_completion_rate": max(rates),
            "rates": rates,
            "mean_total_tokens": sum(tokens) / len(tokens),
            "min_total_tokens": min(tokens),
            "max_total_tokens": max(tokens),
            "stable": len(set(rates)) == 1,
        }
        (out / args.iteration / "repeats.json").write_text(
            json.dumps(aggregate, indent=2), encoding="utf-8"
        )
        print(json.dumps(aggregate, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
