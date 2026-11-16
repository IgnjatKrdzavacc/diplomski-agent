"""Pokretanje iteracije eksperimenta.

Primeri:
    python run_experiment.py v1 --provider anthropic --model <model-id>
    python run_experiment.py v2 --provider openai --model <model-id> --limit 5

Ključ se čita iz ANTHROPIC_API_KEY / OPENAI_API_KEY (nikad se ne čuva u repou).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_lab.agent import Agent
from agent_lab.harness import EvaluationHarness, load_tasks
from agent_lab.llm import AnthropicClient, OpenAIClient
from agent_lab.tools import Calculator, SearchDocs, ToolRegistry

ROOT = Path(__file__).parent


def make_llm(provider: str, model: str):
    if provider == "anthropic":
        return AnthropicClient(model)
    if provider == "openai":
        return OpenAIClient(model)
    raise SystemExit(f"Nepoznat provajder: {provider}")


def make_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(SearchDocs(ROOT / "tasks" / "corpus"))
    reg.register(Calculator())
    return reg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("iteration", choices=["v1", "v2"])  # v3/v4 se dodaju kasnije
    ap.add_argument("--provider", required=True, choices=["anthropic", "openai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    llm = make_llm(args.provider, args.model)
    if args.iteration == "v1":
        factory = lambda: Agent(llm, tools=None, max_steps=1)  # noqa: E731  bez alata
    else:
        factory = lambda: Agent(llm, tools=make_registry(), max_steps=8)  # noqa: E731

    harness = EvaluationHarness(load_tasks(ROOT / "tasks" / "tasks.jsonl"), ROOT / "runs")
    summary = harness.run(args.iteration, factory, limit=args.limit)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
