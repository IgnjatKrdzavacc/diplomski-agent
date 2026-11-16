# diplomski-agent

Diplomski rad: sopstveni ReAct agent i multiagentski sistem (bez framework-ova) + evaluacija.

```
agent_lab/   llm.py · tools.py · memory.py · agent.py · harness.py
tasks/       generate.py (seed=42) -> corpus/*.md + tasks.jsonl (30 zadataka)
tests/       pytest, bez API poziva (MockLLM)
thesis/      LaTeX (main.tex, chapters/, refs.bib)
runs/        rezultati eksperimenata po iteraciji (v1..v4)
```

```bash
python3 -m venv .venv && .venv/bin/pip install jsonschema pytest anthropic openai
.venv/bin/python -m pytest -q
.venv/bin/python -m tasks.generate                      # regeneriše korpus i zadatke
export ANTHROPIC_API_KEY=...                            # ili OPENAI_API_KEY
.venv/bin/python run_experiment.py v1 --provider anthropic --model <id> --limit 3
cd thesis && tectonic main.tex                          # ili pdflatex + bibtex
```

Status: koraci 1-4 plana izrade gotovi (LLM wrapper, alati, ReAct petlja, harness).
Preostalo: v3 (refleksija), v4 (orkestrator), eksperimenti, poglavlja 3.4/4/5.
