# diplomski-agent

Diplomski rad: sopstveni ReAct agent i multiagentski sistem (bez framework-ova) + evaluacija.

```
agent_lab/   llm.py · tools.py · memory.py · agent.py · orchestrator.py · harness.py
tasks/       corpus/ (pilot, izmišljena kompanija) i corpus_wiki/ (javni pasusi)
tests/       pytest, bez API poziva (MockLLM)
thesis/      LaTeX (main.tex, chapters/, refs.bib)
runs/        runs/repeat/ je pet ponavljanja v1--v4b na oba skupa
```

```bash
python3 -m venv .venv && .venv/bin/pip install jsonschema pytest anthropic openai
.venv/bin/python -m pytest -q
.venv/bin/python -m tasks.generate                      # regeneriše korpus i zadatke
export ANTHROPIC_API_KEY=...                            # ili OPENAI_API_KEY
.venv/bin/python run_experiment.py v2 --provider openai --model gpt-4o-mini \
    --tasks tasks/tasks_wiki.jsonl --corpus tasks/corpus_wiki --out runs/wiki
cd thesis && tectonic main.tex                          # ili pdflatex + bibtex
```

Glavno merenje je u `runs/repeat/`: pet pokretanja v1--v4b, temperatura 0,
model `gpt-4o-mini`. Javni snimak ima 28 zadataka (`tasks/corpus_wiki`),
izmišljena kompanija 36 (`tasks/corpus`). Ključ za API ostaje u lokalnom
`.env` i nije u ovom repozitorijumu.
