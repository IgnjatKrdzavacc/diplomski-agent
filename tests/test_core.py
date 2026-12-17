import json
from pathlib import Path

import pytest

from agent_lab.agent import Agent, ReflectiveAgent, RunResult, extract_json, parse_response
from agent_lab.harness import EvaluationHarness, Task, check_answer, error_type, load_tasks
from agent_lab.llm import MockLLM, Usage
from agent_lab.memory import Step
from agent_lab.orchestrator import Orchestrator
from agent_lab.prompts import prompt_text, write_prompt_appendix
from agent_lab.tools import Calculator, SearchDocs, ToolError, ToolRegistry, safe_eval

ROOT = Path(__file__).parent.parent


def j(**kw):
    return json.dumps(kw, ensure_ascii=False)


# --- kalkulator ------------------------------------------------------------
@pytest.mark.parametrize(
    "expr,val",
    [("2+3*4", 14), ("(2+3)*4", 20), ("-5 + 2", -3), ("sqrt(16)", 4), ("7//2", 3), ("2**10", 1024)],
)
def test_safe_eval(expr, val):
    assert safe_eval(expr) == val


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "1/0", "2**9999", "a+1", "1+"])
def test_safe_eval_rejects(expr):
    with pytest.raises(ToolError):
        safe_eval(expr)


# --- registar --------------------------------------------------------------
def test_registry_validation():
    reg = ToolRegistry()
    reg.register(Calculator())
    assert reg.validate("calculator", {"expression": "1+1"}) is None
    assert "Nepoznat" in reg.validate("nope", {})
    assert "Neispravni" in reg.validate("calculator", {})  # fali obavezno polje
    assert "Neispravni" in reg.validate("calculator", {"expression": 5})
    assert "Neispravni" in reg.validate("calculator", {"expression": "1", "x": 1})
    with pytest.raises(ValueError):
        reg.register(Calculator())


def test_registry_execute_error_is_observation():
    reg = ToolRegistry()
    reg.register(Calculator())
    obs, ok = reg.execute("calculator", {"expression": "1/0"})
    assert not ok and "Deljenje nulom" in obs


# --- parsiranje --------------------------------------------------------------
def test_extract_json_tolerant():
    assert extract_json('Evo:\n```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert extract_json('tekst { nije json } pa {"x": "}"}') == {"x": "}"}
    assert extract_json("nema ničega") is None


def test_parse_response_variants():
    assert parse_response(j(thought="t", final_answer="42")).final_answer == "42"
    p = parse_response(j(thought="t", action={"name": "calculator", "args": {"expression": "1"}}))
    assert p.action["name"] == "calculator"
    assert parse_response("bla").error
    assert parse_response(j(thought="t")).error


# --- agent petlja ------------------------------------------------------------
def make_reg():
    reg = ToolRegistry()
    reg.register(SearchDocs(ROOT / "tasks" / "corpus"))
    reg.register(Calculator())
    return reg


def test_agent_react_two_steps():
    llm = MockLLM(
        [
            j(thought="računam", action={"name": "calculator", "args": {"expression": "6*7"}}),
            j(thought="gotovo", final_answer="42"),
        ]
    )
    res = Agent(llm, make_reg()).run("Koliko je 6*7?")
    assert res.answer == "42" and res.finished and len(res.steps) == 2
    assert res.steps[0].observation == "42" and res.steps[0].tool_ok
    assert res.usage.calls == 2
    # druga poruka modelu mora sadržati opservaciju iz prvog koraka
    assert "Observation: 42" in llm.calls[1][1][-1].content


def test_agent_recovers_from_parse_error_and_bad_tool():
    llm = MockLLM(
        [
            "ovo nije json",
            j(thought="x", action={"name": "nepostojeci", "args": {}}),
            j(thought="x", final_answer="ok"),
        ]
    )
    res = Agent(llm, make_reg()).run("t")
    assert res.finished and res.answer == "ok"
    assert res.steps[0].parse_error and not res.steps[1].tool_ok


def test_agent_max_steps():
    llm = MockLLM([j(thought="x", action={"name": "calculator", "args": {"expression": "1"}})] * 3)
    res = Agent(llm, make_reg(), max_steps=3).run("t")
    assert not res.finished and res.stop_reason == "max_steps" and res.answer is None


def test_reflective_retries_without_revealing_expected():
    secret = "TAJNA-VREDNOST-XYZ"
    llm = MockLLM(
        [
            j(thought="prvi", final_answer="pogresno"),
            j(reflection="Traži podatak alatom, ne nagađaj."),
            j(thought="računam", action={"name": "calculator", "args": {"expression": "6*7"}}),
            j(thought="kraj", final_answer="42"),
        ]
    )
    agent = ReflectiveAgent(llm, make_reg(), max_attempts=2)
    agent.set_evaluator(lambda answer: answer == "42")
    res = agent.run("Koliko je 6*7?")
    assert res.answer == "42" and res.extra["attempts"] == 2
    assert res.usage.calls == 4
    blob = json.dumps(llm.calls, default=lambda o: getattr(o, "content", str(o)), ensure_ascii=False)
    assert secret not in blob
    assert "epizodne memorije" in llm.calls[2][1][0].content
    assert "epizodne memorije" not in llm.calls[0][1][0].content


def test_reflective_stops_after_success():
    llm = MockLLM(
        [
            j(thought="ok", final_answer="42"),
            j(thought="ne sme da se pozove", final_answer="no"),
        ]
    )
    agent = ReflectiveAgent(llm, make_reg(), max_attempts=2)
    agent.set_evaluator(lambda answer: answer == "42")
    res = agent.run("t")
    assert res.answer == "42" and res.usage.calls == 1 and res.extra["attempts"] == 1


def test_orchestrator_isolates_workers():
    llm = MockLLM(
        [
            j(
                thought="delim",
                subtasks=[
                    {
                        "goal": "Izracunaj 6*7",
                        "output_format": "broj",
                        "tools": ["calculator"],
                        "bounds": "Samo ovaj racun.",
                    },
                    {
                        "goal": "Izracunaj 1+1",
                        "output_format": "broj",
                        "tools": ["calculator"],
                        "bounds": "Samo ovaj zbir.",
                    },
                ],
            ),
            j(thought="racunam", action={"name": "calculator", "args": {"expression": "6*7"}}),
            j(thought="gotovo", final_answer="42"),
            j(thought="zbir", action={"name": "calculator", "args": {"expression": "1+1"}}),
            j(thought="gotovo", final_answer="2"),
            j(thought="spajam", final_answer="42 i 2"),
        ]
    )
    res = Orchestrator(llm, make_reg(), max_workers=3, worker_steps=4).run("Dva racuna")
    assert res.answer == "42 i 2" and res.extra["n_workers"] == 2
    assert res.usage.calls == 6
    first_worker = llm.calls[1]
    second_worker = llm.calls[3]
    assert "search_docs" not in first_worker[0]
    assert "Izracunaj 6*7" in first_worker[1][0].content
    assert "Granice" in first_worker[1][0].content
    assert "42" not in second_worker[1][0].content
    assert "42" in llm.calls[5][1][0].content and "2" in llm.calls[5][1][0].content
    assert res.extra["calculator_synthesis"] is False


def test_v4b_synthesis_adds_with_calculator_only():
    llm = MockLLM(
        [
            j(
                thought="delim",
                subtasks=[
                    {"goal": "fakulteti", "output_format": "broj", "tools": ["search_docs"], "bounds": "samo to"},
                    {"goal": "instituti", "output_format": "broj", "tools": ["search_docs"], "bounds": "samo to"},
                ],
            ),
            j(thought="gotovo", final_answer="31"),
            j(thought="gotovo", final_answer="11"),
            j(thought="sabiram", action={"name": "calculator", "args": {"expression": "31+11"}}),
            j(thought="kraj", final_answer="42"),
        ]
    )
    res = Orchestrator(llm, make_reg(), allow_calculator=True, worker_steps=2).run("zbir")
    assert res.answer == "42" and res.usage.calls == 5
    assert res.extra["calculator_synthesis"] is True
    synth_system = llm.calls[3][0]
    assert "search_docs" not in synth_system
    assert "kalkulator" in synth_system
    assert "Ne smeš da uvedeš" in synth_system


def test_orchestrator_bad_plan_falls_back_to_one_worker():
    llm = MockLLM(
        [
            "nije json",
            j(thought="kraj", final_answer="ne znam"),
            j(thought="s", final_answer="ne znam"),
        ]
    )
    res = Orchestrator(llm, make_reg(), worker_steps=2).run("pitanje")
    assert res.answer == "ne znam" and res.usage.calls == 3 and res.extra["n_workers"] == 1


def test_baseline_has_no_tools_in_prompt():
    llm = MockLLM([j(thought="x", final_answer="a")])
    Agent(llm, tools=None, max_steps=1).run("t")
    assert "Nemaš nikakve alate" in llm.calls[0][0]


# --- korpus i zadaci ---------------------------------------------------------
def test_tasks_are_consistent_with_corpus():
    tasks = load_tasks(ROOT / "tasks" / "tasks.jsonl")
    assert 20 <= len(tasks) <= 40
    assert len({t.id for t in tasks}) == len(tasks)
    tool = SearchDocs(ROOT / "tasks" / "corpus")
    hay = " ".join(c for _, c in tool.chunks)
    assert any(t.category == "parallel" for t in tasks)
    for t in tasks:
        if t.category == "unanswerable":
            assert not t.evidence
            continue
        assert t.evidence
        for span in t.evidence:
            assert span in hay
        if t.category == "lookup" and t.match == "number":
            # traženi broj mora da postoji u korpusu (sanity provera generatora)
            assert str(int(t.expected)) in hay


def test_generator_reproduces_committed_tasks():
    import random

    from tasks.generate import SEED, build, make_tasks

    rng = random.Random(SEED)
    products, depts, offices = build(rng)
    generated = make_tasks(rng, products, depts, offices)
    committed = [
        json.loads(line)
        for line in (ROOT / "tasks" / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert generated == committed
    assert sum(t["category"] == "parallel" for t in generated) == 6


def test_wiki_tasks_match_corpus():
    tasks = load_tasks(ROOT / "tasks" / "tasks_wiki.jsonl")
    assert len(tasks) >= 20
    assert {t.category for t in tasks} >= {"lookup", "multihop", "lookup_calc", "unanswerable", "parallel"}
    tool = SearchDocs(ROOT / "tasks" / "corpus_wiki")
    hay = " ".join(chunk for _, chunk in tool.chunks)
    for t in tasks:
        if t.category == "unanswerable":
            assert not t.evidence
        else:
            assert t.evidence
            for span in t.evidence:
                assert span in hay
        if t.match == "text":
            assert str(t.expected).casefold() in hay.casefold()
        elif t.match == "number" and t.category != "lookup_calc":
            assert str(int(t.expected)) in hay
        elif t.match == "all":
            for item in t.expected:
                if isinstance(item, str):
                    assert item.casefold() in hay.casefold()
                else:
                    assert str(int(item)) in hay
        elif t.category == "lookup_calc":
            assert str(int(t.expected)) not in hay


def test_search_finds_named_product():
    tool = SearchDocs(ROOT / "tasks" / "corpus")
    first_product = next(t for t in load_tasks(ROOT / "tasks" / "tasks.jsonl") if t.category == "lookup")
    name = first_product.task.split("proizvod ")[1].rstrip("?")
    assert name in tool.run({"query": name, "k": 1})


# --- provera odgovora --------------------------------------------------------
def T(match, expected):
    return Task("t", "c", "q", expected, match, [])


def test_check_answer():
    assert check_answer(T("number", 14), "Odgovor je 14 evra.")
    assert check_answer(T("number", 1234567), "1 234 567")
    assert check_answer(T("number", 300000), "300.000 knjiga")
    assert check_answer(T("number", 1.5), "1.5")
    assert check_answer(T("number", -50), "-50")
    assert not check_answer(T("number", 14), "15")
    assert check_answer(T("text", "Ana Lazić"), "Rukovodi ana lazić.")
    assert check_answer(T("abstain", "abstain"), "Nema podataka o tome u korpusu.")
    assert check_answer(T("abstain", "abstain"), "Nema dostupnih informacija o rektoru.")
    assert check_answer(T("abstain", "abstain"), "Informacije nisu dostupne.")
    assert not check_answer(T("abstain", "abstain"), "Košta 100 evra.")
    assert not check_answer(T("number", 1), None)
    both = Task("t", "parallel", "q", [1826, 31], "all", ["search_docs"])
    assert check_answer(both, "Godina je 1826, fakulteta ima 31.")
    assert not check_answer(both, "Samo 1826.")
    named = Task("t", "parallel", "q", ["Ana Dimić", 18], "all", ["search_docs"])
    assert check_answer(named, "Ana Dimić, zaposlenih 18.")
    assert not check_answer(named, "18 zaposlenih.")


def test_error_labels_use_a_fixed_order():
    task = Task(
        "t",
        "lookup_calc",
        "q",
        42,
        "number",
        ["search_docs", "calculator"],
        ["31 fakultet", "11 istraživačkih instituta"],
    )
    missed = [Step("t", {"name": "search_docs", "args": {}}, "nema pasusa", tool_ok=True)]
    found = [
        Step(
            "t",
            {"name": "search_docs", "args": {}},
            "31 fakultet i 11 istraživačkih instituta",
            tool_ok=True,
        )
    ]
    assert error_type(task, RunResult("ne postoji", True, missed, Usage(), "final_answer"), False, False) == "pretraga"
    assert (
        error_type(task, RunResult("31 i 11", True, found, Usage(), "final_answer"), False, True)
        == "racunanje"
    )
    assert (
        error_type(task, RunResult("podatak ne postoji", True, found, Usage(), "final_answer"), False, True)
        == "odustajanje"
    )
    blank = Task("u", "unanswerable", "q", "abstain", "abstain", ["search_docs"])
    assert (
        error_type(blank, RunResult("rektor je Petar", True, [], Usage(), "final_answer"), False, None)
        == "halucinacija"
    )


def test_prompt_text_includes_both_syntheses(tmp_path):
    text = prompt_text(ROOT / "tasks" / "corpus_wiki")
    assert "Ne dodaj činjenice" in text
    assert "Ne smeš da uvedeš" in text
    assert "v4b, sinteza sa kalkulatorom" in text
    dest = tmp_path / "prompts.tex"
    write_prompt_appendix(dest, ROOT / "tasks" / "corpus_wiki")
    written = dest.read_text(encoding="utf-8")
    assert "\\begin{Verbatim}" in written
    assert "lstlisting" not in written
    assert "rešava zadatke" in written
    assert "udvojenim vitičastim zagradama" in written
    assert written.strip().endswith("\\end{Verbatim}")


# --- harness end-to-end sa mock modelom --------------------------------------
def test_harness_end_to_end(tmp_path):
    tasks = load_tasks(ROOT / "tasks" / "tasks.jsonl")[:2]
    answers = [str(int(tasks[0].expected)), "pogrešno"]

    def factory():
        return Agent(
            MockLLM(
                [
                    j(thought="tražim", action={"name": "search_docs", "args": {"query": "x"}}),
                    j(thought="kraj", final_answer=answers.pop(0)),
                ]
            ),
            make_reg(),
        )

    summary = EvaluationHarness(tasks, tmp_path).run("vtest", factory)
    assert summary["n_tasks"] == 2 and summary["task_completion_rate"] == 0.5
    assert summary["tool_call_validity"] == 1.0
    lines = (tmp_path / "vtest" / "results.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["success"] is True
    assert (tmp_path / "vtest" / "trajectories.jsonl").exists()
