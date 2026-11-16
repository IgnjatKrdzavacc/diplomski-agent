import json
from pathlib import Path

import pytest

from agent_lab.agent import Agent, extract_json, parse_response
from agent_lab.harness import EvaluationHarness, Task, check_answer, load_tasks
from agent_lab.llm import MockLLM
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
    for t in tasks:
        if t.category == "lookup" and t.match == "number":
            # traženi broj mora da postoji u korpusu (sanity provera generatora)
            hay = " ".join(c for _, c in tool.chunks)
            assert str(int(t.expected)) in hay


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
    assert check_answer(T("number", -50), "-50")
    assert not check_answer(T("number", 14), "15")
    assert check_answer(T("text", "Ana Lazić"), "Rukovodi ana lazić.")
    assert check_answer(T("abstain", "abstain"), "Nema podataka o tome u korpusu.")
    assert not check_answer(T("abstain", "abstain"), "Košta 100 evra.")
    assert not check_answer(T("number", 1), None)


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
