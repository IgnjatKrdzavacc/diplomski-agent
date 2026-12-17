"""Tekst promptova koji se zaista šalju modelu, za prilog u radu."""

from __future__ import annotations

from pathlib import Path

from .agent import Agent, _REFLECT_SYSTEM
from .orchestrator import _DECOMPOSE_SYSTEM, _SYNTH_SYSTEM, _worker_message, calculator_synthesis_prompt
from .tools import Calculator, SearchDocs, ToolRegistry


def _section(title: str, body: str) -> str:
    return f"===== {title} =====\n{body.rstrip()}\n"


def prompt_text(corpus: Path) -> str:
    registry = ToolRegistry()
    registry.register(SearchDocs(corpus))
    registry.register(Calculator())
    v1 = Agent(None, tools=None).system_prompt()  # type: ignore[arg-type]
    v2 = Agent(None, tools=registry).system_prompt()  # type: ignore[arg-type]
    worker = _worker_message(
        {
            "goal": "<cilj pod-zadatka>",
            "output_format": "<format>",
            "bounds": "<granice>",
        }
    )
    parts = [
        _section("v1, bez alata", v1),
        _section("v2 i v3, ReAct sa alatima", v2),
        _section("v3, refleksija posle neuspeha", _REFLECT_SYSTEM),
        _section("v4 i v4b, razlaganje", _DECOMPOSE_SYSTEM),
        _section("v4 i v4b, poruka radniku", worker),
        _section("v4, sinteza bez kalkulatora", _SYNTH_SYSTEM),
        _section("v4b, sinteza sa kalkulatorom", calculator_synthesis_prompt()),
    ]
    return "\n".join(parts)


def write_prompt_appendix(path: Path, corpus: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = prompt_text(corpus)
    path.write_text(
        "\\chapter{Prilog: promptovi}\n\n"
        "Ovo su sistemske poruke korišćene u ponovljenim pokretanjima. "
        "Generisane su iz istog koda koji šalje zahtev modelu. "
        "U sintezi v4b format odgovora poslat je sa udvojenim vitičastim zagradama, "
        "onako kako stoji ispod. Model je i tada zvao kalkulator. "
        "Ta pokretanja nisu ponovljena.\n\n"
        "\\begin{Verbatim}[breaklines,fontsize=\\small,breaksymbolleft={},breaksymbolright={}]\n"
        + body
        + "\\end{Verbatim}\n",
        encoding="utf-8",
    )
