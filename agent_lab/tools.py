"""Tool interfejs, registar i validacija poziva (korak 2 iz plana izrade)."""

from __future__ import annotations

import ast
import math
import operator
import re
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


class ToolError(Exception):
    """Greška pri izvršavanju alata — vraća se agentu kao opservacija."""


class Tool(ABC):
    name: str
    description: str
    args_schema: dict[str, Any]  # JSON Schema (Draft 2020-12)

    @abstractmethod
    def run(self, args: dict[str, Any]) -> str: ...


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Alat '{tool.name}' je već registrovan")
        Draft202012Validator.check_schema(tool.args_schema)
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def validate(self, name: str, args: Any) -> str | None:
        """Vraća poruku o grešci ili None ako je poziv ispravan."""
        tool = self.get(name)
        if tool is None:
            return f"Nepoznat alat '{name}'. Dostupni alati: {self.names()}"
        if not isinstance(args, dict):
            return "Argumenti moraju biti JSON objekat"
        errors = sorted(
            Draft202012Validator(tool.args_schema).iter_errors(args),
            key=lambda e: list(e.path),
        )
        if errors:
            return "Neispravni argumenti: " + "; ".join(e.message for e in errors)
        return None

    def execute(self, name: str, args: Any) -> tuple[str, bool]:
        """Validira pa izvršava. Vraća (opservacija, uspeh)."""
        err = self.validate(name, args)
        if err:
            return err, False
        try:
            return self._tools[name].run(args), True
        except ToolError as e:
            return f"Greška alata: {e}", False

    def describe(self) -> str:
        """Opis alata za prompt."""
        import json

        lines = []
        for t in self._tools.values():
            lines.append(
                f"- {t.name}: {t.description}\n  args_schema: {json.dumps(t.args_schema)}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Alat 1: kalkulator — bezbedan evaluator aritmetičkih izraza (bez eval()).
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "round": round, "abs": abs, "min": min, "max": max}


def safe_eval(expr: str) -> float:
    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolError("Eksponent je prevelik")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](ev(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS
            and not node.keywords
        ):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolError("Nedozvoljen element u izrazu")

    try:
        return ev(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        raise ToolError("Deljenje nulom") from None
    except SyntaxError:
        raise ToolError("Sintaksna greška u izrazu") from None


class Calculator(Tool):
    name = "calculator"
    description = (
        "Izračunava aritmetički izraz. Podržano: + - * / ** % //, zagrade, "
        "sqrt(), round(), abs(), min(), max()."
    )
    args_schema = {
        "type": "object",
        "properties": {"expression": {"type": "string", "minLength": 1}},
        "required": ["expression"],
        "additionalProperties": False,
    }

    def run(self, args: dict[str, Any]) -> str:
        value = safe_eval(args["expression"])
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(round(value, 6) if isinstance(value, float) else value)


# ---------------------------------------------------------------------------
# Alat 2: pretraga nad lokalnim korpusom — jednostavno rangiranje po TF-IDF.
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class SearchDocs(Tool):
    name = "search_docs"
    description = (
        "Pretražuje lokalni korpus dokumenata po ključnim rečima i vraća do k "
        "najrelevantnijih pasusa sa nazivom fajla."
    )
    args_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1},
            "k": {"type": "integer", "minimum": 1, "maximum": 5},
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, corpus_dir: str | Path):
        self.chunks: list[tuple[str, str]] = []  # (fajl, pasus)
        for path in sorted(Path(corpus_dir).glob("*.md")):
            for para in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
                para = para.strip()
                if para:
                    self.chunks.append((path.name, para))
        if not self.chunks:
            raise ValueError(f"Korpus je prazan: {corpus_dir}")
        self._tf = [Counter(_tokens(c)) for _, c in self.chunks]
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log((n + 1) / (d + 0.5)) for t, d in df.items()}

    def run(self, args: dict[str, Any]) -> str:
        k = args.get("k", 3)
        q = set(_tokens(args["query"]))
        scored = []
        for i, tf in enumerate(self._tf):
            score = sum(self._idf.get(t, 0.0) * (1 + math.log(tf[t])) for t in q if t in tf)
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        if not scored:
            return "Nema rezultata."
        out = []
        for _, i in scored[:k]:
            fname, para = self.chunks[i]
            out.append(f"[{fname}] {para}")
        return "\n\n".join(out)
