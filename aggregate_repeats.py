"""Čita runs/repeat/<set>/<iter>/repeats.json i summary po ponavljanju."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parent
SETS = ("wiki", "company")
ITERS = ("v1", "v2", "v3", "v4", "v4b")


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    for name in SETS:
        print(f"\n== {name} ==")
        for it in ITERS:
            base = ROOT / "runs" / "repeat" / name / it
            agg = load(base / "repeats.json")
            if agg is None:
                print(it, "missing")
                continue
            print(
                f"{it} rate {agg['mean_task_completion_rate']:.3f} "
                f"[{agg['min_task_completion_rate']:.3f}, {agg['max_task_completion_rate']:.3f}] "
                f"tokens {agg['mean_total_tokens']:.0f} "
                f"[{agg['min_total_tokens']}, {agg['max_total_tokens']}] "
                f"stable={agg['stable']}"
            )
            cats: dict[str, list[float]] = {}
            errors: dict[str, list[int]] = {}
            evidence = []
            for n in range(1, agg["n_repeats"] + 1):
                summary = load(base / f"r{n}" / "summary.json")
                if summary is None:
                    continue
                for cat, row in summary["by_category"].items():
                    cats.setdefault(cat, []).append(row["completion_rate"])
                for label, count in summary["by_error"].items():
                    errors.setdefault(label, []).append(count)
                if summary.get("evidence_retrieved_rate") is not None:
                    evidence.append(summary["evidence_retrieved_rate"])
            for cat, rates in cats.items():
                print(f"  {cat} {sum(rates)/len(rates):.3f} [{min(rates):.3f}, {max(rates):.3f}]")
            if evidence:
                print(f"  evidence {sum(evidence)/len(evidence):.3f}")
            nonzero = {k: v for k, v in errors.items() if sum(v)}
            if nonzero:
                parts = []
                for label, counts in nonzero.items():
                    parts.append(f"{label} {sum(counts)/len(counts):.1f}")
                print("  errors " + ", ".join(parts))


if __name__ == "__main__":
    main()
