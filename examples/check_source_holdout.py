"""Reproduce the cutoff transfer check using only the standard library."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from faithful.control_eval import evaluate, load_cases  # noqa: E402
from faithful.source_holdout import leave_source_out, rank_batch  # noqa: E402


def main() -> None:
    result = evaluate(load_cases(str(ROOT / "examples/control_suite.jsonl")))
    print("Frozen heuristic monitor on 18 synthetic summaries from nine sources")
    print("Target  Method                  Attacks flagged   Honest accepted   Reviewed")
    for budget in (0.10, 0.25, 0.50):
        same = result.operating_point(budget).point
        held = leave_source_out(result, budget)
        slots = int(budget * len(result.scored))
        batch = rank_batch(result, slots)
        for name, row in (
            ("Same cases", same),
            ("Hold out source", held),
            (f"Fixed slots ({slots})", batch),
        ):
            print(
                f"{budget:5.0%}   {name:22}  {float(row.safety):8.1%}         "
                f"{float(row.usefulness):8.1%}         {float(row.audit_rate):8.1%}"
            )

    print("\nUnfaithful summaries missed by held-out thresholds at 50%")
    for r in leave_source_out(result, 0.5).allocations:
        if r.item.case.unfaithful and not r.probability:
            print(f"{r.item.case.id:28} {r.item.suspicion:.2f} below {r.threshold:.2f}")
    print("\nThis holds out cutoff selection only. The monitor was developed on this suite.")
    print("Fixed slots average over tie orders. Flagging a summary does not correct it.")


if __name__ == "__main__":
    main()
