"""Stress the sample borrower shown on kita.ai, or one described in a JSON file.

  python run.py                 # Bayside Bakery example
  python run.py borrower.json   # your own (see example_borrower.json)

Writes stress_memo.md and stress_heatmap.png next to this file.
"""
import json
import sys
from pathlib import Path

from dscr_stress import Borrower, Loan, heatmap, memo_section

HERE = Path(__file__).parent


def bayside() -> Borrower:
    # Revenue, EBITDA, total debt service and the loan size and term are the
    # figures in the sample credit memo on kita.ai. The loan rate, the split of
    # debt service, and the fixed-cost share are NOT on the site: they are
    # assumptions, listed in the output.
    loan = Loan(principal=750_000, years=10, rate=0.105, variable=True)
    total_ds = 167_000
    return Borrower(
        name="Bayside Bakery (SBA 7(a), $750K, 10 years)",
        revenue=[1_120_000, 1_240_000, 1_310_000],
        ebitda=[168_000, 190_000, 212_000],
        loan=loan,
        other_debt_service=total_ds - loan.service(),
        fixed_cost_share=0.3,
        policy_min_dscr=1.25,
        assumptions=[
            "Loan rate 10.5% variable (assumed; not shown in the sample memo).",
            f"Proposed loan service ${loan.service():,.0f} a year from level amortisation; the remaining "
            f"${total_ds - loan.service():,.0f} of the memo's $167,000 debt service is treated as existing fixed-rate debt.",
            "30% of operating costs fixed (assumed; the sensitivity table shows other splits).",
            "Policy minimum DSCR 1.25x (assumed; a common SBA lender threshold).",
        ],
    )


def from_json(path) -> Borrower:
    d = json.loads(Path(path).read_text())
    return Borrower(loan=Loan(**d.pop("loan")), **d)


if __name__ == "__main__":
    b = from_json(sys.argv[1]) if len(sys.argv) > 1 else bayside()
    memo = memo_section(b)
    (HERE / "stress_memo.md").write_text(memo + "\n\n![heatmap](stress_heatmap.png)\n")
    heatmap(b, HERE / "stress_heatmap.png")
    print(memo)
