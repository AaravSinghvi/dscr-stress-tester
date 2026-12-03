# Multi-scenario DSCR stress tester

A small module that turns the figures already in a credit spread (revenue,
EBITDA, debt service, the proposed loan) into a stress section for a credit
memo. The sample memos on kita.ai show a base DSCR and one -15% stress case;
this explores what a fuller stress section could contain.

- **Scenario grid:** DSCR across revenue falls of 0 to 30% and rate rises of
  0 to 300 bp, flagged against the lender's policy minimum.
- **Breakevens:** the exact revenue fall, and rate rise, at which DSCR hits
  the policy minimum and 1.00x.
- **Operating leverage:** fixed costs do not fall with sales, so a revenue
  shock hits EBITDA harder than proportionally. The fixed-cost share is an
  input, with a sensitivity table.
- **Outcome distribution:** a simple Monte Carlo giving the probability of
  breaching policy, under volatilities the lender sets.

## Run

    python run.py                        # Bayside Bakery sample from kita.ai
    python run.py example_borrower.json  # any borrower
    python -m pytest -q

Outputs `stress_memo.md` and `stress_heatmap.png`.

## Example finding

For the Bayside Bakery sample (base DSCR 1.27x), a -15% revenue stress
applied straight to EBITDA gives 1.08x. If 30% of operating costs are fixed,
the same stress gives 0.78x, and DSCR reaches 1.00x at a revenue fall of 8.3%.

## Limits

- Revenue, EBITDA, total debt service, loan size and term come from the
  sample memo on kita.ai. The loan rate (10.5% variable), the split of debt
  service, the fixed-cost share and the 1.25x policy minimum are assumptions.
- The Monte Carlo uses independent normal shocks and is illustrative, not a
  default model. It is not calibrated to loan outcomes.
- Built from public material only, with no knowledge of Kita's internals;
  the product may already do some of this.
