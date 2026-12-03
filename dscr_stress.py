"""Multi-scenario DSCR stress tester for small-business credit memos.

Takes the handful of numbers a spread already contains (revenue, EBITDA,
debt service, the proposed loan) and answers the questions a single
"-15% stress" line leaves open:

  * How does DSCR move across a grid of revenue and interest-rate shocks?
  * How far can revenue fall, or rates rise, before the policy minimum breaks?
  * Under a simple distribution of outcomes, how likely is a breach?

Pure Python + numpy; matplotlib only for the optional heatmap.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def annual_debt_service(principal: float, annual_rate: float, years: float) -> float:
    """Level monthly amortisation, returned as 12 payments."""
    n = round(years * 12)
    r = np.asarray(annual_rate, float) / 12
    safe = np.where(r == 0, 1.0, r)
    out = np.where(r == 0, principal / n, principal * safe / (1 - (1 + safe) ** -n)) * 12
    return float(out) if out.ndim == 0 else out


@dataclass
class Loan:
    principal: float
    years: float
    rate: float  # annual, e.g. 0.105
    variable: bool = True  # SBA 7(a) loans are commonly prime-based

    def service(self, rate_shock: float = 0.0) -> float:
        return annual_debt_service(self.principal, self.rate + (rate_shock if self.variable else 0.0), self.years)


@dataclass
class Borrower:
    name: str
    revenue: list[float]  # history, oldest first
    ebitda: list[float]
    loan: Loan
    other_debt_service: float = 0.0  # existing obligations, assumed fixed-rate
    fixed_cost_share: float = 0.3  # share of operating costs that do not move with revenue
    policy_min_dscr: float = 1.25
    assumptions: list[str] = field(default_factory=list)

    @property
    def rev(self) -> float:
        return self.revenue[-1]

    @property
    def base_ebitda(self) -> float:
        return self.ebitda[-1]

    @property
    def fixed_costs(self) -> float:
        return (self.rev - self.base_ebitda) * self.fixed_cost_share

    # -- core mechanics ---------------------------------------------------
    def stressed_ebitda(self, revenue_shock=0.0, cost_inflation=0.0):
        """EBITDA after a revenue change and a rise in all operating costs.

        Variable costs scale with revenue; fixed costs do not. So a revenue
        fall of s removes s x (EBITDA + fixed costs), not s x EBITDA: this
        operating leverage is why a 15% sales drop can halve cash flow.
        """
        costs = self.rev - self.base_ebitda
        variable = costs - self.fixed_costs
        rev = self.rev * (1 + np.asarray(revenue_shock, float))
        var_costs = variable * (1 + np.asarray(revenue_shock, float))
        return rev - (self.fixed_costs + var_costs) * (1 + np.asarray(cost_inflation, float))

    def debt_service(self, rate_shock=0.0):
        shocks = np.atleast_1d(np.asarray(rate_shock, float))
        out = np.array([self.loan.service(s) for s in shocks]) + self.other_debt_service
        return out if np.ndim(rate_shock) else float(out[0])

    def dscr(self, revenue_shock=0.0, rate_shock=0.0, cost_inflation=0.0):
        return self.stressed_ebitda(revenue_shock, cost_inflation) / self.debt_service(rate_shock)

    # -- breakevens -------------------------------------------------------
    def breakeven_revenue_shock(self, floor: float | None = None, rate_shock=0.0) -> float:
        """Revenue change at which DSCR equals `floor` (closed form)."""
        floor = self.policy_min_dscr if floor is None else floor
        return (floor * self.debt_service(rate_shock) - self.base_ebitda) / (self.base_ebitda + self.fixed_costs)

    def breakeven_rate_shock(self, floor: float | None = None, revenue_shock=0.0) -> float | None:
        """Rate rise at which DSCR equals `floor`; None if unreachable within +20 points."""
        floor = self.policy_min_dscr if floor is None else floor
        f = lambda s: float(self.dscr(revenue_shock, s)) - floor
        if not self.loan.variable or f(0.20) > 0:
            return None
        if f(0.0) <= 0:
            return 0.0
        lo, hi = 0.0, 0.20
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return hi

    # -- scenario grid ----------------------------------------------------
    def grid(self, revenue_shocks, rate_shocks) -> np.ndarray:
        """DSCR matrix: rows = rate shocks, columns = revenue shocks."""
        e = self.stressed_ebitda(np.asarray(revenue_shocks, float))
        ds = self.debt_service(np.asarray(rate_shocks, float))
        return e[None, :] / ds[:, None]

    # -- Monte Carlo ------------------------------------------------------
    def simulate(self, n=100_000, revenue_vol=0.12, revenue_drift=0.0, rate_vol=0.01, cost_vol=0.02, seed=0):
        """One-year-ahead DSCR distribution under independent normal shocks.

        Illustrative, not a default model: the volatilities are inputs a
        lender would set from sector data, and shocks are assumed
        independent. `revenue_vol` defaults to 12% rather than the
        borrower's own history, because three annual figures give only two
        growth observations.
        """
        rng = np.random.default_rng(seed)
        rev = np.clip(rng.normal(revenue_drift, revenue_vol, n), -0.95, None)
        rate = rng.normal(0.0, rate_vol, n) if self.loan.variable else np.zeros(n)
        cost = rng.normal(0.0, cost_vol, n)
        ds = annual_debt_service(self.loan.principal, np.clip(self.loan.rate + rate, 0.0001, None), self.loan.years) + self.other_debt_service
        d = self.stressed_ebitda(rev, cost) / ds
        return {
            "p_below_policy": float((d < self.policy_min_dscr).mean()),
            "p_below_1x": float((d < 1.0).mean()),
            "median": float(np.median(d)),
            "p5": float(np.quantile(d, 0.05)),
            "p95": float(np.quantile(d, 0.95)),
            "inputs": dict(revenue_vol=revenue_vol, revenue_drift=revenue_drift, rate_vol=rate_vol, cost_vol=cost_vol, n=n),
        }


# ------------------------------------------------------------------ report

REV_SHOCKS = [0.0, -0.05, -0.10, -0.15, -0.20, -0.25, -0.30]
RATE_SHOCKS = [0.0, 0.01, 0.02, 0.03]


def memo_section(b: Borrower) -> str:
    g = b.grid(REV_SHOCKS, RATE_SHOCKS)
    floor = b.policy_min_dscr

    def cell(v):
        return f"**{v:.2f}x**" if v < 1.0 else (f"*{v:.2f}x*" if v < floor else f"{v:.2f}x")

    be_rev = b.breakeven_revenue_shock()
    be_rev_1x = b.breakeven_revenue_shock(1.0)
    be_rate = b.breakeven_rate_shock()
    mc = b.simulate()
    naive = b.base_ebitda * 0.85 / b.debt_service()
    lev = float(b.dscr(-0.15))
    hist = [e / b.debt_service() for e in b.ebitda]

    lines = [
        f"## DSCR stress analysis: {b.name}",
        "",
        f"Base DSCR **{float(b.dscr()):.2f}x** against a policy minimum of {floor:.2f}x "
        f"(EBITDA ${b.base_ebitda:,.0f}; debt service ${b.debt_service():,.0f}, of which the proposed loan is ${b.loan.service():,.0f}).",
        "",
        "### Scenario grid",
        "",
        "Rows are parallel rate rises on the proposed loan; columns are revenue changes. "
        f"*Italic* is below policy, **bold** is below 1.00x.",
        "",
        "| Rate | " + " | ".join(f"{s:+.0%} rev" if s else "Base rev" for s in REV_SHOCKS) + " |",
        "|---|" + "---|" * len(REV_SHOCKS),
    ]
    for r, row in zip(RATE_SHOCKS, g):
        lines.append(f"| {'+%d bp' % round(r * 1e4) if r else 'Base'} | " + " | ".join(cell(v) for v in row) + " |")
    lines += [
        "",
        "### Breakevens",
        "",
        f"- Revenue can change by **{be_rev:+.1%}** before DSCR reaches the {floor:.2f}x policy minimum, and by **{be_rev_1x:+.1%}** before it reaches 1.00x."
        if be_rev < 0
        else f"- DSCR is already below the {floor:.2f}x policy minimum: revenue would need to rise **{be_rev:+.1%}** to reach it. It reaches 1.00x at a revenue change of **{be_rev_1x:+.1%}**.",
        (f"- At base revenue, the loan rate can rise **{be_rate * 1e4:,.0f} bp** before DSCR reaches the policy minimum."
         if be_rate else
         ("- At base revenue, DSCR is at or below the policy minimum before any rate rise." if be_rate == 0.0 else "- No rate rise up to +2,000 bp breaches the policy minimum at base revenue (or the loan is fixed-rate).")),
        "",
        "### Why the operating-cost split matters",
        "",
        f"A -15% revenue stress applied straight to EBITDA gives {naive:.2f}x. Carrying fixed costs through "
        f"({b.fixed_cost_share:.0%} of operating costs assumed fixed) gives **{lev:.2f}x**, because those costs do not fall with sales.",
        "",
        "| Fixed share of costs | DSCR at -15% revenue | Revenue change to hit policy minimum |",
        "|---|---|---|",
    ]
    for share in (0.0, 0.15, 0.3, 0.5):
        alt = Borrower(b.name, b.revenue, b.ebitda, b.loan, b.other_debt_service, share, b.policy_min_dscr)
        lines.append(f"| {share:.0%} | {float(alt.dscr(-0.15)):.2f}x | {alt.breakeven_revenue_shock():+.1%} |")
    i = mc["inputs"]
    lines += [
        "",
        "### One-year outcome distribution (illustrative)",
        "",
        f"With revenue volatility {i['revenue_vol']:.0%}, rate volatility {i['rate_vol'] * 1e4:.0f} bp and cost volatility {i['cost_vol']:.0%} "
        f"({i['n']:,} draws, independent normal shocks):",
        "",
        f"- Median DSCR {mc['median']:.2f}x; 5th to 95th percentile {mc['p5']:.2f}x to {mc['p95']:.2f}x",
        f"- Probability DSCR falls below policy ({floor:.2f}x): **{mc['p_below_policy']:.0%}**",
        f"- Probability DSCR falls below 1.00x: **{mc['p_below_1x']:.0%}**",
        "",
        "### Historical DSCR at current debt service",
        "",
        "| " + " | ".join(f"Year {k + 1}" for k in range(len(hist))) + " |",
        "|" + "---|" * len(hist),
        "| " + " | ".join(f"{h:.2f}x" for h in hist) + " |",
    ]
    if b.assumptions:
        lines += ["", "### Assumptions", ""] + [f"- {a}" for a in b.assumptions]
    return "\n".join(lines)


def heatmap(b: Borrower, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    rev = np.linspace(0, -0.30, 13)
    rate = np.linspace(0, 0.03, 7)
    g = b.grid(rev, rate)
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    norm = TwoSlopeNorm(vmin=min(g.min(), b.policy_min_dscr - 0.5), vcenter=b.policy_min_dscr, vmax=max(g.max(), b.policy_min_dscr + 0.3))
    im = ax.imshow(g, cmap="RdBu", norm=norm, aspect="auto")
    ax.set_xticks(range(len(rev)), [f"{s:.0%}" if i % 2 == 0 else "" for i, s in enumerate(rev)])
    ax.set_yticks(range(len(rate)), [f"+{r * 1e4:.0f} bp" for r in rate])
    for (i, j), v in np.ndenumerate(g):
        if j % 2 == 0:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="black")
    ax.set_xlabel("Revenue change")
    ax.set_ylabel("Rate rise on proposed loan")
    ax.set_title(f"{b.name}: DSCR under joint stress (white = policy minimum {b.policy_min_dscr:.2f}x)", fontsize=9)
    fig.colorbar(im, ax=ax, label="DSCR")
    fig.tight_layout()
    fig.savefig(path)
