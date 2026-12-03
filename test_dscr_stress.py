import numpy as np
import pytest

from dscr_stress import Borrower, Loan, annual_debt_service
from run import bayside, from_json, HERE


def test_amortisation_matches_textbook():
    # $100,000 at 6% over 30 years: $599.55 a month
    assert annual_debt_service(100_000, 0.06, 30) / 12 == pytest.approx(599.55, abs=0.01)
    assert annual_debt_service(120_000, 0.0, 10) == pytest.approx(12_000)


def test_base_dscr_matches_kita_sample_memo():
    b = bayside()
    assert b.debt_service() == pytest.approx(167_000)
    assert float(b.dscr()) == pytest.approx(1.27, abs=0.005)  # the memo shows 1.27x


def test_operating_leverage():
    b = bayside()
    # all-variable costs: EBITDA falls in proportion to revenue
    b0 = Borrower(b.name, b.revenue, b.ebitda, b.loan, b.other_debt_service, 0.0)
    assert float(b0.stressed_ebitda(-0.15)) == pytest.approx(212_000 * 0.85)
    # all-fixed costs: the whole revenue loss hits EBITDA
    b1 = Borrower(b.name, b.revenue, b.ebitda, b.loan, b.other_debt_service, 1.0)
    assert float(b1.stressed_ebitda(-0.15)) == pytest.approx(212_000 - 0.15 * 1_310_000)
    assert float(b1.dscr(-0.15)) < float(b.dscr(-0.15)) < float(b0.dscr(-0.15))


def test_breakevens_land_on_the_floor():
    b = from_json(HERE / "example_borrower.json")
    s = b.breakeven_revenue_shock()
    assert float(b.dscr(s)) == pytest.approx(b.policy_min_dscr)
    assert b.breakeven_rate_shock() is None  # fixed-rate loan
    v = bayside()
    v.policy_min_dscr = 1.15
    r = v.breakeven_rate_shock()
    assert r > 0 and float(v.dscr(0.0, r)) == pytest.approx(1.15, abs=1e-6)


def test_fixed_rate_loan_ignores_rate_shock():
    loan = Loan(500_000, 7, 0.08, variable=False)
    assert loan.service(0.03) == loan.service()


def test_grid_is_monotone():
    g = bayside().grid([0, -0.1, -0.2], [0, 0.01, 0.02])
    assert (np.diff(g, axis=1) < 0).all() and (np.diff(g, axis=0) < 0).all()


def test_simulation_is_consistent():
    b = bayside()
    mc = b.simulate(n=200_000)
    assert 0 <= mc["p_below_1x"] <= mc["p_below_policy"] <= 1
    assert mc["p5"] < mc["median"] < mc["p95"]
    calm = b.simulate(n=200_000, revenue_vol=0.001, rate_vol=0.0, cost_vol=0.0)
    assert calm["median"] == pytest.approx(float(b.dscr()), abs=0.01)
