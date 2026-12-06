"""Numerical checks for the paper. Run from any directory with the pinned Python dependencies."""

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq, linprog

from contract_analysis import incentive_capacity, minimum_fines
from contracts import Settings, matrix, metrics, public_classes, solve
from run_analysis import ROOT, protected_rule


def local_lp(delta, settings, eligible=None):
    """Maximize the payment advantage directly in (p, z, u, w0, w1).

    Each inequality follows from the announced protocol; no TV value or analytic
    payment-spread bound enters this LP. Fixing u and the other w to zero yields
    the LP for a single designated tested outcome in this class.
    """
    B, d, F = settings.cap, settings.audit_cost, settings.fine
    inequalities = [
        [-1,  1,  0,  0,  0],  # z <= p
        [ B,  0,  1,  0,  0],  # u <= B(1-p)
        [ 0,  0,  1, -1,  0],  # 0 <= w0-u <= Bp
        [-B,  0, -1,  1,  0],
        [ 0,  0,  1,  0, -1],  # 0 <= w1-u <= Bp
        [-B,  0, -1,  0,  1],
        [ d, -F,  0,  1, -1],  # both private-report constraints
        [ d, -F,  0, -1,  1],
    ]
    bounds = [(0, 1), (0, 1), (0, B), (0, B), (0, B)]
    if eligible is not None:
        bounds[2] = (0, 0)
        bounds[3 + (1 - eligible)] = (0, 0)
    result = linprog([0, 0, 0, -delta[0], -delta[1]], A_ub=inequalities,
                     b_ub=[0, B, 0, 0, 0, 0, 0, 0], bounds=bounds, method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    return -result.fun


def verify_capacities(design_high, design_low, settings):
    three_high = np.array([[.18, .24], [.09, .16], [.23, .10]])
    three_low = np.array([[.25, .04], [.24, .09], [.11, .27]])
    identical = np.array([[.05, .20], [.25, .50]])
    # The last pair moves public mass without adding any information from Y.
    public_only = np.array([[.125, .125], [.375, .375]])
    cases = [
        (design_high, design_low),
        (three_high, three_low),
        (identical, identical),
        (public_only, np.full((2, 2), .25)),
        (np.array([[.2, .8]]), np.array([[.8, .2]])),
    ]
    comparisons = 0
    for high, low in cases:
        diff = high - low
        for fine in (0., .001, .002, .01, .052, .10):
            s = replace(settings, fine=fine)
            numeric_full = sum(local_lp(row, s) for row in diff)
            numeric_single = max(local_lp(row, s, y) for row in diff for y in (0, 1))
            analytic = incentive_capacity(high, low, s)
            np.testing.assert_allclose(analytic, (numeric_full, numeric_single), atol=1e-12, rtol=0)
            # The production expenditure LP must accept equality and reject a
            # strictly higher IC target, independently of the check cost.
            assert solve(high, low, replace(s, delta_c=numeric_full), "verified") is not None
            assert solve(high, low, replace(s, delta_c=numeric_full + .0001), "verified") is None
            comparisons += 1
    fines = minimum_fines(identical, identical, settings, 0.0)
    assert all(value is None for value in fines.values())
    fines = minimum_fines(public_only, np.full((2, 2), .25), settings, 0.0)
    assert fines["full"] == 0
    assert fines["certified_single"] is None
    full, single = incentive_capacity(design_high, design_low, replace(settings, cap=0))
    assert full == 0 and single == 0

    # Conditional checking is z/p. With positive check cost and positive
    # H mass every verified class should use its least feasible z.
    for regime in ("verified", "uniform_verified", "private", "commitment"):
        plan = solve(three_high, three_low, settings, regime)
        assert plan is not None
        assert plan.audit.shape == plan.check.shape == (3,)
        if regime in ("verified", "uniform_verified"):
            spread = np.abs(np.diff(plan.audited_pay_mass, axis=1)).ravel()
            np.testing.assert_allclose(settings.fine * plan.check,
                                       settings.audit_cost * plan.audit + spread, atol=1e-10)
        if regime == "uniform_verified":
            np.testing.assert_allclose(plan.audit, np.full(3, plan.audit[0]), atol=1e-10)
        if regime == "private":
            assert not np.any(plan.audit)
        if regime in ("private", "commitment"):
            assert not np.any(plan.check)
    # Force uniform positive testing in all three classes. A two-row equality
    # restriction would leave the third free to choose a different lottery.
    uniform_high = np.array([[.10, .25], [.25, .10], [.15, .15]])
    uniform_low = np.array([[.25, .10], [.20, .15], [.15, .15]])
    forced = solve(uniform_high, uniform_low, settings, "uniform_verified")
    assert forced is not None and forced.audit[0] > 0
    np.testing.assert_allclose(forced.audit, np.full(3, forced.audit[0]), atol=1e-10)
    return comparisons


def verify_matrix_and_abstention(settings):
    data = pd.DataFrame({"x_70B": [5, 2, 5], "y_70B": [1, 1, 0],
                         "x_8B": [9, 9, 5], "y_8B": [0, 1, 0]})
    assert public_classes(data) == (2, 5, 9)
    np.testing.assert_allclose(matrix(data, "70B"), np.array([[0, 1], [1, 1], [0, 0]]) / 3)
    np.testing.assert_allclose(matrix(data, "8B"), np.array([[0, 0], [1, 0], [1, 1]]) / 3)
    classes = [9, 5, 2, 7]
    for model in ("70B", "8B"):
        np.testing.assert_allclose(matrix(data, model, classes),
                                   np.vstack([matrix(data, model)[[2, 1, 0]], [0, 0]]))
    data = data.assign(x_70B=["medium", "low", "medium"], x_8B=["high", "high", "medium"])
    assert public_classes(data) == ("high", "low", "medium")
    np.testing.assert_allclose(matrix(data, "8B").sum(axis=1), [2/3, 0, 1/3])

    tied = pd.DataFrame({"x_70B": [1] * 10, "y_70B": [1] * 10,
                         "x_8B": [1] * 10, "y_8B": [1] * 10})
    high, low = matrix(tied, "70B"), matrix(tied, "8B")
    assert high.shape == low.shape == (2, 2)
    posted, _ = protected_rule(tied, high, low, settings)
    assert posted is None
    posted, _ = protected_rule(tied, high, low, replace(settings, fine=settings.audit_cost))
    assert posted is None


def verify_design_fines(design, high, low, settings):
    """Independently invert the numerical LP and the actual issue/abstain decision."""
    diff = high - low

    def lp_margin(fine, family):
        trial = replace(settings, fine=fine)
        if family == "full":
            capacity = sum(local_lp(row, trial) for row in diff)
        else:
            capacity = max(local_lp(row, trial, y) for row in diff for y in (0, 1))
        return capacity - settings.delta_c

    _, bounds = protected_rule(design, high, low, settings)
    largest_bound = max(row["lower_bound"] for row in bounds)
    predicted = minimum_fines(high, low, settings, largest_bound)
    for family in ("full", "single"):
        numerical = brentq(lp_margin, 0., settings.fine, args=(family,), xtol=1e-13)
        np.testing.assert_allclose(predicted[family], numerical, atol=1e-10, rtol=0)

    lo, hi = 0., settings.fine
    # Maintain the last observed no-certificate and first observed issue fines.
    assert protected_rule(design, high, low, replace(settings, fine=lo))[0] is None
    assert protected_rule(design, high, low, replace(settings, fine=hi))[0] is not None
    for _ in range(40):
        mid = (lo + hi) / 2
        offer, _ = protected_rule(design, high, low, replace(settings, fine=mid))
        if offer is None:
            lo = mid
        else:
            hi = mid
    np.testing.assert_allclose(predicted["certified_single"], hi, atol=1e-12, rtol=0)
    # A one-cent fine separates the two families in dollar units per order.
    np.testing.assert_allclose([lp_margin(.01, fam) + settings.delta_c
                                for fam in ("full", "single")], [.002400, .000850], atol=1e-12)


def verify_resource_frontier(high, low, settings):
    """Recover the design's least real cost independently from class-wise incentive bounds."""
    gap = high - low
    class_gap = gap.sum(axis=1)
    public_capacity = settings.cap * np.maximum(class_gap, 0).sum()
    assert public_capacity < settings.delta_c
    # A tested pair with spread t adds at most t times this incremental cell advantage.
    advantage = np.maximum(gap, 0).sum(axis=1) - np.maximum(class_gap, 0)
    spread = min(settings.cap, settings.fine-settings.audit_cost)
    rho = (settings.audit_cost+spread)/settings.fine
    # Cost per unit of inducement falls with the spread, so the largest spread gives
    # a lower bound on the cost per unit. The smallest ratio bounds all schedules.
    unit_cost = high.sum(axis=1)*(settings.audit_cost+rho*settings.check_cost)
    best_class = np.argmin(unit_cost/(spread*advantage))
    p = (settings.delta_c-public_capacity)/(spread*advantage[best_class])
    assert best_class == 1 and 0 < p < 1
    lower_resource_cost = p*unit_cost[best_class]
    plan = solve(high, low, settings, "verified", objective="resources")
    m = metrics(plan, high, low, settings)
    np.testing.assert_allclose(m["audit_spend"]+m["check_spend"], lower_resource_cost, atol=1e-12)
    np.testing.assert_allclose(plan.audit, [0, p], atol=1e-12)
    np.testing.assert_allclose(plan.check, [0, p*rho], atol=1e-12)
    np.testing.assert_allclose(plan.unaudited_mass, [0, (1-p)*settings.cap], atol=1e-12)
    np.testing.assert_allclose(plan.audited_pay_mass, [[0, 0], [0, p*spread]], atol=1e-12)

    quality_gain = gap[:, 1].sum()
    assert solve(high, low, settings, "verified", objective="resources", spending_limit=.05*quality_gain) is None
    # At a ten-cent functional pass value both the spending cap and seller IC bind.
    budget = .10*quality_gain
    voluntary = solve(high, low, settings, "verified", objective="resources", spending_limit=budget)
    m_voluntary = metrics(voluntary, high, low, settings)
    np.testing.assert_allclose(m_voluntary["total_cost"], budget, atol=1e-12)
    # Solve the two binding equations for the untested public-pass bonus mass u and p.
    u, p = np.linalg.solve([[class_gap[1], gap[1, 1]*spread],
                            [high[1].sum(), high[1, 1]*spread+unit_cost[1]]],
                           [settings.delta_c, budget])
    np.testing.assert_allclose(voluntary.unaudited_mass, [0, u], atol=1e-12)
    np.testing.assert_allclose(voluntary.audit, [0, p], atol=1e-12)
    assert lower_resource_cost < m_voluntary["audit_spend"]+m_voluntary["check_spend"]


def main():
    settings = Settings(cap=.05, delta_c=.00185, audit_cost=.002, check_cost=.006, fine=.10)
    pairs = pd.read_csv(ROOT / "data" / "paired_tasks.csv")
    design = pairs.loc[pairs.split == "design"]
    assert len(design) == 800 and len(pairs) == 1140
    high, low = matrix(design, "70B"), matrix(design, "8B")
    comparisons = verify_capacities(high, low, settings)
    verify_matrix_and_abstention(settings)
    verify_design_fines(design, high, low, settings)
    verify_resource_frontier(high, low, settings)

    # Regression checks against the original contract solution and private fallback.
    plan = solve(high, low, settings, "verified")
    np.testing.assert_allclose(plan.audit, [0., .3482352941176471], atol=1e-12)
    np.testing.assert_allclose(plan.check, .52 * plan.audit, atol=1e-12)
    assert solve(high, low, settings, "private") is None
    cost = metrics(plan, high, low, settings)["total_cost"] * 1000
    np.testing.assert_allclose(cost, 7.449170823529413, atol=1e-11)
    protected, _ = protected_rule(design, high, low, settings)
    np.testing.assert_allclose(protected.audit, [0., .6846975059539199], atol=1e-12)
    print(f"Verified {comparisons} numerical capacity comparisons for both contract families.")
    print("Verified finite classes, all solver regimes, three fine thresholds, binary regression, and abstention.")
    print("Verified the design resource lower bound, attaining contract and buyer-participation comparison.")


if __name__ == "__main__":
    main()
