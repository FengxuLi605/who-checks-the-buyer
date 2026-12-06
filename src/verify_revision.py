"""Independent extreme-contract checks against the transformed LP and design replay.

Run economic_revision.py and contract_analysis.py first to create the values checked here.
All monetary inputs are dollars per order unless the field name specifies otherwise.
"""
import json
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.stats import binom

from contract_analysis import incentive_capacity
from contracts import Settings, details, matrix, metrics, solve
from run_analysis import B, D, F, K, OUT, load_inputs
from verify_contracts import local_lp


def vertices(s):
    """Pure class schedules: (tested, checked, untested pay, tested pays 0 and 1).

    Split the feasible payment polygon at the diagonal so that the least
    check rate on each half is affine. Its polygon vertices, plus the two
    untested endpoints, suffice for any linear outlay/resource objective.
    """
    cap, test, fine = s.cap, s.audit_cost, s.fine
    rows = [(0., 0., 0., 0., 0.), (0., 0., cap, 0., 0.)]
    if fine >= test:
        spread = min(cap, fine-test)
        pairs = {(0., 0.), (0., spread), (spread, 0.), (cap, cap),
                 (cap-spread, cap), (cap, cap-spread)}
        for t0, t1 in sorted(pairs):
            rows.append((1., (test+abs(t1-t0))/fine, 0., t0, t1))
    return np.array(rows)


def compare_welfare_lp(h, low, s, objective, budget=None):
    """Solve for convex weights on pure class schedules; production code uses masses."""
    pure = vertices(s)
    conditional_payment = pure[:,2:3] + pure[:,3:5]
    verification = pure[:,0]*s.audit_cost + pure[:,1]*s.check_cost
    h_bonuses = (h @ conditional_payment.T).ravel()
    high_prob = h.sum(axis=1)
    real = np.outer(high_prob, verification).ravel()
    cost = h_bonuses + real
    gain = ((h-low) @ conditional_payment.T).ravel()
    block_sum = np.kron(np.eye(len(h)), np.ones((1,len(pure))))
    inequalities = [-gain]
    rhs = [-s.delta_c]
    if budget is not None:
        inequalities.append(cost)
        rhs.append(budget)
    direct = linprog(cost if objective == "spending" else real, A_ub=inequalities, b_ub=rhs,
                     A_eq=block_sum, b_eq=np.ones(len(h)), bounds=(0, None), method="highs")
    production = solve(h, low, s, "verified", objective=objective, spending_limit=budget)
    if direct.status == 2:
        assert production is None
        return None
    if not direct.success or production is None:
        raise AssertionError(direct.message)
    m = metrics(production, h, low, s)
    production_cost = m["total_cost"] if objective == "spending" else m["audit_spend"]+m["check_spend"]
    np.testing.assert_allclose(direct.fun, production_cost, atol=1e-9, rtol=0)
    # Verify recovered branch prices, check rate and public lottery.
    terms = details(production)
    for i,p in enumerate(terms["p"]):
        public_pay = terms["s"][i] if p < 1-1e-12 else 0.
        for y, key in enumerate(("t_fail", "t_pass")):
            tested_pay = terms[key][i] if p > 1e-12 else 0.
            actual = (1-p)*public_pay+p*tested_pay
            assert abs(actual-production.unaudited_mass[i]-production.audited_pay_mass[i,y]) < 1e-9
        if p > 1e-12:
            spread = abs(terms["t_pass"][i]-terms["t_fail"][i])
            assert terms["rho"][i]*s.fine >= s.audit_cost + spread - 1e-8
    return production, m


def test_random_laws():
    rng = np.random.default_rng(211714)
    for j in range(120):
        n = int(rng.integers(1, 6))
        h = rng.dirichlet(np.ones(2*n)).reshape(n, 2)
        low = rng.dirichlet(np.ones(2*n)).reshape(n, 2)
        if j%11 == 0:
            low = h.copy()
        d = rng.uniform(.0005,.025)
        B = 0. if j%9 == 0 else rng.uniform(.005,.12)
        F = [0., d, max(0.,d-.0001), d+B, d+rng.uniform(0,.15)][j%5]
        s = Settings(cap=B, fine=F, audit_cost=d, check_cost=rng.uniform(.001,.06))
        gap = h-low
        independent = [sum(local_lp(row,s) for row in gap),
                       max(local_lp(row,s,eligible=y) for row in gap for y in (0,1))]
        np.testing.assert_allclose(independent, incentive_capacity(h,low,s), atol=1e-10,rtol=0)
        if independent[0] > 1e-8:
            s = replace(s,delta_c=.64*independent[0])
            plan, m = compare_welfare_lp(h, low, s, "spending")
            assert m["ir"] >= -1e-9 and abs(m["ic"]) < 1e-8
            fractional = (plan.audit>1e-7) & (plan.audit<1-1e-7)
            assert np.count_nonzero(fractional) <= 1
            compare_welfare_lp(h, low, s, "resources")
            compare_welfare_lp(h, low, s, "resources", budget=1.25*m["total_cost"])
    print("120 seeded finite-law pairs: full/single capacities and independent contract mixtures passed.")


def test_regression(design, h, low, s):
    # Reconstruct each design marginal from actual task rows, without using matrix().
    for model, matrix_to_check in (("70B", h), ("8B", low)):
        counts = np.array([[((design["x_"+model] == x)&(design["y_"+model] == y)).sum()
                            for y in (0,1)] for x in (0,1)])
        np.testing.assert_allclose(counts/len(design), matrix_to_check)
    delta = h-low
    public_tv = abs(delta.sum(axis=1)).sum()/2
    joint_tv = abs(delta).sum()/2
    D_obs = delta.max()
    quality = delta[:,1].sum()
    np.testing.assert_allclose([public_tv,joint_tv,D_obs,quality,s.delta_c],
                               [.035,.11625,.10625,.11625,.00185], atol=1e-12)
    # Clopper-Pearson by direct binomial-tail inversion, no beta.ppf.
    H = (design.x_70B==1)&(design.y_70B==1)
    L = (design.x_8B==1)&(design.y_8B==1)
    n = len(design)
    up,down = (H&~L).sum(), (L&~H).sum()
    tail=.05/8
    lower = brentq(lambda q: binom.sf(up-1,n,q)-tail,0,1)
    upper = brentq(lambda q: binom.cdf(down,n,q)-tail,0,1)
    lift = lower-upper
    rho = (s.audit_cost+s.cap)/s.fine
    fitted = s.delta_c/(s.cap*D_obs)
    protected = s.delta_c/(s.cap*lift)
    cost_unit = (H.sum()/n*s.cap+h[1].sum()*(s.audit_cost+s.check_cost*rho))*1000
    np.testing.assert_allclose([lift,rho,fitted,protected,fitted*cost_unit,protected*cost_unit],
                               [.05403846177,.52,.3482352941,.684697506,7.44917,14.64650],
                               atol=5e-6, rtol=0)
    full,single=incentive_capacity(h,low,s)
    np.testing.assert_allclose([1000*full,1000*single],[5.8125,5.3125],atol=1e-10,rtol=0)
    for j in range(15):
        target = .995*full*(j+1)/15
        compare_welfare_lp(h,low,replace(s,delta_c=target),"spending")
    # Changing only the RHS restricts a fixed polytope: C(g) is nondecreasing and convex.
    targets = np.linspace(0, full, 41)
    C = [compare_welfare_lp(h,low,replace(s,delta_c=g),"spending")[1]["total_cost"] for g in targets]
    assert np.diff(C).min() >= -1e-9 and np.diff(C,n=2).min() >= -1e-9
    # Changing only an objective coefficient gives a concave lower envelope.
    k_grid = np.linspace(0,.15,41)
    costs = [compare_welfare_lp(h,low,replace(s,check_cost=k),"spending")[1]["total_cost"] for k in k_grid]
    assert np.diff(costs).min() >= -1e-10 and np.diff(costs,n=2).max() <= 1e-9
    # A posted fine may be inadequate even when some larger fine suffices under B.
    assert s.cap*lift >= s.delta_c and .008*lift < s.delta_c
    print("Baseline frequencies, tariff gap, Clopper–Pearson tail inversions, capacities, rates and outlays passed.")


def test_frontier(h,low,s):
    quality = (h-low)[:,1].sum()
    _, cheapest = compare_welfare_lp(h,low,s,"spending")
    _, efficient = compare_welfare_lp(h,low,s,"resources")
    R_star = efficient["audit_spend"] + efficient["check_spend"]
    entry = cheapest["total_cost"]/quality
    end = efficient["total_cost"]/quality
    kappa = s.audit_cost/s.cap + s.check_cost/s.fine*(1+s.audit_cost/s.cap)
    eta = h[1].sum()/(h-low)[1].sum()
    lam = (eta*(h-low)[1,1]-h[1,1])/(h[1].sum()*kappa)-1
    np.testing.assert_allclose([100*entry,100*(s.delta_c+R_star)/quality,100*end,kappa,eta,lam],
                               [6.40788888,1.68535627,32.28712952,.1024,21.714285714,24.14832],
                               atol=8e-6,rtol=0)
    for value in np.r_[entry-.0001, np.linspace(entry,end,31),end+.001,.10]:
        answer=compare_welfare_lp(h,low,s,"resources",budget=value*quality)
        if value < entry-1e-12:
            assert answer is None
            continue
        _,m = answer
        R = m["audit_spend"]+m["check_spend"]
        expected=max(R_star,(eta*s.delta_c-value*quality)/lam)
        assert abs(R-expected)<1e-9
        assert abs((value*quality-m["total_cost"]) + (m["transfer"]-s.delta_c)
                   -(value*quality-s.delta_c-R))<1e-12
    plan,m=compare_welfare_lp(h,low,s,"resources",budget=.10*quality)
    terms=details(plan)
    assert terms["rho"][0] is None and terms["t_fail"][0] is None and terms["t_pass"][0] is None
    np.testing.assert_allclose([*terms["p"],terms["rho"][1],*terms["s"],terms["t_fail"][1],terms["t_pass"][1]],
                               [0,.30379548,.52,0,.009688718,0,.05],atol=1e-8,rtol=0)
    recorded=json.loads((OUT/"welfare_contract.json").read_text())
    np.testing.assert_allclose([recorded["spending_USD_per_1000"],
                                recorded["joint_surplus_gain_USD_per_1000"]],
                               [1000*m["total_cost"],1000*(.10*quality-s.delta_c-m["audit_spend"]-m["check_spend"])],
                               atol=1e-9,rtol=0)
    # Same-cap example and the absence of a fixed-base purchase under the public-only schedule at V=.10.
    six=replace(s, cap=.06)
    public_price=s.delta_c/(h-low)[1].sum()
    public_outlay=h[1].sum()*public_price
    _,verified = compare_welfare_lp(h,low,six,"spending")
    np.testing.assert_allclose([1000*public_outlay,1000*verified["total_cost"],1000*(verified["audit_spend"]+verified["check_spend"])],
                               [40.17142857,7.35565804,1.26154039],atol=1e-8,rtol=0)
    assert public_outlay > .10*quality > verified["total_cost"]
    print("Independent branch-mixture LP reproduced spending, resources, fixed-budget optima and Appendix D frontier.")


if __name__ == "__main__":
    frame, costs=load_inputs()
    design=frame.loc[frame.split=="design"]
    h,low=matrix(design,"70B"),matrix(design,"8B")
    s=Settings(cap=B, audit_cost=D, check_cost=K, fine=F, delta_c=costs["70B"]-costs["8B"],value=.10)
    test_random_laws()
    test_regression(design,h,low,s)
    test_frontier(h,low,s)
