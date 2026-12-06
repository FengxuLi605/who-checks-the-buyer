"""Reproduce the contract exhibits, bonus sensitivity and cascade exercise from archived pairs."""
import json
from dataclasses import replace

import numpy as np

from contracts import Contract, Settings, details, matrix, metrics, payment_table, solve
from run_analysis import (
    ALPHA, B, D, F, K, INPUT_TOKENS, OUTPUT_TOKENS, OUT, REPLICATES, SEED,
    credible_spread, load_inputs, protected_rule, replay_frozen_rules, write_rows,
)


def design_distances(high, low):
    gap = high - low
    public_tv = float(np.maximum(gap.sum(axis=1), 0.).sum())
    joint_tv = float(np.maximum(gap, 0.).sum())
    largest = max(0., float(gap.max()))
    return public_tv, joint_tv, largest


def incentive_capacity(high, low, settings):
    """Maximum credible expected bonus gap in the full and single-cell families."""
    public_tv, joint_tv, largest = design_distances(high, low)
    b = credible_spread(settings)
    return (settings.cap - b) * public_tv + b * joint_tv, b * largest


def minimum_fines(high, low, settings, max_lower_bound):
    """Minimum collectible fines per violation in USD. None denotes unattainability."""
    public_tv, joint_tv, largest = design_distances(high, low)
    target, cap = settings.delta_c, settings.cap
    if target <= 0:
        raise ValueError("The extra model cost must be positive.")
    if cap * public_tv >= target:
        full = 0.
    elif joint_tv > public_tv and cap * joint_tv >= target:
        full = settings.audit_cost + (target - cap * public_tv) / (joint_tv - public_tv)
    else:
        full = None

    def single(gap):
        return settings.audit_cost + target / gap if gap > 0 and cap * gap >= target else None

    return dict(full=full, single=single(largest), certified_single=single(max(0., max_lower_bound)))


def bonus_sensitivity(cell, tasks, settings, bonuses):
    """Required test and receipt lotteries when only the specified tested cell pays."""
    observed = (cell["high_only"] - cell["low_only"]) / tasks
    gaps = {"design_estimate": observed, "simultaneous_lower_bound": cell["lower_bound"]}
    rows = []
    for bonus in bonuses:
        if not 0 <= bonus <= settings.cap:
            raise ValueError("The tested bonus must lie between zero and the payment cap.")
        rho = (settings.audit_cost + bonus) / settings.fine if settings.fine > 0 else None
        for evidence, gap in gaps.items():
            p = settings.delta_c / (bonus * gap) if bonus * gap > 0 else None
            feasible = p is not None and p <= 1 and rho is not None and rho <= 1
            rows.append(dict(x=cell["x"], y=cell["y"], bonus_USD=bonus, cap_USD=settings.cap,
                             fine_USD=settings.fine, evidence=evidence, qualification_gap=gap,
                             required_test_given_x=p, required_check_given_test=rho,
                             feasible=feasible, feasible_test_rate=p if feasible else None))
    return rows


def welfare_comparison(high, low, holdout_cell_gaps, settings, fitted, protected, value_per_pass):
    """Design-frequency counterfactuals relative to ordering L at the common fee."""
    quality_gain = float((high[:, 1] - low[:, 1]).sum())
    if quality_gain <= 0:
        raise ValueError("A positive functional-pass gap is needed for these break-even values.")
    resource_min = solve(high, low, settings, "verified", objective="resources")
    voluntary_min = solve(high, low, settings, "verified", objective="resources",
                          spending_limit=value_per_pass * quality_gain)
    if resource_min is None or voluntary_min is None:
        raise ArithmeticError("The specified design scenario must admit both welfare comparisons.")
    no_audit = replace(settings, fine=0.)
    price_capacity = incentive_capacity(high, low, no_audit)[0]
    audit_capacity = incentive_capacity(high, low, settings)[0]
    if price_capacity >= settings.delta_c:
        raise ArithmeticError("These design data should put H outside the price-only feasible set.")
    small_base = Contract(np.zeros(len(low)), np.zeros(len(low)), np.zeros(len(low)), np.zeros_like(low))
    scenarios = [
        ("price_only_base", "L", small_base, price_capacity),
        ("audited_minimum_resources", "H", resource_min, audit_capacity),
        ("audited_minimum_buyer_spending", "H", fitted, audit_capacity),
        ("audited_protected_single_cell", "H", protected, audit_capacity),
        ("audited_minimum_resources_with_buyer_participation", "H", voluntary_min, audit_capacity),
    ]
    result = []
    for name, model, plan, capacity in scenarios:
        is_high = model == "H"
        measured = metrics(plan, high if is_high else low, low, settings)
        test_cost = measured["audit_spend"]
        check_cost = measured["check_spend"]
        transfer = measured["transfer"]
        spending = measured["total_cost"]
        production_increment = settings.delta_c if is_high else 0.
        resource_increment = production_increment + test_cost + check_cost
        extra_passes = quality_gain if is_high else 0.
        extra_value = value_per_pass * extra_passes
        buyer_gain = extra_value - spending
        seller_gain = transfer - production_increment
        welfare_gain = extra_value - resource_increment
        np.testing.assert_allclose(buyer_gain + seller_gain, welfare_gain, atol=1e-12, rtol=0)
        result.append(dict(
            policy=name, model=model, split="design",
            full_family_max_seller_bonus_gap_USD_per_order=capacity,
            chosen_schedule_seller_bonus_gap_USD_per_order=float(np.sum((high-low)*payment_table(plan))),
            holdout_frozen_H_minus_L_net_profit_USD_per_1000=1000*(
                np.sum(holdout_cell_gaps*payment_table(plan))-settings.delta_c),
            functional_pass_probability=float((high if is_high else low)[:, 1].sum()),
            additional_functional_passes_per_1000=1000*extra_passes,
            tests_per_1000=1000*measured["audit_rate"],
            receipt_checks_per_1000=1000*measured["check_rate"],
            buyer_test_spend_USD_per_1000=1000*test_cost,
            buyer_receipt_check_spend_USD_per_1000=1000*check_cost,
            verification_resources_USD_per_1000=1000*(test_cost+check_cost),
            bonus_transfer_USD_per_1000=1000*transfer,
            buyer_spending_above_base_USD_per_1000=1000*spending,
            incremental_compute_USD_per_1000=1000*production_increment,
            incremental_total_resources_USD_per_1000=1000*resource_increment,
            joint_break_even_USD_per_additional_pass=resource_increment/extra_passes if is_high else None,
            buyer_break_even_USD_per_additional_pass=spending/extra_passes if is_high else None,
            illustrative_value_USD_per_pass=value_per_pass,
            joint_gain_at_value_USD_per_1000=1000*welfare_gain,
            buyer_gain_at_value_USD_per_1000=1000*buyer_gain,
            seller_gain_over_base_L_at_value_USD_per_1000=1000*seller_gain,
            buyer_participates_at_value=buyer_gain >= -1e-12,
        ))
    return result


def compare_settlement_costs(high, low, settings):
    """Price both ways of inducing H on the same tasks at the same bonus cap."""
    extra_value = settings.value * (high[:, 1].sum() - low[:, 1].sum())
    comparison = dict(bonus_cap_USD=settings.cap, value_per_additional_pass_USD=settings.value,
                      extra_output_value_USD_per_1000=1000*extra_value)
    for name, regime in (("public_only", "private"), ("audited", "verified")):
        plan = solve(high, low, settings, regime, objective="spending")
        if plan is None:
            raise ArithmeticError(f"The design comparison requires a feasible {name} contract.")
        measured = metrics(plan, high, low, settings)
        verification = measured["audit_spend"] + measured["check_spend"]
        comparison[name] = dict(
            terms=details(plan),
            bonus_transfer_USD_per_1000=1000*measured["transfer"],
            verification_resources_USD_per_1000=1000*verification,
            buyer_spending_above_base_USD_per_1000=1000*measured["total_cost"],
            buyer_gain_over_base_L_USD_per_1000=1000*(extra_value - measured["total_cost"]),
            joint_gain_over_base_L_USD_per_1000=1000*(extra_value - settings.delta_c - verification),
        )
    return comparison


def route_replay(frame, costs, bonus, fitted_p):
    """Compare direct high with prespecified cascades at the fitted single-cell offer."""
    eligible_lo = ((frame.x_8B == 1) & (frame.y_8B == 1)).to_numpy()
    eligible_hi = ((frame.x_70B == 1) & (frame.y_70B == 1)).to_numpy()
    n = len(frame)
    alternatives = {
        "all_8B": np.zeros(n, dtype=bool),
        "upgrade_on_quick_fail": frame.x_8B.to_numpy() == 0,
        "upgrade_on_quick_pass": frame.x_8B.to_numpy() == 1,
        "always_upgrade": np.ones(n, dtype=bool),
    }
    rows = []
    for name, upgraded in alternatives.items():
        eligible = np.where(upgraded, eligible_hi, eligible_lo)
        bill = costs["8B"] + upgraded.mean() * costs["70B"]
        saving = costs["70B"] - bill
        slope = bonus * (int(eligible_hi.sum()) - int(eligible.sum())) / n
        # Direct delivery beats this alternative for slope * p >= saving.
        p_min, p_max = 0., 1.
        if slope > 0:
            p_min = max(0., saving / slope)
        elif slope < 0:
            p_max = min(1., saving / slope)
        feasible = p_min <= p_max and (slope != 0 or saving <= 0)
        rows.append(dict(split="design", route=name, tasks=n, low_calls=n,
                         high_calls=int(upgraded.sum()), qualifying=int(eligible.sum()),
                         bill_USD_per_order=bill, direct_minus_route_bill_USD=saving,
                         direct_minus_route_qualifying=int(eligible_hi.sum())-int(eligible.sum()),
                         route_minus_direct_profit_USD_per_1000=1000*(saving - fitted_p*slope),
                         p_min_for_direct=p_min if feasible else None,
                         p_max_for_direct=p_max if feasible else None))
    return rows


def verify_posted_rules(train, holdout, rules, s, gap_lower, rows):
    """Check the fitted terms directly against paired counts and archival regression values."""
    def observed_gap(frame):
        high = (frame.x_70B == 1) & (frame.y_70B == 1)
        low = (frame.x_8B == 1) & (frame.y_8B == 1)
        return (high.sum() - low.sum()) / len(frame)

    p_fit = s.delta_c / (s.cap * observed_gap(train))
    p_protect = s.delta_c / (s.cap * gap_lower)
    holdout_gap = observed_gap(holdout)
    holdout_rows = [row for row in rows if row["split"] == "holdout" and row["contract"] != "Public screen"]
    # The interval endpoints are archived regression checks. They never enter fitting or resampling.
    archived_intervals = [(-1.030622837370242, .608131487889274),
                          (-.23894704481430537, 2.9831588655570833)]
    for rule, p, row, interval in zip(rules, [p_fit, p_protect], holdout_rows, archived_intervals, strict=True):
        np.testing.assert_allclose(rule.audit, [0., p], atol=1e-12, rtol=0)
        np.testing.assert_allclose(rule.check, [0., p * (s.audit_cost + s.cap) / s.fine], atol=1e-12, rtol=0)
        np.testing.assert_allclose(payment_table(rule), [[0., 0.], [0., s.cap * p]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(row["extra_provider_profit_per_1000"], 1000*(s.cap*p*holdout_gap - s.delta_c),
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose([row["boot_lo_per_1000"], row["boot_hi_per_1000"]], interval,
                                   atol=1e-10, rtol=0)


def main():
    data, costs = load_inputs()
    train, holdout = data[data.split == "design"], data[data.split == "holdout"]
    high, low = matrix(train, "70B"), matrix(train, "8B")
    s = Settings(cap=B, delta_c=costs["70B"]-costs["8B"], audit_cost=D, check_cost=K, fine=F, value=0.)
    fitted = solve(high, low, s, "verified")
    protected, bounds = protected_rule(train, high, low, s)
    if fitted is None or protected is None:
        raise ArithmeticError("The archived design must admit both posted contracts at the stated fine.")
    public = Contract(np.zeros(2), np.zeros(2), B * (high.sum(1) > low.sum(1)), np.zeros((2, 2)))
    policies = {"Public screen": public, "Cost-minimizing verified": fitted,
                "Confidence-protected verified": protected}
    OUT.mkdir(exist_ok=True)
    rows, probabilities = replay_frozen_rules(train, holdout, policies, s)
    gap_lower = max(row["lower_bound"] for row in bounds)
    verify_posted_rules(train, holdout, (fitted, protected), s, gap_lower, rows)
    write_rows(OUT / "contracts.csv", rows)
    write_rows(OUT / "paired_outcomes.csv", probabilities)
    write_rows(OUT / "design_cell_bounds.csv", bounds)
    joint_pass = next(row for row in bounds if (row["x"], row["y"]) == (1, 1))
    write_rows(OUT / "bonus_sensitivity.csv", bonus_sensitivity(joint_pass, len(train), s, (0.03, s.cap)))
    holdout_cell_gaps = matrix(holdout, "70B") - matrix(holdout, "8B")
    welfare_rows = welfare_comparison(high, low, holdout_cell_gaps, s, fitted, protected, value_per_pass=.10)
    write_rows(OUT / "welfare_design.csv", welfare_rows)
    thresholds = minimum_fines(high, low, s, gap_lower)
    tx, txy, largest = design_distances(high, low)
    gaps = {"full": txy, "single": largest, "certified_single": gap_lower}
    fine_rows = [dict(family=name, minimum_fine_USD=fine, minimum_fine_cents=100*fine if fine is not None else None,
                      public_TV=tx, joint_TV=txy, design_or_certified_gap=gaps[name])
                 for name, fine in thresholds.items()]
    write_rows(OUT / "fine_thresholds.csv", fine_rows)
    routes = route_replay(train, costs, s.cap, fitted.audit[1])
    write_rows(OUT / "routing_design.csv", routes)
    p_min = max(row["p_min_for_direct"] for row in routes)
    p_max = min(row["p_max_for_direct"] for row in routes)
    if p_min > p_max:
        raise ArithmeticError("The archived routing family has no common feasible test rate.")
    full_cent, single_cent = incentive_capacity(high, low, replace(s, fine=.01))
    policy_costs = [1000 * metrics(rule, high, low, s)["total_cost"] for rule in [fitted, protected]]
    summary = dict(
        design_tasks=len(train), holdout_tasks=len(holdout),
        tariff_scenario=dict(input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS,
                             billing_USD_per_order=costs, extra_USD_per_order=s.delta_c),
        contract_assumptions_USD=dict(common_base_fee=costs["8B"], bonus_cap=B, deep_test=D,
                                      receipt_check=K, fine_per_violation=F),
        public_TV=tx, joint_TV=txy, best_single_cell_gap=largest, max_simultaneous_lower_bound=gap_lower,
        minimum_fines_USD_per_violation=thresholds,
        one_cent_capacity_USD_per_order=dict(full=full_cent, single=single_cent),
        posted_terms={name: details(rule) for name, rule in list(policies.items())[1:]},
        buyer_extra_spending_for_protection_USD_per_1000_design_high=policy_costs[1] - policy_costs[0],
        design_direct_70B=dict(qualifying=int(((train.x_70B == 1) & (train.y_70B == 1)).sum()),
                               low_calls=0, high_calls=len(train), bill_USD_per_order=costs["70B"]),
        design_minimum_p_including_routing=p_min, design_maximum_p_including_routing=p_max,
        bootstrap=dict(replicates=REPLICATES, seed=SEED, confidence=1-ALPHA,
                       method="fixed-policy paired percentile", input_granularity="task pair"),
        six_cent_design_comparison=compare_settlement_costs(high, low, replace(s, cap=.06, value=.10)),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(f"Rebuilt the contract, bonus, welfare and routing comparisons in {OUT}.")


if __name__ == "__main__":
    main()
