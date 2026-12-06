"""Fit strict and routing-aware contracts on design pairs and replay frozen terms."""

from dataclasses import dataclass

import numpy as np

from contracts import Settings, details, metrics, payment_table, solve
from run_analysis import B, D, F, K, OUT, load_inputs, protected_rule, write_rows


@dataclass
class Policy:
    cells: np.ndarray
    low_calls: int
    high_calls: int
    cost: float

    @property
    def distribution(self):
        return self.cells / self.cells.sum()


def policy_inputs(frame, costs):
    """A cascade's delivered answer is H only when the observed 8B screen triggers."""
    n = len(frame)
    low_cell = 2 * frame.x_8B.to_numpy() + frame.y_8B.to_numpy()
    high_cell = 2 * frame.x_70B.to_numpy() + frame.y_70B.to_numpy()
    policies = {}
    high_masks = {
        "direct_70B": np.ones(n, dtype=bool),
        "direct_8B": np.zeros(n, dtype=bool),
        "upgrade_on_quick_fail": frame.x_8B.to_numpy() == 0,
        "upgrade_on_quick_pass": frame.x_8B.to_numpy() == 1,
        "always_upgrade": np.ones(n, dtype=bool),
    }
    for name, use_high in high_masks.items():
        low_calls = 0 if name == "direct_70B" else n
        high_calls = int(use_high.sum())
        delivered = np.where(use_high, high_cell, low_cell)
        counts = np.bincount(delivered, minlength=4).reshape(2, 2)
        cost = (low_calls * costs["8B"] + high_calls * costs["70B"]) / n
        policies[name] = Policy(counts, low_calls, high_calls, cost)
    return policies


def run():
    pairs, costs = load_inputs()
    train = pairs[pairs.split == "design"]
    splits = {s: policy_inputs(pairs[pairs.split == s], costs) for s in ("design", "holdout")}
    design = splits["design"]
    target = design["direct_70B"]
    high, low = target.distribution, design["direct_8B"].distribution
    settings = Settings(cap=B, delta_c=costs["70B"] - costs["8B"], audit_cost=D, check_cost=K, fine=F)
    rivals = [(r.distribution, target.cost - r.cost) for name, r in design.items()
              if name not in ("direct_70B", "direct_8B")]
    strict_buyer, strict_seller = .0005, .05 * settings.delta_c
    protected, _ = protected_rule(train, high, low, settings)
    offers = {
        "fitted_two_action": solve(high, low, settings, "verified"),
        "protected_single_cell": protected,
        "fitted_routing": solve(high, low, settings, "verified", alternatives=rivals),
        "strict_routing": solve(high, low, settings, "verified", margin=strict_seller,
                                buyer_margin=strict_buyer, alternatives=rivals),
    }
    if any(c is None for c in offers.values()):
        raise ValueError("A specified comparison contract was infeasible on design data.")

    weak_spending = metrics(offers["fitted_two_action"], high, low, settings)["total_cost"]
    margin_rows = []
    for buyer_margin in (0., .0005, .001):
        for seller_share in (0., .05, .10, .20):
            seller_margin = seller_share * settings.delta_c
            c = solve(high, low, settings, "verified", margin=seller_margin, buyer_margin=buyer_margin)
            if c is None:
                raise ValueError("The two-action margin grid should be feasible for these data.")
            m = metrics(c, high, low, settings)
            margin_rows.append(dict(
                buyer_margin_USD_per_assigned_test=buyer_margin,
                seller_margin_fraction_of_extra_compute=seller_share, seller_margin_USD_per_order=seller_margin,
                testing_given_public_pass=c.audit[1], check_given_assigned_public_pass=c.check[1]/c.audit[1],
                verification_USD_per_1000=1000*(m["audit_spend"]+m["check_spend"]),
                spending_above_base_USD_per_1000=1000*m["total_cost"],
                added_spending_vs_weak_USD_per_1000=1000*(m["total_cost"]-weak_spending),
            ))

    terms = []
    for offer, c in offers.items():
        schedule = details(c)
        for x in (0, 1):
            terms.append(dict(offer=offer, public_class=x, **{field: values[x] for field, values in schedule.items()}))

    inputs, payoffs = [], []
    for split, policies in splits.items():
        for name, policy in policies.items():
            inputs.append(dict(split=split, policy=name, tasks=int(policy.cells.sum()),
                               low_calls=policy.low_calls, high_calls=policy.high_calls,
                               inference_USD_per_order=policy.cost,
                               **{f"count_x{x}_y{y}": int(policy.cells[x, y]) for x in (0, 1) for y in (0, 1)}))
        for offer, c in offers.items():
            expected_bonus = payment_table(c)
            # The common fee covers the direct-8B cost; subtract every call actually made.
            profits = {name: costs["8B"] + np.sum(policy.distribution * expected_bonus) - policy.cost
                       for name, policy in policies.items()}
            target_profit = profits["direct_70B"]
            best = max(profits.values())
            for name, policy in policies.items():
                m = metrics(c, policy.distribution, policies["direct_8B"].distribution, settings)
                payoffs.append(dict(
                    split=split, offer=offer, policy=name,
                    bonus_USD_per_1000=1000*m["transfer"],
                    verification_USD_per_1000=1000*(m["audit_spend"]+m["check_spend"]),
                    buyer_spending_above_base_USD_per_1000=1000*m["total_cost"],
                    seller_profit_including_base_USD_per_1000=1000*profits[name],
                    H_minus_policy_profit_USD_per_1000=1000*(target_profit-profits[name]),
                    policy_is_best_response=bool(profits[name] >= best-1e-10),
                    direct_H_is_best_response=bool(target_profit >= best-1e-10)))
    return margin_rows, terms, inputs, payoffs


def main():
    outputs = ("strict_margins", "routing_contract_terms", "routing_policy_inputs", "routing_payoffs")
    for stem, rows in zip(outputs, run(), strict=True):
        write_rows(OUT / f"{stem}.csv", rows)
    print("Rebuilt the strict-margin grid and frozen five-policy replays.")


if __name__ == "__main__":
    main()
