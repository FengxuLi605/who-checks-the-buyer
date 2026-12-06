"""Independent checks of strict incentives and finite routing, on the paired tasks."""
import unittest
from collections import Counter

import numpy as np
from scipy.optimize import linprog

from contracts import Settings, solve
from routing_revision import policy_inputs, run
from run_analysis import B, D, F, K, load_inputs


def mixture_minimum(high, competitors, settings, seller_margin, buyer_margin):
    """Alternative LP over mixtures of contracts local to one public class.

    Always-test payment pairs form a square clipped by a spread bound. Split at
    equal payments so minimum audit cost is affine on each half. Their vertices,
    plus the two endpoints of never-test, therefore generate the cost minimum.
    """
    terms = [(0., 0., 0., 0.), (0., 0., settings.cap, settings.cap)]
    if settings.fine >= settings.audit_cost + buyer_margin and settings.fine > 0:
        spread = min(settings.cap, settings.fine - settings.audit_cost - buyer_margin)
        for low, up in ((0., 0.), (settings.cap, settings.cap), (0., spread),
                        (settings.cap - spread, settings.cap)):
            check = (settings.audit_cost + buyer_margin + up - low) / settings.fine
            terms.append((1., check, low, up))
            terms.append((1., check, up, low))
    pieces = np.array(terms)
    probabilities = high.sum(axis=1)[:, None]
    payments = pieces[:, 2:].T
    resource = settings.audit_cost*pieces[:, 0] + settings.check_cost*pieces[:, 1]
    objective = (high @ payments + probabilities * resource).ravel()
    bounds = [((rival - high) @ payments).ravel() for rival, _ in competitors]
    targets = [-cost_gap - seller_margin for _, cost_gap in competitors]
    unit_masses = np.kron(np.eye(len(high)), np.ones((1, len(pieces))))
    out = linprog(objective, A_ub=bounds, b_ub=targets, A_eq=unit_masses,
                  b_eq=np.ones(len(high)), bounds=(0, 1), method="highs")
    if out.status == 2:
        return None
    if not out.success:
        raise ArithmeticError(out.message)
    return out.fun


class RoutingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.costs = load_inputs()
        cls.design = policy_inputs(cls.data.loc[cls.data.split == "design"], cls.costs)
        cls.settings = Settings(cap=B, delta_c=cls.costs["70B"]-cls.costs["8B"],
                                audit_cost=D, check_cost=K, fine=F)
        cls.grid, cls.terms, cls.inputs, cls.payoffs = run()

    def test_independent_optima(self):
        hi = self.design["direct_70B"]
        competitors = [(r.distribution, hi.cost-r.cost) for name, r in self.design.items()
                       if name != "direct_70B"]
        for row in self.grid:
            value = mixture_minimum(hi.distribution, competitors[:1], self.settings,
                                    row["seller_margin_USD_per_order"], row["buyer_margin_USD_per_assigned_test"])
            self.assertAlmostEqual(1000*value, row["spending_above_base_USD_per_1000"], places=8)
        for offer, buyer, seller in (("fitted_routing", 0., 0.), ("strict_routing", .0005, .05*self.settings.delta_c)):
            value = mixture_minimum(hi.distribution, competitors, self.settings, seller, buyer)
            reported = next(row for row in self.payoffs if row["split"] == "design"
                            and row["offer"] == offer and row["policy"] == "direct_70B")
            self.assertAlmostEqual(1000*value, reported["buyer_spending_above_base_USD_per_1000"], places=8)
        # An identical delivered answer from always-upgrade costs exactly one extra 8B call.
        common_margin = self.settings.delta_c * .10
        self.assertIsNone(mixture_minimum(hi.distribution, competitors, self.settings, common_margin, .0005))
        self.assertIsNone(solve(hi.distribution, self.design["direct_8B"].distribution, self.settings, "verified",
                                common_margin, alternatives=competitors[1:], buyer_margin=.0005))

    def test_replay_by_task(self):
        terms = {(row["offer"], row["public_class"]): row for row in self.terms}
        inputs = {(row["split"], row["policy"]): row for row in self.inputs}
        checked_profits = {}
        for row in self.payoffs:
            split, offer, policy = row["split"], row["offer"], row["policy"]
            sample = self.data.loc[self.data.split == split]
            cells, low_calls, high_calls = Counter(), 0, 0
            bonus, resources, bill = 0., 0., 0.
            for task in sample.itertuples():
                direct = policy == "direct_70B"
                upgrade = (policy == "always_upgrade" or (policy == "upgrade_on_quick_fail" and task.x_8B == 0)
                           or (policy == "upgrade_on_quick_pass" and task.x_8B == 1))
                low_calls += int(not direct)
                high_calls += int(direct or upgrade)
                x, y = (task.x_70B, task.y_70B) if direct or upgrade else (task.x_8B, task.y_8B)
                bill += (0. if direct else self.costs["8B"]) + (self.costs["70B"] if direct or upgrade else 0.)
                cells[x, y] += 1
                t = terms[offer, x]
                p, rho = t["p"], t["rho"] or 0.
                pay = (t["t_pass"] if y else t["t_fail"]) or 0.
                bonus += (1-p)*(t["s"] or 0.) + p*pay
                resources += p*(D+rho*K)
            n = len(sample)
            inp = inputs[split, policy]
            self.assertEqual((low_calls,high_calls), (inp["low_calls"],inp["high_calls"]))
            for x in (0, 1):
                for y in (0, 1):
                    self.assertEqual(cells[x, y], inp[f"count_x{x}_y{y}"])
            self.assertAlmostEqual(bill/n, inp["inference_USD_per_order"], places=11)
            profit = 1000*(n*self.costs["8B"] + bonus - bill)/n
            checked_profits[split, offer, policy] = profit
            self.assertAlmostEqual(profit, row["seller_profit_including_base_USD_per_1000"], places=9)
            self.assertAlmostEqual(1000*resources/n, row["verification_USD_per_1000"], places=9)
            self.assertAlmostEqual(1000*(bonus+resources)/n, row["buyer_spending_above_base_USD_per_1000"], places=9)
        for row in self.payoffs:
            split, offer, policy = row["split"], row["offer"], row["policy"]
            lead = checked_profits[split, offer, "direct_70B"] - checked_profits[split, offer, policy]
            self.assertAlmostEqual(lead, row["H_minus_policy_profit_USD_per_1000"], places=9)

    def test_assignment_and_seller_margins(self):
        for r in self.terms:
            if r["p"] == 0:
                continue
            buyer_margin = .0005 if r["offer"] == "strict_routing" else 0.
            room = F*r["rho"] - D - abs(r["t_fail"] - r["t_pass"])
            self.assertGreaterEqual(room, buyer_margin - 1e-12)
        for r in self.payoffs:
            if r["split"] == "design" and r["offer"] == "strict_routing" and r["policy"] != "direct_70B":
                self.assertGreaterEqual(r["H_minus_policy_profit_USD_per_1000"], 1000*.05*self.settings.delta_c-1e-8)


if __name__ == "__main__":
    unittest.main()
