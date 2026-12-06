"""One-at-a-time design calibrations and the complete fixed-budget welfare contract."""
import argparse
import csv
from dataclasses import replace
import json

import numpy as np

from contract_analysis import incentive_capacity
from contracts import Settings, details, matrix, metrics, solve
from run_analysis import B, D, F, K, INPUT_TOKENS, OUTPUT_TOKENS, OUT, ROOT, load_inputs, write_rows


def tariff_gap(tariffs, inputs, outputs):
    return ((tariffs["70B"]["input"] - tariffs["8B"]["input"]) * inputs
            + (tariffs["70B"]["output"] - tariffs["8B"]["output"]) * outputs) / 1_000_000


def calibrations(tariffs):
    base = Settings(cap=B, fine=F, audit_cost=D, check_cost=K, value=.10,
                    delta_c=tariff_gap(tariffs, INPUT_TOKENS, OUTPUT_TOKENS))
    yield "baseline", base, INPUT_TOKENS, OUTPUT_TOKENS
    for factor, values in (
            ("cap", [.03, .06]), ("fine", [.002, .01, .04, .20]),
            ("audit_cost", [.001, .004, .010]), ("check_cost", [.003, .012, .040]),
            ("delta_c", [.0015, .003, .006]), ("value", [.015, .04, .07, .15])):
        for value in values:
            yield factor, replace(base, **{factor: value}), INPUT_TOKENS, OUTPUT_TOKENS
    for inputs, outputs in [(500, OUTPUT_TOKENS), (2000, OUTPUT_TOKENS),
                             (INPUT_TOKENS, 250), (INPUT_TOKENS, 1000)]:
        gap = tariff_gap(tariffs, inputs, outputs)
        factor = "input_tokens" if inputs != INPUT_TOKENS else "output_tokens"
        yield factor, replace(base, delta_c=gap), inputs, outputs


def replay(high, low, settings, factor, inputs, outputs):
    s = settings
    quality = float((high[:, 1] - low[:, 1]).sum())
    public_capacity = s.cap * float(np.maximum((high - low).sum(axis=1), 0.).sum())
    full, single = incentive_capacity(high, low, s)
    record = dict(varied=factor, B=s.cap, F=s.fine, d=s.audit_cost, k=s.check_cost,
                  delta_c=s.delta_c, input_tokens=inputs, output_tokens=outputs, V=s.value,
                  public_capacity=public_capacity, full_capacity=full, single_capacity=single,
                  public_can_induce_H=(public_capacity >= s.delta_c - 1e-12))
    cheapest = solve(high, low, s, "verified")
    record.update(verified_can_induce_H=cheapest is not None, min_buyer_cost_per_1000=None,
                  min_resources_per_1000=None, buyer_entry_cents=None, joint_entry_cents=None,
                  fixed_base_choose_H=False, flexible_base_choose_H=False,
                  fixed_base_joint_gain_per_1000=0., flexible_base_joint_gain_per_1000=0.)
    if cheapest is None:
        return record, None
    outlay = metrics(cheapest, high, low, s)["total_cost"]
    resource_plan = solve(high, low, s, "verified", objective="resources")
    m = metrics(resource_plan, high, low, s)
    resources = m["audit_spend"] + m["check_spend"]
    budget = s.value * quality
    voluntary = solve(high, low, s, "verified", objective="resources", spending_limit=budget)
    joint_flexible = budget - s.delta_c - resources
    record.update(min_buyer_cost_per_1000=1000*outlay, min_resources_per_1000=1000*resources,
                  buyer_entry_cents=100*outlay/quality, joint_entry_cents=100*(s.delta_c+resources)/quality,
                  fixed_base_choose_H=voluntary is not None, flexible_base_choose_H=joint_flexible >= -1e-12,
                  flexible_base_joint_gain_per_1000=1000*max(0., joint_flexible))
    if voluntary is not None:
        mv = metrics(voluntary, high, low, s)
        record["fixed_base_joint_gain_per_1000"] = 1000*(budget-s.delta_c-mv["audit_spend"]-mv["check_spend"])
    return record, voluntary


def generate():
    pairs, _ = load_inputs()
    design = pairs.loc[pairs.split == "design"]
    high, low = matrix(design, "70B"), matrix(design, "8B")
    tariffs = json.loads((ROOT/"data"/"public_terms.json").read_text())["tariffs"]
    results = []
    for factor, s, inputs, outputs in calibrations(tariffs):
        row, voluntary = replay(high, low, s, factor, inputs, outputs)
        results.append(row)
        if factor == "baseline":
            m = metrics(voluntary, high, low, s)
            welfare_terms = dict(public_class_order=[0, 1], conditional_terms=details(voluntary),
                                 inactive_branches="null", V_USD_per_pass=s.value,
                                 spending_USD_per_1000=1000*m["total_cost"],
                                 verification_USD_per_1000=1000*(m["audit_spend"]+m["check_spend"]),
                                 seller_IC_gap_USD_per_1000=1000*m["ic"],
                                 seller_gain_vs_no_bonus_L_USD_per_1000=1000*m["ir"],
                                 joint_surplus_gain_USD_per_1000=row["fixed_base_joint_gain_per_1000"])
    OUT.mkdir(parents=True, exist_ok=True)
    write_rows(OUT/"economic_sensitivity.csv", results)
    (OUT/"welfare_contract.json").write_text(json.dumps(welfare_terms, indent=2, allow_nan=False)+"\n")
    print(f"Wrote {len(results)} one-at-a-time design calibrations and the baseline welfare contract.")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (OUT/"economic_sensitivity.csv").open() as src:
        rows = list(csv.DictReader(src))
    examples = [
        ("baseline", "B", .05, "Baseline"),
        ("cap", "B", .06, "Bonus cap 6¢"),
        ("fine", "F", .04, "Fine 4¢"),
        ("audit_cost", "d", .004, "Test cost 0.4¢"),
        ("check_cost", "k", .012, "Check cost 1.2¢"),
        ("delta_c", "delta_c", .003, "Extra compute 0.3¢"),
        ("input_tokens", "input_tokens", 500, "500 input tokens"),
        ("output_tokens", "output_tokens", 1000, "1,000 output tokens"),
    ]
    fig, ax = plt.subplots(figsize=(5.65, 2.8))
    colors = ("#a2471a", "#006967")
    for y, (factor, field, val, label) in enumerate(examples):
        r = next(r for r in rows if r["varied"] == factor and float(r[field]) == val)
        left, right = float(r["joint_entry_cents"]), float(r["buyer_entry_cents"])
        ax.plot([left, right], [y, y], color="#b2b9bf", lw=1.8, zorder=1)
        ax.scatter(left, y, color=colors[0], s=27, marker="s", zorder=2,
                   label="Negotiable base fee" if y == 0 else None)
        ax.scatter(right, y, color=colors[1], s=30, zorder=2,
                   label="Fixed base fee" if y == 0 else None)
    ax.axvline(10, color="#707780", lw=.8, ls="--")
    ax.set_yticks(range(len(examples)), [r[-1] for r in examples])
    ax.invert_yaxis()
    ax.set(xlim=(0, None), xlabel="Break-even value of one additional functional pass (cents)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(.50,1.20), ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.28,right=.97,bottom=.20,top=.85)
    target = ROOT / "latex" / "figures" / "economic_sensitivity.pdf"
    fig.savefig(target,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    print(f"Wrote {target.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Render existing scenario results with Matplotlib")
    if parser.parse_args().plot:
        plot()
    else:
        generate()
