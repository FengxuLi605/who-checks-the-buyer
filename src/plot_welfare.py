"""Plot the design welfare frontier after running contract_analysis.py (Matplotlib 3.7+)."""

import csv
from math import isclose
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator


def read_policies(source):
    with source.open(newline="") as stream:
        return {row["policy"]: row for row in csv.DictReader(stream)}


def plot_frontier(policies, destination):
    low = policies["price_only_base"]
    cheapest = policies["audited_minimum_buyer_spending"]
    efficient = policies["audited_minimum_resources"]
    example = policies["audited_minimum_resources_with_buyer_participation"]

    gap = float(efficient["additional_functional_passes_per_1000"])
    cost_low = float(efficient["incremental_total_resources_USD_per_1000"])
    cost_high = float(cheapest["incremental_total_resources_USD_per_1000"])
    entry = 100 * float(cheapest["buyer_break_even_USD_per_additional_pass"])
    flexible_entry = 100 * cost_low / gap
    end = 100 * float(efficient["buyer_break_even_USD_per_additional_pass"])
    example_x = 100 * float(example["illustrative_value_USD_per_pass"])
    example_y = float(example["joint_gain_at_value_USD_per_1000"])

    # Appendix, fixed-base frontier. The cheapest-to-buyer and least-resource
    # contracts span the binding participation segment at design frequencies.
    def voluntary_gain(cents):
        if cents < entry:
            return 0.0
        share = min(1.0, (cents - entry) / (end - entry))
        real_cost = (1 - share) * cost_high + share * cost_low
        return gap * cents / 100 - real_cost

    assert float(low["joint_gain_at_value_USD_per_1000"]) == 0
    assert 0 < flexible_entry < entry < example_x < end
    assert isclose(voluntary_gain(example_x), example_y, abs_tol=1e-8)

    style = {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.linewidth": 0.55,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#87919a",
        "text.color": "#202930",
        "xtick.color": "#37424a",
        "ytick.color": "#37424a",
    }
    teal, copper, slate = "#006a68", "#9a4f20", "#454e56"
    x_max = 14.0
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(5.45, 2.08))
        fig.subplots_adjust(left=0.072, right=0.982, top=0.86, bottom=0.225)
        ax.set(xlim=(0, x_max), ylim=(-0.95, 15.4))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(FixedLocator([0, 4, 8, 12]))
        ax.xaxis.set_major_locator(FixedLocator([0, 2, 4, 6, 8, 10, 12, 14]))
        ax.grid(axis="y", linewidth=0.55, color="#dee4e7")
        ax.tick_params(length=2.3, width=0.55, pad=2.6)
        ax.set_xlabel("Value of one additional functional pass (cents)", labelpad=3)
        ax.set_title("Joint surplus gain ($ per 1,000 orders)", loc="left", pad=3.5,
                     fontsize=8.7, fontweight="medium")

        flexible, = ax.plot([0, flexible_entry, x_max],
                            [0, 0, gap * x_max / 100 - cost_low],
                            color=copper, linewidth=1.45, dashes=(3.3, 2.3),
                            label="Audit available, flexible base fee")
        voluntary, = ax.plot([entry, x_max], [voluntary_gain(entry), voluntary_gain(x_max)],
                             color=teal, linewidth=2.0, label="Audit available, fixed base fee")
        ax.plot([0, entry], [0, 0], color=teal, linewidth=2.0)
        price, = ax.plot([0, x_max], [0, 0], color=slate, linewidth=1.05,
                         dashes=(1.3, 1.7), label="Public pricing alone")
        ax.scatter([entry], [0], s=19, edgecolors=teal, facecolors="white",
                   linewidth=1.05, zorder=5)
        ax.scatter([entry, example_x], [voluntary_gain(entry), example_y], s=19,
                   color=teal, edgecolors="white", linewidth=0.5, zorder=5)

        def label(x, y, tx, ty, words, color):
            ax.annotate(words, (x, y), xytext=(tx, ty), color=color, fontsize=8.0,
                        ha="left", va="center", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.6,
                                        shrinkA=2, shrinkB=3))

        label(flexible_entry, 0, 0.28, 2.35, f"{flexible_entry:.2f}¢", copper)
        label(entry, voluntary_gain(entry), 6.82, 2.25, f"Adopt at {entry:.2f}¢", teal)
        label(example_x, example_y, 10.29, 6.52, f"${example_y:.2f} at {example_x:g}¢", teal)
        ax.legend(handles=[price, voluntary, flexible], loc="upper left", frameon=False,
                  bbox_to_anchor=(0.012, 0.998), borderaxespad=0.0,
                  handlelength=1.85, handletextpad=0.5, labelspacing=0.23, fontsize=8.0)

        destination.mkdir(parents=True, exist_ok=True)
        pdf = destination / "welfare_frontier.pdf"
        png = destination / "welfare_frontier.png"
        fig.savefig(pdf, metadata={"Title": "When does audit increase joint surplus?",
                                   "CreationDate": None, "ModDate": None})
        fig.savefig(png, dpi=300)
        plt.close(fig)
    print(f"Saved {pdf.name} and {png.name} to {destination}.")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    plot_frontier(read_policies(root / "results" / "welfare_design.csv"),
                  root / "latex" / "figures")
