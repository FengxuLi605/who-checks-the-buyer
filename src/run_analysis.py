"""Shared statistical procedures from the original dollar-calibrated market replay."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from contracts import Contract, metrics, matrix, payment_table

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
B, D, K, F = 0.05, 0.002, 0.006, 0.10
INPUT_TOKENS, OUTPUT_TOKENS = 1000, 500
ALPHA = 0.05
REPLICATES = 20000
SEED = 2111127
PUBLIC_CLASSES = (0, 1)


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_inputs():
    folder = ROOT / "data"
    filename = folder / "paired_tasks.csv"
    manifest = json.loads((folder / "sources.json").read_text())
    if hashlib.sha256(filename.read_bytes()).hexdigest() != manifest["paired_csv_sha256"]:
        raise ValueError("Paired-task checksum differs from the archive manifest.")
    data = pd.read_csv(filename)
    if not data.task_id.is_unique or data.split.value_counts().to_dict() != {"design": 800, "holdout": 340}:
        raise ValueError("Pairs must have distinct task IDs and the original split.")
    terms = json.loads((folder / "public_terms.json").read_text())
    costs = {model: (tariff["input"] * INPUT_TOKENS + tariff["output"] * OUTPUT_TOKENS) / 1_000_000
             for model, tariff in terms["tariffs"].items()}
    return data, costs


def mean_interval(values, rng):
    """Original paired percentile bootstrap of a fixed rule; group identical scores."""
    outcomes, counts = np.unique(values, return_counts=True)
    n = counts.sum()
    resamples = rng.multinomial(n, counts / n, size=REPLICATES)
    means = resamples @ outcomes / n
    return np.quantile(means, (ALPHA / 2, 1 - ALPHA / 2)).tolist()


def cell_bound(frame, x, y, number_of_cells=4, alpha=ALPHA):
    """Simultaneous lower bound for a paired qualification gap in a prespecified cell."""
    high = ((frame.x_70B == x) & (frame.y_70B == y)).astype(int)
    low = ((frame.x_8B == x) & (frame.y_8B == y)).astype(int)
    diffs = high - low
    n = len(frame)
    if n == 0 or number_of_cells < 1 or not 0 < alpha < 1:
        raise ValueError("Confidence bounds require data, at least one cell, and 0 < alpha < 1.")
    up, down = int((diffs == 1).sum()), int((diffs == -1).sum())
    tail = alpha / (2 * number_of_cells)
    lower_up = 0. if up == 0 else beta.ppf(tail, up, n-up+1)
    upper_down = 1. if down == n else beta.ppf(1-tail, down+1, n-down)
    return up, down, float(lower_up-upper_down)


def credible_spread(settings):
    return min(settings.cap, max(0., settings.fine - settings.audit_cost))


def protected_rule(train, high, low, settings, *, classes=PUBLIC_CLASSES, alpha=ALPHA):
    """Fit the least estimated spending among certified single-cell offers, or abstain.

    Classes must be prespecified. Equal costs select the first class in that order,
    then the smaller grade. Contract.check stores p times the conditional check rate.
    """
    classes = tuple(classes)
    if not np.array_equal(matrix(train, "70B", classes), high) or not np.array_equal(
            matrix(train, "8B", classes), low):
        raise ValueError("Design matrices must match the paired data and prespecified class order.")
    if settings.delta_c <= 0:
        raise ValueError("The extra model cost must be positive.")
    b = credible_spread(settings)
    rho = (settings.audit_cost + b) / settings.fine if b > 0 else None
    best, best_cost = None, float("inf")
    bounds = []
    for i, x in enumerate(classes):
        for y in (0, 1):
            up, down, lower = cell_bound(train, x, y, 2 * len(classes), alpha)
            p = settings.delta_c / (b * lower) if b > 0 and lower > 0 else None
            feasible = p is not None and p <= 1
            bounds.append(dict(x=x, y=y, high_only=up, low_only=down, lower_bound=lower,
                               required_p=p, feasible=feasible))
            if feasible:
                audit = np.zeros(len(classes))
                audit[i] = p
                pay = np.zeros((len(classes), 2))
                pay[i, y] = b * p
                policy = Contract(audit, audit * rho, np.zeros(len(classes)), pay)
                cost = metrics(policy, high, low, settings)["total_cost"]
                if cost < best_cost:
                    best, best_cost = policy, cost
    return best, bounds


def replay_frozen_rules(train, holdout, policies, settings):
    """Replay screens and then policies in the archived order to reproduce the RNG stream."""
    rows, probabilities = [], []
    rng = np.random.default_rng(SEED)
    for split, frame in (("design", train), ("holdout", holdout)):
        h, l = matrix(frame, "70B"), matrix(frame, "8B")
        for label, event in [
                ("public screen", lambda x, y: x), ("deep-test pass", lambda x, y: y),
                ("screen and deep-test pass", lambda x, y: x * y)]:
            ea, eb = event(frame.x_70B, frame.y_70B), event(frame.x_8B, frame.y_8B)
            ci = mean_interval((ea - eb).to_numpy(), rng)
            probabilities.append(dict(split=split, event=label, tasks=len(frame), count_70B=int(ea.sum()),
                                      count_8B=int(eb.sum()), gap=float((ea-eb).mean()),
                                      paired_boot_lo=ci[0], paired_boot_hi=ci[1]))
        for name, rule in policies.items():
            w = payment_table(rule)
            gain = w[frame.x_70B, frame.y_70B] - w[frame.x_8B, frame.y_8B] - settings.delta_c
            lo, hi = mean_interval(gain, rng)
            stat = metrics(rule, h, l, settings)
            rows.append(dict(split=split, contract=name, tasks=len(frame), p_if_screen_0=rule.audit[0],
                             p_if_screen_1=rule.audit[1],
                             rho_if_tested_screen_1=rule.check[1]/rule.audit[1] if rule.audit[1] else None,
                             deep_tests_per_1000_high=1000*stat["audit_rate"],
                             record_checks_per_1000_high=1000*stat["check_rate"],
                             principal_expenditure_above_base_per_1000_high=1000*stat["total_cost"],
                             extra_provider_profit_per_1000=1000*gain.mean(),
                             boot_lo_per_1000=1000*lo, boot_hi_per_1000=1000*hi))
    return rows, probabilities


if __name__ == "__main__":
    from contract_analysis import main
    main()
