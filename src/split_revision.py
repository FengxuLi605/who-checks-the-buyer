"""Check archived paired statistics and refit contracts on repeated finite-benchmark splits."""
import hashlib
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import binom

from contracts import Settings, matrix, metrics, solve
from run_analysis import ALPHA, B, D, F, K, OUT, REPLICATES, SEED
from run_analysis import cell_bound, load_inputs, protected_rule, write_rows

SPLIT_SEED = 2111204
N_SPLITS = 500
N_DESIGN = 800
CELLS = tuple(product((0, 1), repeat=2))


def paired_cells(frame, split):
    rows = []
    for x, y in CELLS:
        h = (frame.x_70B == x) & (frame.y_70B == y)
        l = (frame.x_8B == x) & (frame.y_8B == y)
        rows.append(dict(split=split, x=x, y=y, tasks=len(frame), n_high=int(h.sum()),
                         n_low=int(l.sum()), high_only=int((h & ~l).sum()),
                         low_only=int((~h & l).sum()), both=int((h & l).sum()),
                         neither=int((~h & ~l).sum())))
    return rows


def verify_baseline_statistics(frame, cells, settings):
    """Independent checks from the two archived records for each benchmark task."""
    for row in cells:
        assert row['high_only'] + row['both'] == row['n_high']
        assert row['low_only'] + row['both'] == row['n_low']
        assert sum(row[k] for k in ('high_only', 'low_only', 'both', 'neither')) == row['tasks']
    design = frame[frame.split == 'design']
    h_counts = [r['n_high'] for r in cells if r['split'] == 'design']
    l_counts = [r['n_low'] for r in cells if r['split'] == 'design']
    assert h_counts == [122, 70, 328, 280] and l_counts == [158, 62, 385, 195]

    # Invert exact one-sided binomial tests, independently of the production beta quantiles.
    # Each coordinate is monotone; bisect the probability parameter on [0,1].
    def invert(count, side):
        lo, hi = 0., 1.
        target = ALPHA / (2 * len(CELLS))
        if side == 'lower' and count == 0:
            return lo
        if side == 'upper' and count == len(design):
            return hi
        for _ in range(60):
            mid = (lo + hi) / 2
            if side == 'lower':
                below = binom.sf(count - 1, len(design), mid) < target
            else:
                below = binom.cdf(count, len(design), mid) > target
            if below:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    for row in cells:
        if row['split'] == 'design':
            lower = invert(row['high_only'], 'lower') - invert(row['low_only'], 'upper')
            _, _, production = cell_bound(design, row['x'], row['y'])
            np.testing.assert_allclose(production, lower, atol=1e-12)
            if (row['x'], row['y']) == (1, 1):
                cell_gap = (row['n_high'] - row['n_low']) / len(design)
                protected_gap = lower
    rates = (settings.delta_c / (B * cell_gap), settings.delta_c / (B * protected_gap))
    rng = np.random.default_rng(SEED)
    replay = pd.read_csv(OUT / 'contracts.csv')
    for split in ('design', 'holdout'):
        f = frame[frame.split == split]
        n = len(f)
        screens = f.x_70B - f.x_8B
        grades = f.y_70B - f.y_8B
        joint = f.x_70B * f.y_70B - f.x_8B * f.y_8B
        # Replicate the published order of six draws, with independently reconstructed gains.
        for j, diffs in enumerate((screens, grades, joint, screens, joint, joint)):
            counts = np.bincount(1 + diffs, minlength=3)
            samples = rng.multinomial(n, counts / n, size=REPLICATES)
            boot_gap = (samples[:, 2] - samples[:, 0]) / n
            if j >= 3:
                name = ('Public screen', 'Cost-minimizing verified', 'Confidence-protected verified')[j-3]
                rate = (1., *rates)[j-3]
                ci = 1000 * (B * rate * np.quantile(boot_gap, [0.025, 0.975]) - settings.delta_c)
                saved = replay[(replay.split == split) & (replay.contract == name)].iloc[0]
                np.testing.assert_allclose(ci, [saved.boot_lo_per_1000, saved.boot_hi_per_1000],
                                           atol=1e-11, rtol=0)


def split_replay(frame, settings):
    """Each permutation resamples whole task IDs without replacement; fit from design only."""
    rng = np.random.Generator(np.random.PCG64(SPLIT_SEED))
    rows = []
    for split_id in range(N_SPLITS):
        order = rng.permutation(len(frame))
        train = frame.iloc[order[:N_DESIGN]]
        hold = frame.iloc[order[N_DESIGN:]]
        h, l = matrix(train, '70B'), matrix(train, '8B')
        h_hold, l_hold = matrix(hold, '70B'), matrix(hold, '8B')
        digest = hashlib.sha256(('\n'.join(sorted(train.task_id)) + '\n').encode()).hexdigest()
        fitted = solve(h, l, settings, 'verified')
        protected, _ = protected_rule(train, h, l, settings)
        for name, rule in (('fitted', fitted), ('protected', protected)):
            row = dict(split_id=split_id, design_ids_sha256=digest, contract=name, issued=rule is not None,
                       p_if_x0=None, p_if_x1=None, design_test_rate_H=None, design_bill_per_1000=None,
                       holdout_test_rate_H=None, holdout_bill_per_1000=None,
                       holdout_seller_gain_per_1000=None, holdout_weak_ic=None)
            if rule is not None:
                design = metrics(rule, h, l, settings)
                outcome = metrics(rule, h_hold, l_hold, settings)
                row.update(p_if_x0=rule.audit[0], p_if_x1=rule.audit[1],
                           design_test_rate_H=design['audit_rate'], design_bill_per_1000=1000*design['total_cost'],
                           holdout_test_rate_H=outcome['audit_rate'], holdout_bill_per_1000=1000*outcome['total_cost'],
                           holdout_seller_gain_per_1000=1000*outcome['ic'], holdout_weak_ic=outcome['ic'] >= -1e-12)
            rows.append(row)
    return rows


def summarize_splits(rows):
    frame = pd.DataFrame(rows)
    out = []
    for name, policies in frame.groupby('contract', sort=False):
        issued = policies[policies.issued]
        summary = dict(contract=name, permutations=len(policies), seed=SPLIT_SEED,
                       issues=len(issued), issuance_fraction=len(issued)/len(policies),
                       holdout_weak_ic_count=int(issued.holdout_weak_ic.sum()),
                       holdout_weak_ic_fraction_given_issue=issued.holdout_weak_ic.mean())
        for key in ('p_if_x0', 'p_if_x1', 'design_test_rate_H', 'design_bill_per_1000',
                    'holdout_test_rate_H', 'holdout_bill_per_1000', 'holdout_seller_gain_per_1000'):
            for pct in (5, 50, 95):
                summary[f'{key}_p{pct}'] = issued[key].quantile(pct / 100)
        out.append(summary)
    return out


def main():
    frame, costs = load_inputs()
    task_numbers = frame.task_id.str.split('/').str[-1].astype(int)
    if task_numbers.tolist() != list(range(1140)):
        raise ValueError('Expected the original numeric task-ID ordering for the repeated split seed')
    settings = Settings(cap=B, audit_cost=D, check_cost=K, fine=F, delta_c=costs['70B']-costs['8B'])
    cells = [r for split in ('design', 'holdout') for r in paired_cells(frame[frame.split == split], split)]
    verify_baseline_statistics(frame, cells, settings)
    rows = split_replay(frame, settings)
    write_rows(OUT / 'cell_frequencies.csv', cells)
    write_rows(OUT / 'split_replays.csv', rows)
    write_rows(OUT / 'split_summary.csv', summarize_splits(rows))
    print(f'Checked paired cells, exact bounds and bootstrap endpoints. Refit both rules on {N_SPLITS} splits.')


if __name__ == '__main__':
    main()
