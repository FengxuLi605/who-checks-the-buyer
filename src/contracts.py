"""Bounded contracts with a public test lottery and optional receipt checking."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import linprog


@dataclass(frozen=True)
class Settings:
    cap: float = 1.0
    delta_c: float = 0.04
    audit_cost: float = 0.04
    check_cost: float = 0.12
    fine: float = 2.0
    value: float = 3.0


@dataclass
class Contract:
    audit: np.ndarray
    check: np.ndarray
    unaudited_mass: np.ndarray
    audited_pay_mass: np.ndarray


def public_classes(frame):
    """Return a common row order inferred from the paired public signals."""
    columns = [col for col in frame if col.startswith("x_") and "y_" + col[2:] in frame]
    if not columns or frame.empty:
        raise ValueError("Estimating the outcome distribution requires nonempty public signals.")
    signals = frame[columns].to_numpy().ravel()
    if pd.isna(signals).any():
        raise ValueError("Missing public-class labels.")
    # Keep the original two binary rows even if one class is absent in a sample.
    # factorize sorts mixed numeric/string labels consistently for both actions.
    _, labels = pd.factorize(signals, sort=True)
    return (0, 1) if set(labels) <= {0, 1} else tuple(labels)


def matrix(frame, size, classes=None):
    """Joint X-by-Y frequencies. Pass the same classes across samples or splits."""
    if len(frame) == 0:
        raise ValueError("Cannot estimate an outcome distribution from zero tasks.")
    labels = pd.Index(public_classes(frame) if classes is None else classes, tupleize_cols=False)
    if labels.has_duplicates or labels.hasnans or len(labels) == 0:
        raise ValueError("Public classes must be a nonempty sequence of distinct labels.")
    rows = labels.get_indexer(frame[f"x_{size}"])
    grades = frame[f"y_{size}"].to_numpy()
    if (rows < 0).any() or not np.isin(grades, (0, 1)).all():
        raise ValueError("Every observation needs a listed class and a binary grade.")
    keys = 2 * rows + grades.astype(int)
    return np.bincount(keys, minlength=2 * len(labels)).reshape(len(labels), 2) / len(frame)


def payment_table(c):
    return c.unaudited_mass[:, None] + c.audited_pay_mass


def metrics(c, h, l, s):
    table = payment_table(c)
    transfer = float(np.sum(h * table))
    audit_rate = float(h.sum(axis=1) @ c.audit)
    check_rate = float(h.sum(axis=1) @ c.check)
    cost = transfer + s.audit_cost * audit_rate + s.check_cost * check_rate
    value = s.value * h[:, 1].sum()
    return dict(transfer=transfer, audit_rate=audit_rate, check_rate=check_rate,
                audit_spend=s.audit_cost*audit_rate, check_spend=s.check_cost*check_rate,
                total_cost=cost, principal=value-cost,
                welfare=value-s.delta_c-s.audit_cost*audit_rate-s.check_cost*check_rate,
                ic=float(np.sum((h-l)*table)-s.delta_c), ir=transfer-s.delta_c)


def solve(h, l, s, regime, margin=0.0, *, buyer_margin=0.0, alternatives=(),
          objective="spending", spending_limit=None):
    """Induce H at minimum buyer spending or minimum verification resources.

    An optional cap on buyer spending is above the common base fee per order.
    The check variable is unconditional within x. The nonnegative seller margin
    applies against L and each additional (outcome distribution, H-minus-policy
    inference cost) pair. The buyer margin is per assigned test.
    """
    if regime not in ('commitment', 'private', 'verified', 'uniform_verified'):
        raise ValueError(regime)
    if objective not in ("spending", "resources"):
        raise ValueError(f"Unknown objective: {objective}")
    if not (np.isfinite(margin) and np.isfinite(buyer_margin) and margin >= 0 and buyer_margin >= 0):
        raise ValueError("Incentive margins must be finite and nonnegative.")
    if buyer_margin and regime == "commitment":
        raise ValueError("A buyer deviation margin requires a strategic buyer.")
    # Each signal's five variables: p, z=p*rho, u=(1-p)*s0, v0=p*t0, v1=p*t1.
    h, l = np.asarray(h, dtype=float), np.asarray(l, dtype=float)
    if h.ndim != 2 or h.shape[1] != 2 or h.shape != l.shape or h.shape[0] == 0:
        raise ValueError("Both distributions must have the same nonempty class-by-two shape.")
    classes = h.shape[0]
    n = 5 * classes
    obj = np.zeros(n)
    rows, rhs = [], []
    ih = np.zeros(n)
    bounds = []
    for x in range(classes):
        p, z, u, v0, v1 = range(5*x, 5*x+5)
        ph = h[x].sum()
        obj[p], obj[z] = ph*s.audit_cost, ph*s.check_cost
        ih[[u, v0, v1]] = [ph, *h[x]]
        def add(coeff, limit=0.0):
            r = np.zeros(n)
            for j, val in coeff.items():
                r[j] = val
            rows.append(r)
            rhs.append(limit)
        add({u:1, p:s.cap}, s.cap)
        add({v0:1, p:-s.cap})
        add({v1:1, p:-s.cap})
        add({z:1, p:-1})
        if regime in ('verified','uniform_verified'):
            # Fine is a fixed extra penalty; the reported transfer is always settled.
            add({p:s.audit_cost+buyer_margin, v0:1, v1:-1, z:-s.fine})
            add({p:s.audit_cost+buyer_margin, v1:1, v0:-1, z:-s.fine})
        bounds.extend([(0,0 if regime=='private' else 1),
                       (0,1 if regime in ('verified','uniform_verified') else 0),
                       (0,s.cap),(0,s.cap),(0,s.cap)])
    competitors = [(l, s.delta_c), *alternatives]
    for distribution, cost_difference in competitors:
        rival = np.asarray(distribution, dtype=float)
        if rival.shape != h.shape or not np.isfinite(cost_difference):
            raise ValueError("Alternative policies require a matching distribution and a finite cost difference.")
        lift = h - rival
        row = np.zeros((classes, 5))
        row[:, 2] = rival.sum(axis=1) - h.sum(axis=1)
        row[:, 3:5] = -lift
        rows.append(row.ravel())
        rhs.append(-cost_difference-margin)
    rows.append(-ih)
    rhs.append(-s.delta_c)
    eq, eqrhs = None, None
    if regime == 'uniform_verified' and classes > 1:
        eq = np.zeros((classes - 1, n))
        for x in range(1, classes):
            eq[x - 1, [0, 5 * x]] = [1, -1]
        eqrhs = np.zeros(classes - 1)
    spending = obj + ih
    if spending_limit is not None:
        rows.append(spending)
        rhs.append(spending_limit)
    cost = spending if objective == "spending" else obj
    out=linprog(cost,A_ub=rows,b_ub=rhs,A_eq=eq,b_eq=eqrhs,bounds=bounds,method='highs')
    if out.status==2:
        return None
    if not out.success:
        raise ArithmeticError(out.message)
    v=out.x.reshape(classes, 5)
    c=Contract(v[:,0],v[:,1],v[:,2],v[:,3:5])
    m=metrics(c,h,l,s)
    expected = m["total_cost"] if objective == "spending" else m["audit_spend"]+m["check_spend"]
    assert abs(expected-out.fun)<1e-8 and m['ic']>=margin-1e-8 and m['ir']>=-1e-8
    assert spending_limit is None or m["total_cost"] <= spending_limit + 1e-8
    if regime in ('verified','uniform_verified'):
        assert np.all(s.fine*c.check+1e-8 >= (s.audit_cost+buyer_margin)*c.audit+abs(v[:,3]-v[:,4]))
    for distribution, cost_difference in competitors:
        assert np.sum((h-distribution)*payment_table(c))-cost_difference >= margin-1e-8
    return c


def details(c):
    def ratio(a,b):
        return [None if d < 1e-12 else float(n/d) for n,d in zip(a,b)]
    return {'p':c.audit.tolist(),'rho':ratio(c.check,c.audit),
            's':ratio(c.unaudited_mass,1-c.audit),
            't_fail':ratio(c.audited_pay_mass[:,0],c.audit),
            't_pass':ratio(c.audited_pay_mass[:,1],c.audit)}
