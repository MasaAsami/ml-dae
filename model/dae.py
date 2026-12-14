"""
CCR (constant returns to scale) DEA efficiency solver.

For each DMU i the input-oriented CCR ratio program

    theta_i = max_{u, v >= 0}  (u . y_i) / (v . x_i)
              s.t.             (u . y_k) / (v . x_k) <= 1   for every DMU k

is solved exactly through its Charnes-Cooper linearisation (multiplier form)

    theta_i = max_{u, v >= 0}  u . y_i
              s.t.             v . x_i = 1,
                               u . y_k - v . x_k <= 0      for every DMU k,

which is a linear program solved with SciPy's HiGHS solver.  Because the LP is
convex, the solution is a global optimum and theta_i lies in (0, 1] by
construction.  If the solver reports anything other than success, an error is
raised instead of silently returning an invalid score.

Usage
-----
    dea = DEA(inputs, outputs)   # arrays of shape (n_units, n_inputs) / (n_units, n_outputs)
    dea.fit()
    dea.efficiency               # array of shape (n_units, 1)
"""
import numpy as np
from scipy.optimize import linprog

# Numerical tolerance used to validate scores returned by the LP solver.
_TOL = 1e-6


def ccr_efficiency(inputs, outputs):
    """Return the CCR efficiency score of every DMU (1-D array of length n).

    Parameters
    ----------
    inputs : array-like, shape (n_units, n_inputs), strictly positive
    outputs : array-like, shape (n_units, n_outputs), non-negative
    """
    X = np.asarray(inputs, dtype=float)
    Y = np.asarray(outputs, dtype=float)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("inputs and outputs must be 2-D arrays with the same number of rows")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError("inputs and outputs must be finite")
    if np.any(X <= 0) or np.any(Y < 0):
        raise ValueError("DEA requires strictly positive inputs and non-negative outputs")

    n, m = X.shape
    r = Y.shape[1]
    # Decision vector z = (u_1..u_r, v_1..v_m); all weights are non-negative.
    A_ub = np.hstack([Y, -X])          # u . y_k - v . x_k <= 0  for all k
    b_ub = np.zeros(n)
    bounds = [(0, None)] * (r + m)

    eff = np.empty(n)
    for i in range(n):
        c = np.concatenate([-Y[i], np.zeros(m)])          # maximise u . y_i
        A_eq = np.concatenate([np.zeros(r), X[i]])[None]  # v . x_i = 1
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                      bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(f"DEA LP failed for unit {i}: {res.message}")
        eff[i] = -res.fun

    # Remove round-off and validate: every score must lie in (0, 1].
    if np.any(eff <= 0) or np.any(eff > 1 + _TOL):
        raise RuntimeError(f"invalid DEA scores: min={eff.min()}, max={eff.max()}")
    return np.minimum(eff, 1.0)


class DEA(object):
    """Thin object wrapper around :func:`ccr_efficiency` (kept for notebook compatibility)."""

    def __init__(self, inputs, outputs):
        self.inputs = np.asarray(inputs, dtype=float)
        self.outputs = np.asarray(outputs, dtype=float)
        self.n = self.inputs.shape[0]
        self.m = self.inputs.shape[1]
        self.r = self.outputs.shape[1]
        self.efficiency = np.zeros((self.n, 1), dtype=float)
        self.names = []

    def name_units(self, names):
        assert self.n == len(names)
        self.names = names

    def fit(self):
        self.efficiency = ccr_efficiency(self.inputs, self.outputs).reshape(-1, 1)
        return self
