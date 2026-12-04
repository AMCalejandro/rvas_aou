from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

GRID = 10.0 ** (-np.arange(0, 17) / 4.0)          # 1 ... 1e-4,
T0 = 1e-4                                          # smallest threshold the factor is fitted at
MIN_EXPECTED_AT_T0 = 5.0                           # null genes expected below T0 for a curve to be fitted
_FINE = np.logspace(-12, 0, 2401)
_TAIL = GRID <= 1e-2 * 1.0001
_BODY = ~_TAIL | (GRID > 0.0099)


def null_counts(p) -> (np.ndarray, int):
    """Cumulative counts of null p-values at or below each grid threshold, and the number of p-values."""
    p = np.asarray(p, dtype=float)
    p = p[~np.isnan(p)]
    return np.array([(p <= t).sum() for t in GRID], dtype=float), len(p)


def fit_curve(obs: np.ndarray, n: int) -> Optional[dict]:
    """Calibration curve from pooled null counts; None when the nulls are too few to fit the tail."""
    if n * T0 < MIN_EXPECTED_AT_T0:
        return None
    f_emp = obs / (n * GRID)
    x = -np.log10(GRID[_TAIL]) - 2.0                # 0 at 1e-2, 2 at 1e-4
    e, o = n * GRID[_TAIL], obs[_TAIL]

    def nll(th):
        mu = e * np.exp(th[0] + th[1] * x)
        return (mu - o * np.log(mu)).sum()
    a, b = minimize(nll, [0.1, 0.1], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9}).x

    def factor(t, floor_t):
        body = np.interp(-np.log10(np.clip(t, 1e-2, 1)), -np.log10(GRID[_BODY]), f_emp[_BODY])
        model = np.maximum(np.exp(a + b * (-np.log10(np.clip(t, floor_t, 1e-2)) - 2.0)), 1.0)
        return np.where(t >= 1e-2, body, model)

    maps = {ex: np.minimum(np.maximum.accumulate(_FINE * factor(_FINE, 1e-7 if ex else T0)), 1.0)
            for ex in (False, True)}
    return dict(n=n, obs=obs, f_emp=f_emp, intercept=a, slope=b, maps=maps,
                f_tail=float(max(np.exp(a + 2.0 * b), 1.0)))


def calibrate(curve: dict, p, extrapolate: bool = False) -> np.ndarray:
    """p_cal for an array of p-values (NaN kept)."""
    p = np.asarray(p, dtype=float)
    m = curve["maps"][bool(extrapolate)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.exp(np.interp(np.log(np.clip(p, _FINE[0], 1)), np.log(_FINE), np.log(m)))
        out = np.where(p < _FINE[0], p * m[0] / _FINE[0], out)
    return np.where(np.isnan(p), np.nan, out)


def raw_p_for(curve: dict, alpha: float, extrapolate: bool = False) -> float:
    """Largest raw p whose calibrated value is still below alpha."""
    return float(_FINE[max(np.searchsorted(curve["maps"][bool(extrapolate)], alpha) - 1, 0)])


class NullCalibration:
    """Curves for several p-value columns from per-null-phenotype counts, with leave-one-null-out.

    counts: {null phenotype: {column: null_counts(p)}}. A null phenotype is calibrated with the curve
    fitted on the other null phenotypes, so the null checks of the report are not fitted to themselves.
    Real phenotypes use the curve fitted on all of them.
    """

    def __init__(self, counts: Dict[str, dict], columns):
        self.counts, self.columns = counts, list(columns)
        self._total = {c: (sum(v[c][0] for v in counts.values()), sum(v[c][1] for v in counts.values()))
                       for c in self.columns} if counts else {}
        self._full = {c: fit_curve(*self._total[c]) for c in self.columns} if counts else {}

    @property
    def ok(self) -> bool:
        return bool(self._full) and all(v is not None for v in self._full.values())

    def curve(self, column: str, leave_out: Optional[str] = None) -> Optional[dict]:
        if leave_out is None or leave_out not in self.counts:
            return self._full[column]
        obs, n = self._total[column]
        o1, n1 = self.counts[leave_out][column]
        return fit_curve(obs - o1, n - n1) or self._full[column]

    def apply(self, d: pd.DataFrame, pheno: str) -> pd.DataFrame:
        """Adds <column>_raw (the p as read) and replaces <column> by its calibrated value."""
        d = d.copy()
        for c in self.columns:
            d[f"{c}_raw"] = d[c]
            d[c] = calibrate(self.curve(c, leave_out=pheno), d[c].to_numpy())
        return d

    def table(self, alpha: float) -> pd.DataFrame:
        rows = []
        for c in self.columns:
            cv = self._full[c]
            r = dict(column=c, n_null_phenotypes=len(self.counts), n_null_genes=cv["n"])
            for i, t in enumerate(GRID):
                if i % 4 == 0 and i > 0:
                    r[f"factor_at_{t:.0e}"] = cv["f_emp"][i]
            r.update({"fitted_slope_per_decade": cv["slope"], "factor_below_1e-4": cv["f_tail"],
                      "raw_p_for_alpha": raw_p_for(cv, alpha),
                      "raw_p_for_alpha_extrapolated": raw_p_for(cv, alpha, extrapolate=True)})
            rows.append(r)
        return pd.DataFrame(rows)
