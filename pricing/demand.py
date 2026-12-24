"""Demand model: how weekly sales react to every price on the shelf.

For product b in store s and week t:

    log(sales) = store level + sum_k E[b, k] * log(price_k)
                 + deal + feature + season + error

E is the elasticity matrix. Two rules from shopping behaviour are built in:
  * other juices are substitutes, so E[b, k] >= 0 when k is not b
  * raising every price together cannot raise sales, so each row sums to <= 0

Both are imposed exactly with a change of variables:
    -E[b, b] = extra + sum of the cross effects,  with extra >= 0.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .data import PRICE_COLS

WEEKS_PER_YEAR = 52.18


def design(df, b, use_price=True):
    """Columns of the regression. Returns (matrix, number of price columns)."""
    cols = []
    if use_price:
        logp = np.log(df[PRICE_COLS].to_numpy())
        own = logp[:, b - 1]
        cols = [-own] + [logp[:, k] - own for k in range(logp.shape[1]) if k != b - 1]
    n_price = len(cols)
    angle = 2 * np.pi * df["week"].to_numpy() / WEEKS_PER_YEAR
    cols += [df["deal"].to_numpy(), df["feat"].to_numpy(), np.sin(angle), np.cos(angle)]
    return np.column_stack(cols), n_price


def solve(gram, xty, n_price):
    """Least squares from sums of squares, with price coefficients >= 0."""
    k = len(xty)
    lower = np.r_[np.zeros(n_price), np.full(k - n_price, -np.inf)]
    chol = np.linalg.cholesky(gram + 1e-6 * np.eye(k))
    fit = lsq_linear(chol.T, np.linalg.solve(chol, xty), (lower, np.full(k, np.inf)))
    return fit.x


def elasticity_row(coef, b, n):
    row = np.insert(coef[1:n], b - 1, 0.0)
    row[b - 1] = -coef[:n].sum()
    return row


@dataclass
class ProductModel:
    b: int
    coef: np.ndarray
    x_mean: pd.DataFrame   # store averages, used as store levels
    y_mean: pd.Series
    smear: float           # corrects the bias of exp(log prediction)
    use_price: bool

    @property
    def elasticities(self):
        return elasticity_row(self.coef, self.b, len(PRICE_COLS))

    def with_elasticities(self, row):
        """The same model with another row of elasticities."""
        coef, n = self.coef.copy(), len(row)
        coef[0] = -row.sum()
        coef[1:n] = np.delete(row, self.b - 1)
        return replace(self, coef=coef)

    def predict(self, df):
        """Expected log(ounces) and ounces. NaN for stores never seen."""
        x, _ = design(df, self.b, self.use_price)
        stores = df["store"].to_numpy()
        log = (self.y_mean.reindex(stores).to_numpy()
               + (x - self.x_mean.reindex(stores).to_numpy()) @ self.coef)
        return log, np.exp(log) * self.smear


def fit_product(df, b, use_price=True):
    d = df[df["brand"] == b]
    x, n = design(d, b, use_price)
    y, stores = d["logmove"].to_numpy(), d["store"].to_numpy()
    x_mean = pd.DataFrame(x).groupby(stores).mean()
    y_mean = pd.Series(y).groupby(stores).mean()
    xd, yd = x - x_mean.loc[stores].to_numpy(), y - y_mean.loc[stores].to_numpy().copy()
    coef = solve(xd.T @ xd, xd.T @ yd, n)
    return ProductModel(b, coef, x_mean, y_mean, np.exp(yd - xd @ coef).mean(), use_price)


def market_share(df):
    """Each product's share of dollar sales."""
    sales = (df["price"] * df["packs"]).groupby(df["brand"]).sum()
    return (sales / sales.sum()).to_numpy()


def shrink(E, share, weight=0.5):
    """Pull the switching effects part of the way towards a simple pattern.

    How much a product reacts to its own price repeats well from one period to
    the next. Which rival its buyers switch to does not. So the total switching
    of each product is kept, but it is spread half as estimated and half in
    proportion to the rivals' market shares. Works on one matrix or a stack.
    """
    n = E.shape[-1]
    off = ~np.eye(n, dtype=bool)
    cross = E * off
    pattern = share * off
    pattern = pattern / pattern.sum(axis=1, keepdims=True)
    simple = cross.sum(axis=-1, keepdims=True) * pattern
    return E * ~off + (1 - weight) * cross + weight * simple


def elasticity_matrix(df):
    n = len(PRICE_COLS)
    return np.array([fit_product(df, b).elasticities for b in range(1, n + 1)])


def bootstrap_matrices(df, draws=500, block=4, seed=0):
    """Refit on resampled blocks of weeks and return an array (draws, n, n).

    Whole weeks are resampled because the chain changes a price in nearly all
    stores at once. Treating every store row as separate evidence would make
    the ranges far too narrow.
    """
    n = len(PRICE_COLS)
    weeks = np.sort(df["week"].unique())
    pos = {w: i for i, w in enumerate(weeks)}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(weeks) / block))
    counts = np.zeros((draws, len(weeks)))
    for d in range(draws):
        starts = rng.integers(0, len(weeks), n_blocks)
        idx = (starts[:, None] + np.arange(block)).ravel()[:len(weeks)] % len(weeks)
        counts[d] = np.bincount(idx, minlength=len(weeks))
    out = np.zeros((draws, n, n))
    for b in range(1, n + 1):
        d = df[df["brand"] == b]
        x, k = design(d, b)
        stores = d["store"].to_numpy()
        z = np.column_stack([x, d["logmove"].to_numpy(), np.ones(len(d))])
        means = pd.DataFrame(z).groupby(stores).mean().loc[stores].to_numpy().copy()
        means[:, -1] = 0                                # keep a constant term
        z = z - means
        gram = np.zeros((len(weeks), z.shape[1], z.shape[1]))
        w = d["week"].map(pos).to_numpy()
        for t in np.unique(w):
            gram[t] = z[w == t].T @ z[w == t]
        for i in range(draws):
            g = np.tensordot(counts[i], gram, 1)
            g = g - np.outer(g[:, -1], g[-1]) / g[-1, -1]   # remove the constant
            p = x.shape[1]
            out[i, b - 1] = elasticity_row(solve(g[:p, :p], g[:p, p], k), b, n)
    return out
