"""Turn elasticities into prices.

Prices are expressed as multipliers m of today's regular price. When prices
move to m, expected sales of product b are multiplied by prod_k m_k ** E[b, k],
so weekly category profit is

    sum_b  scale_b(m) * (m_b * revenue_b - cost_b)

where revenue_b and cost_b are today's weekly totals over all stores.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .data import IDS

MAX_MOVE = 0.10        # never go further than 10% from today's price
MIN_PRICES = 5         # a product needs this many different regular prices
MIN_WEEKS = 2          # each of them used in at least this many weeks
MIN_AGREEMENT = 0.90   # share of reruns that must agree on the direction


@dataclass
class Baseline:
    price: np.ndarray    # average regular price per pack
    unit_cost: np.ndarray
    packs: np.ndarray    # chain sales in a normal week
    revenue: np.ndarray
    cost: np.ndarray
    low: np.ndarray      # allowed multipliers
    high: np.ndarray
    n_prices: np.ndarray


def regular_weeks(df):
    return df[(df["deal"] == 0) & (df["feat"] == 0)]


def count_prices(chain_prices):
    """Different price levels (to 5 cents) used in at least MIN_WEEKS weeks."""
    counts = (chain_prices / 0.05).round().value_counts()
    return int((counts >= MIN_WEEKS).sum())


def baseline(df, recent=26):
    """Today's position: regular weeks in the last `recent` weeks."""
    out = {k: [] for k in Baseline.__annotations__}
    now = regular_weeks(df[df["week"] > df["week"].max() - recent])
    for b in IDS:
        d = now[now["brand"] == b]
        if d.empty:
            raise ValueError(f"product {b} has no regular weeks in the recent period")
        s = (d.assign(rev=d["price"] * d["packs"], cst=d["cost"] * d["packs"])
             .groupby("store")[["packs", "rev", "cst"]].mean().sum())
        price = s["rev"] / s["packs"]
        # range of regular prices this product has really been sold at
        weekly = regular_weeks(df[df["brand"] == b]).groupby("week")["price"].median()
        lo, hi = weekly.quantile([0.05, 0.95])
        out["price"].append(price)
        out["unit_cost"].append(s["cst"] / s["packs"])
        out["packs"].append(s["packs"])
        out["revenue"].append(s["rev"])
        out["cost"].append(s["cst"])
        out["low"].append(min(1.0, max(1 - MAX_MOVE, lo / price)))
        out["high"].append(max(1.0, min(1 + MAX_MOVE, hi / price)))
        out["n_prices"].append(count_prices(weekly))
    return Baseline(**{k: np.array(v) for k, v in out.items()})


def profit(m, E, base):
    """Weekly category profit. E may be one matrix or a stack of them."""
    scale = np.exp(E @ np.log(m))
    return (scale * (m * base.revenue - base.cost)).sum(axis=-1)


def basket(m, base):
    """Cost of today's basket at the new prices, relative to today."""
    return float(m @ base.revenue / base.revenue.sum())


def best_prices(E, base, free=None, neutral=True):
    """Most profitable multipliers.

    neutral=True keeps the total cost of today's basket from rising.
    Products not in `free` stay at today's price.
    """
    free = np.ones(len(base.price), bool) if free is None else np.asarray(free, bool)
    low, high = np.where(free, base.low, 1.0), np.where(free, base.high, 1.0)
    unit = profit(np.ones(len(low)), E, base)
    share = base.revenue / base.revenue.sum()

    def objective(m):
        scale = np.exp(E @ np.log(m))
        margin = m * base.revenue - base.cost
        grad = scale * base.revenue + E.T @ (scale * margin) / m
        return -(scale @ margin) / unit, -grad / unit

    rule = [{"type": "ineq", "fun": lambda m: 1 - m @ share, "jac": lambda m: -share}]
    best = np.ones(len(low))
    for start in (np.ones(len(low)), low, (low + 1) / 2):
        res = minimize(objective, start, jac=True, method="SLSQP",
                       bounds=list(zip(low, high)), constraints=rule if neutral else [],
                       options={"maxiter": 300, "ftol": 1e-10})
        m = np.clip(res.x, low, high)
        ok = not neutral or m @ share <= 1 + 1e-6
        if ok and profit(m, E, base) > profit(best, E, base):
            best = m
    return best


def recommend(E, draws, base, neutral=True):
    """Best prices plus a verdict per product, and the plan we would act on."""
    enough = base.n_prices >= MIN_PRICES
    first = best_prices(E, base, enough, neutral)
    reruns = np.array([best_prices(e, base, enough, neutral) for e in draws])
    side = np.sign(np.where(abs(first - 1) < 0.01, 0, first - 1))
    agreement = np.where(side == 0, np.nan, ((reruns - 1) * side > 0.005).mean(axis=0))
    act = enough & (side != 0) & (np.nan_to_num(agreement) >= MIN_AGREEMENT)
    plan = best_prices(E, base, act, neutral)
    if (act & (abs(plan - 1) < 0.01)).any():           # drop changes too small to matter
        plan = best_prices(E, base, act & (abs(plan - 1) >= 0.01), neutral)
    verdict = []
    for i in range(len(plan)):
        if not enough[i]:
            verdict.append("No answer: too few prices")
        elif abs(first[i] - 1) < 0.01 or (act[i] and abs(plan[i] - 1) < 0.01):
            verdict.append("Keep: little to gain")
        elif not act[i]:
            verdict.append("Keep: evidence not clear")
        else:
            edge = np.isclose(plan[i], [base.low[i], base.high[i]], atol=1e-3).any()
            verdict.append(("Raise" if plan[i] > 1 else "Lower") + (", then test further" if edge else ""))
    table = pd.DataFrame({
        "price_now": base.price, "cost": base.unit_cost, "price_new": base.price * plan,
        "change_pct": 100 * (plan - 1),
        "rerun_low": base.price * np.quantile(reruns, 0.05, axis=0),
        "rerun_high": base.price * np.quantile(reruns, 0.95, axis=0),
        "agreement": agreement, "different_prices": base.n_prices, "verdict": verdict,
    })
    return plan, table


def gain(m, E, base):
    """Profit change in % against today's prices."""
    return 100 * (profit(m, E, base) / profit(np.ones(len(m)), E, base) - 1)
