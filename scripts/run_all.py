"""Rebuild every number in the README. Takes one to two minutes on 4 cores.

    python scripts/run_all.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one process per core instead
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pricing import evaluate as ev
from pricing.data import IDS, PRODUCTS, load
from pricing.demand import bootstrap_matrices, elasticity_matrix, market_share, shrink
from pricing.optimize import MIN_PRICES, baseline, basket, best_prices, gain, profit, recommend

OUT = ROOT / "outputs"
NAMES = [PRODUCTS[i][0] for i in IDS]


def main_result(df, draws=500):
    everyday, base = ev.everyday(df), baseline(df)
    share = market_share(everyday)
    raw = elasticity_matrix(everyday)
    E = shrink(raw, share)
    D = shrink(bootstrap_matrices(everyday, draws), share)
    plan, table = recommend(E, D, base)
    table.insert(0, "product", NAMES)
    own = D[:, range(len(IDS)), range(len(IDS))]
    table["own_elasticity"] = np.diag(E)
    table["own_low"], table["own_high"] = np.quantile(own, [.05, .95], axis=0)
    free_plan = best_prices(E, base, neutral=False)
    g, today = gain(plan, D, base), profit(np.ones(len(IDS)), E, base)
    summary = {
        "weekly_profit_today": today, "weekly_profit_new": profit(plan, E, base),
        "gain_pct": gain(plan, E, base), "gain_low": np.quantile(g, .05),
        "gain_high": np.quantile(g, .95), "basket_change_pct": 100 * (basket(plan, base) - 1),
        "raise_everything_gain_pct": gain(free_plan, E, base),
        "raise_everything_basket_pct": 100 * (basket(free_plan, base) - 1),
        "average_own_elasticity": np.diag(E).mean(),
        "rows": len(df), "stores": df["store"].nunique(), "weeks": df["week"].nunique(),
    }
    app = {
        "names": NAMES, "price": base.price.round(4), "unit_cost": base.unit_cost.round(4),
        "packs": base.packs.round(2), "low": base.low.round(4), "high": base.high.round(4),
        "plan": plan.round(4), "verdict": table["verdict"].tolist(), "E": E.round(4),
        "draws": D[:200].round(3), "enough": base.n_prices >= MIN_PRICES,
    }
    return table, summary, app


def job(args):
    name, value = args
    df = load(ROOT / "data" / "orangeJuice.rda")
    if name == "swap":
        return ev.swap_test(df, value)
    if name == "sim":
        return ev.simulated_shops(df, value)
    return {"main": main_result, "forecast": ev.forecast_test, "mistakes": ev.old_mistakes}[name](df)


def plain(x):
    return x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)


if __name__ == "__main__":
    df = load(ROOT / "data" / "orangeJuice.rda")
    jobs = [("main", 0), ("mistakes", 0), ("forecast", 0)]
    jobs += [("swap", k) for k in ev.halves(df)] + [("sim", range(i, 20, 4)) for i in range(4)]
    with ProcessPoolExecutor(min(4, os.cpu_count())) as pool:
        done = list(pool.map(job, jobs))
    (table, summary, app), mistakes, forecast = done[:3]
    swap = pd.concat(done[3:7]).set_index(["test", "method"]).unstack("test")
    sims = pd.concat(done[7:])
    OUT.mkdir(exist_ok=True)
    table.round(4).to_csv(OUT / "recommendations.csv", index=False)
    forecast.round(4).to_csv(OUT / "forecast_error.csv")
    pd.concat(done[3:7]).round(3).to_csv(OUT / "swap_test.csv", index=False)
    sims.round(3).to_csv(OUT / "simulated_shops.csv", index=False)
    summary |= {"mistakes": mistakes, "simulated_shops": sims.mean().to_dict()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=plain))
    (OUT / "app_model.json").write_text(json.dumps(app, default=plain, separators=(",", ":")))
    print(table.round(2).to_string(), forecast.round(3).to_string(), sep="\n\n")
    print(swap["judged"].assign(mean=swap["judged"].mean(axis=1)).round(2).T.to_string())
    print(swap["promised"].mean(axis=1).round(2).to_string())
    print(json.dumps(summary, indent=1, default=plain))
