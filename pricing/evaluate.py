"""Checks: forecasts on later weeks, a second opinion on the plan, simulated
shops with a known answer, and the mistakes this version was built to avoid."""
import numpy as np
import pandas as pd

from .data import IDS
from .demand import bootstrap_matrices, design, elasticity_matrix, fit_product, market_share, shrink
from .optimize import baseline, best_prices, gain, recommend, regular_weeks

SPLITS = [(100, 120), (120, 140), (140, 160)]   # (last training week, last test week)


def everyday(df):
    """Weeks without a newspaper feature. The model is fitted on these."""
    return df[df["feat"] == 0]


def wape(actual, predicted):
    """Total absolute error as a share of total sales."""
    return float(np.abs(actual - predicted).sum() / actual.sum())


def r2(actual, predicted):
    return float(1 - ((actual - predicted) ** 2).sum() / ((actual - actual.mean()) ** 2).sum())


def forecast_test(df):
    """Train on early weeks, predict the next 20. Three times. No feature weeks."""
    df = everyday(df)
    rows = []
    for last, end in SPLITS:
        train, test = df[df["week"] <= last], df[(df["week"] > last) & (df["week"] <= end)]
        shrunk = shrink(elasticity_matrix(train), market_share(train))
        for b in IDS:
            tr, te = train[train["brand"] == b], test[test["brand"] == b].copy()
            te["actual"] = np.exp(te["logmove"])
            model = fit_product(tr, b)
            te["Price model"] = model.with_elasticities(shrunk[b - 1]).predict(te)[1]
            te["Price model without shrinking"] = model.predict(te)[1]
            te["Same model without prices"] = fit_product(tr, b, use_price=False).predict(te)[1]
            vol = np.exp(tr["logmove"])
            te["Average of last 8 weeks"] = te["store"].map(
                vol[tr["week"] > last - 8].groupby(tr["store"]).mean())
            by_deal = vol.groupby([tr["store"], tr["deal"]]).mean()
            te["Average for same deal status"] = by_deal.reindex(
                pd.MultiIndex.from_frame(te[["store", "deal"]])).to_numpy()
            rows.append(te.assign(fold=f"weeks {last + 1}-{end}"))
    out = pd.concat(rows)
    names = ["Price model", "Price model without shrinking", "Same model without prices",
             "Average for same deal status", "Average of last 8 weeks"]
    out = out.dropna(subset=names)                 # same rows for every method
    table = pd.DataFrame({n: out.groupby("fold")[["actual", n]].apply(
        lambda g, n=n: wape(g["actual"], g[n])) for n in names}).T
    table["all"] = [wape(out["actual"], out[n]) for n in names]
    return table


def halves(df, block=4):
    """Two ways to cut the weeks in half: by time, and in alternating months."""
    early = df["week"] <= df["week"].min() + 60
    odd = ((df["week"] - df["week"].min()) // block) % 2 == 1
    return {"chosen on early weeks, judged on later": (early, ~early),
            "chosen on later weeks, judged on early": (~early, early),
            "chosen on odd months, judged on even": (odd, ~odd),
            "chosen on even months, judged on odd": (~odd, odd)}


def swap_test(df, name, draws=200):
    """Choose prices with one half of the weeks and judge them with a model
    fitted only on the other half. `promised` is what the first half says."""
    choose, judge = halves(df)[name]
    ev, base = everyday(df), baseline(df)
    a, z = ev[choose[ev.index]], ev[judge[ev.index]]
    raw, E2, share = elasticity_matrix(a), elasticity_matrix(z), market_share(a)
    E1 = shrink(raw, share)
    plan, _ = recommend(E1, shrink(bootstrap_matrices(a, draws, seed=1), share), base)
    plans = {"Full method": plan,
             "Without the safety rules": best_prices(E1, base),
             "Without shrinking either": best_prices(raw, base),
             "Each product on its own": best_prices(np.diag(np.diag(raw)), base)}
    return pd.DataFrame([{"test": name, "method": k, "promised": gain(m, E1, base),
                          "judged": gain(m, E2, base)} for k, m in plans.items()])


def simulated_shops(df, runs=range(20), draws=100):
    """Invent sales from a known elasticity matrix and see whether we find the
    best prices. Real prices and promotions are kept; only sales are invented."""
    ev, base = everyday(df), baseline(df)
    truth = elasticity_matrix(ev)
    best = gain(best_prices(truth, base), truth, base)
    parts = []
    for b in IDS:
        d = ev[ev["brand"] == b]
        mean = fit_product(d, b).predict(d)[0]
        res = d["logmove"].to_numpy() - mean
        week = pd.Series(res).groupby(d["week"].to_numpy()).transform("mean").to_numpy()
        parts.append((d, mean, pd.Series(res).groupby(d["week"].to_numpy()).mean().std(),
                      (res - week).std()))
    rows = []
    for run in runs:
        rng = np.random.default_rng(run)
        fake = []
        for d, mean, sd_week, sd_row in parts:
            shock = pd.Series(rng.normal(0, sd_week, 200))
            y = mean + d["week"].map(shock).to_numpy() + rng.normal(0, sd_row, len(d))
            fake.append(d.assign(logmove=y))
        fake = pd.concat(fake)
        raw, share = elasticity_matrix(fake), market_share(fake)
        E = shrink(raw, share)
        plan, _ = recommend(E, shrink(bootstrap_matrices(fake, draws, seed=run), share), base)
        rows.append({"best_possible": best, "plan": gain(plan, truth, base),
                     "no_safety_rules": gain(best_prices(E, base), truth, base),
                     "each_alone": gain(best_prices(np.diag(np.diag(raw)), base), truth, base),
                     "promised": gain(plan, E, base),
                     "own_error": np.abs(np.diag(E) - np.diag(truth)).mean()})
    return pd.DataFrame(rows)


def old_mistakes(df):
    """What the three common shortcuts do on this data."""
    ev = everyday(df)
    E = elasticity_matrix(ev)
    grid = np.linspace(0.9, 1.1, 41)
    out = {}
    # 1. profit assumed to be a fixed share of the price
    fixed = [grid[np.argmax(grid ** (1 + E[i, i]))] for i in range(len(IDS))]
    out["fixed_margin_at_limit"] = int(np.isclose(np.abs(np.array(fixed) - 1), 0.1).sum())
    # 2. a curve through weekly profit and price, without checking its shape
    valleys = 0
    for b in IDS:
        d = regular_weeks(df[df["brand"] == b])
        w = d.assign(pr=(d["price"] - d["cost"]) * d["packs"]).groupby("week")[["price", "pr"]].mean()
        valleys += np.polyfit(w["price"], w["pr"], 2)[0] > 0
    out["valley_curves"] = int(valleys)
    # 3. rows split at random instead of by time
    rng = np.random.default_rng(0)
    scores = {"random": [[], []], "time": [[], []]}
    for b in IDS:
        d = ev[ev["brand"] == b]
        rand = rng.random(len(d)) < 20 / 121
        late = (d["week"] > 140).to_numpy()
        for key, mask in (("random", rand), ("time", late)):
            te = d[mask]
            p = fit_product(d[~mask], b).predict(te)[1]
            ok = ~np.isnan(p)
            scores[key][0].append(np.exp(te["logmove"].to_numpy()[ok])); scores[key][1].append(p[ok])
    for key, (a, p) in scores.items():
        out[f"wape_{key}_split"] = wape(np.concatenate(a), np.concatenate(p))
    # 4. every store row treated as separate evidence
    D = bootstrap_matrices(ev, 300)
    ratio = []
    for i, b in enumerate(IDS):
        d = ev[ev["brand"] == b]
        x, n = design(d, b)
        x = np.column_stack([np.log(d[[f"price{k}" for k in IDS]]), x[:, n:]])
        g = d["store"].to_numpy()
        x = x - pd.DataFrame(x).groupby(g).transform("mean").to_numpy()
        y = d["logmove"].to_numpy() - d["logmove"].groupby(g).transform("mean").to_numpy()
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        se = np.sqrt((y - x @ beta).var() * np.linalg.pinv(x.T @ x)[i, i])
        ratio.append(D[:, i, i].std() / se)
    out["range_too_narrow_by"] = float(np.median(ratio))
    return out
