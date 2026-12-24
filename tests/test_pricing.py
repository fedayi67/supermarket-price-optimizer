"""Run on invented data, so the tests need no download."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pricing.data import IDS, PRICE_COLS, PRODUCTS, tidy
from pricing.demand import bootstrap_matrices, elasticity_matrix, fit_product, shrink
from pricing.optimize import Baseline, baseline, basket, best_prices, count_prices, gain, profit, recommend

ROOT = Path(__file__).resolve().parents[1]
N = len(IDS)


def true_matrix():
    rng = np.random.default_rng(3)
    E = rng.uniform(0.02, 0.12, (N, N))
    np.fill_diagonal(E, 0)
    np.fill_diagonal(E, -E.sum(axis=1) - rng.uniform(0.3, 1.6, N))
    return E


@pytest.fixture(scope="module")
def shop():
    """12 stores, 100 weeks, prices that move, sales from a known matrix."""
    rng = np.random.default_rng(0)
    E, rows = true_matrix(), []
    logp = np.log(0.04) + rng.choice(np.linspace(-.25, .25, 9), (100, N))
    for s in range(12):
        lp = logp + rng.normal(0, .02, N)
        for b in IDS:
            y = 9 + .1 * s + lp @ E[b - 1] + rng.normal(0, .1, 100)
            d = pd.DataFrame(np.exp(lp), columns=PRICE_COLS)
            rows.append(d.assign(store=s, brand=b, week=np.arange(40, 140), logmove=y,
                                 deal=0, feat=0.0, profit=30.0))
    return tidy(pd.concat(rows))


@pytest.fixture(scope="module")
def draws(shop):
    return bootstrap_matrices(shop, draws=40)


def make_base(n_prices=9):
    price, cost, packs = np.full(N, 3.0), np.linspace(1.5, 2.6, N), np.full(N, 100.0)
    return Baseline(price, cost, packs, price * packs, cost * packs, np.full(N, .9),
                    np.full(N, 1.1), np.full(N, n_prices))


def test_units(shop):
    row = shop[shop["brand"] == 11].iloc[0]
    assert row["price"] == pytest.approx(row["price11"] * 128)
    assert row["packs"] * 128 == pytest.approx(np.exp(row["logmove"]))
    assert row["cost"] == pytest.approx(row["price"] * .7)
    assert len(PRODUCTS) == N


def test_finds_the_true_elasticities(shop):
    E = elasticity_matrix(shop)
    assert np.abs(E - true_matrix()).max() < .1


def test_shopping_rules_hold(shop, draws):
    for E in [elasticity_matrix(shop), *draws]:
        assert (E[~np.eye(N, dtype=bool)] >= -1e-9).all()
        assert (E.sum(axis=1) <= 1e-9).all()


def test_shrinking_keeps_own_effect_and_total_switching():
    E, share = true_matrix(), np.arange(1, N + 1) / sum(range(1, N + 1))
    S = shrink(E, share)
    assert np.allclose(np.diag(S), np.diag(E))
    assert np.allclose(S.sum(axis=1), E.sum(axis=1))
    assert np.allclose(shrink(np.stack([E, E]), share)[1], S)


def test_prediction_does_not_use_the_answer(shop):
    train, test = shop[shop["week"] < 120], shop[shop["week"] >= 120]
    model = fit_product(train, 1)
    test = test[test["brand"] == 1]
    changed = test.assign(logmove=0.0, packs=0.0)
    assert np.allclose(model.predict(test)[1], model.predict(changed)[1])


def test_matches_textbook_price_when_products_do_not_interact():
    base = make_base()
    base.low[:], base.high[:] = .3, 3
    E = -3 * np.eye(N)
    m = best_prices(E, base, neutral=False)
    assert np.allclose(m * base.price, base.unit_cost * 1.5, rtol=1e-3)   # cost * e / (e + 1)


def test_result_is_a_peak_not_a_valley():
    base, E = make_base(), true_matrix()
    m = best_prices(E, base)
    rng = np.random.default_rng(1)
    for _ in range(300):
        other = np.clip(m + rng.normal(0, .03, N), base.low, base.high)
        if basket(other, base) <= 1:
            assert profit(other, E, base) <= profit(m, E, base) + 1e-3


def test_limits_and_basket_rule():
    base = make_base()
    m = best_prices(true_matrix(), base)
    assert (m >= base.low - 1e-9).all() and (m <= base.high + 1e-9).all()
    assert basket(m, base) <= 1 + 1e-6
    assert gain(m, true_matrix(), base) > 0


def test_no_answer_with_too_few_prices(draws):
    plan, table = recommend(true_matrix(), draws, make_base(n_prices=4))
    assert np.allclose(plan, 1)
    assert table["verdict"].str.startswith("No answer").all()


def test_no_change_when_reruns_disagree():
    base, E = make_base(), true_matrix()
    noisy = np.stack([E if i % 2 else np.diag(-np.linspace(1.1, 6, N)) for i in range(20)])
    first = best_prices(E, base)
    plan, table = recommend(E, noisy, base)
    unsure = table["agreement"] < .9
    assert unsure.any()
    assert np.allclose(plan[unsure], 1) and not np.allclose(first[unsure], 1)


def test_price_counting():
    prices = pd.Series([1.99, 2.00, 2.01, 2.49, 2.49, 2.99])
    assert count_prices(prices) == 2      # 2.00 and 2.49; 2.99 was used only once


def test_baseline(shop):
    base = baseline(shop)
    assert np.allclose(base.cost / base.revenue, .7)
    assert (base.low <= 1).all() and (base.high >= 1).all()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_simulator_gives_the_same_profit_as_python():
    model = json.loads((ROOT / "outputs" / "app_model.json").read_text())
    page = (ROOT / "docs" / "index.html").read_text()
    lines = [re.search(rf"^const {name}.*$", page, re.M).group(0)
             for name in ("M=", "n=", "scale=", "parts=", "sum=")]
    m = np.linspace(.92, 1.08, N)
    script = "\n".join(x.replace("$=i=>document.getElementById(i),", "") for x in lines)
    script += f"\nconsole.log(total({m.tolist()},M.E))"
    out = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, check=True)
    price, cost, packs = (np.array(model[k]) for k in ("price", "unit_cost", "packs"))
    base = Baseline(price, cost, packs, price * packs, cost * packs, *[None] * 3)
    assert float(out.stdout) == pytest.approx(profit(m, np.array(model["E"]), base))
