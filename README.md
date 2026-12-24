# Supermarket price optimizer

Which prices should a supermarket change, and which should it leave alone? This project learns from 106,139 real weekly sales records of 11 orange juice products in 83 stores, then suggests prices and says how sure it is.

I first worked on price optimization with a team during an internship. **This is new code on public data.** It contains no company code, data or results.

**[Try the price simulator](https://fedayi67.github.io/supermarket-price-optimizer/)**: move a price and watch sales and profit change.

## Results

![Three prices to change, eight to keep](outputs/plan.png)

The plan is expected to raise weekly juice profit by **2.4%** (likely range 1.7% to 3.0%), without making shoppers' usual basket more expensive.

- **Raise two prices:** Dominick's 128 oz, whose buyers react little to price, and Florida Gold, which earns only 12 cents per dollar.
- **Lower one:** Dominick's 64 oz. This loses money on its own. It is there to keep the total basket at the same price.
- **Keep eight.** For six of them the evidence doesn't agree on a direction. For the other two there is little to gain.

Both raises stop at the 10% limit I set, so the best price may be higher. A shop should test that before going further.

## Does it hold up?

![Checks](outputs/checks.png)

| Check | Result |
|---|---|
| Forecast error on the next 20 weeks, three times | **38%**, against 46% without prices and 59% for the average of the last 8 weeks |
| Prices chosen on half of the weeks, judged by a model that saw only the other half | **+2.7%** on average over four swaps, from +1.2% to +3.8% |
| 20 simulated shops where the best answer is known | Finds **66%** of the possible gain |
| Published research on the same data | Montgomery (1997) found an average own-price effect of -2.75. Mine is -2.60 |

**What went less well**

- In one of the four swaps, choosing on early weeks and judging on later ones, simply pricing each product on its own did better (+4.0% against +1.2%). It did worse in the other three.
- Which rival brand people switch to is hard to learn. It changes between periods, so the model trusts those estimates only halfway. I chose that after comparing versions on the swap test, so its result is a little flattering.
- These are model-based checks. Only a test in real stores can prove the gain.

## Mistakes this version avoids

| Shortcut | What it does on this data |
|---|---|
| Assume profit is a fixed share of the price | The "best" price lands on the limit for all 11 products, whatever shoppers do |
| Fit a curve to profit and take its turning point | For 4 of 11 products the curve is a valley, so that point is the *worst* price |
| Split the rows at random | Error looks like 35%. On later weeks it is really 38% |
| Count every store as separate evidence | Ranges come out about 5 times too narrow, because the chain changes prices in all stores at once |

## How it works

1. **Demand model.** For each product, a regression explains sales by its own price, the ten rival prices, shelf deals and season. Rival products can only gain when a price goes up, and raising all prices can't raise sales.
2. **Optimizer.** It looks for the prices with the highest total juice profit, (price - cost) x expected sales. Prices move by at most 10%, stay within the range the product has really been sold at, and keep the cost of today's basket the same.
3. **Safety rules.** The model is refitted 500 times on resampled weeks. A price changes only if 90% of the reruns agree on the direction. A product with fewer than 5 different past prices gets no answer (none here had so few).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
python scripts/run_all.py      # downloads the data, about 1 minute on 4 cores
python scripts/figures.py
python scripts/build_app.py    # writes docs/index.html
```

I used Python 3.13.

| File | What it does |
|---|---|
| `pricing/data.py` | Downloads the data, works out price, packs and cost |
| `pricing/demand.py` | Demand model, reruns, shrinking of the switching effects |
| `pricing/optimize.py` | Best prices, limits and safety rules |
| `pricing/evaluate.py` | All the checks above |
| `docs/index.html` | The simulator |

## Limits

- One chain, one category, 1990 to 1992. The method carries over to other shops, the numbers don't.
- The data can't show shoppers leaving for another supermarket. That is why raising every price by 10% looks great here (+25%), and why I don't recommend it.
- Costs are average purchase costs of the stock on hand, not the price of the next delivery.
- It covers normal weeks, not weeks with a newspaper ad.
- Prices were set by the chain, not by a controlled experiment, so some of the effect could have other causes.

## Data

Dominick's Finer Foods, provided by the James M. Kilts Center, University of Chicago Booth School of Business, for academic research. The script downloads the orange juice part from the R package [bayesm](https://cran.r-project.org/package=bayesm). The raw data is not stored here.

Alan L. Montgomery (1997), "Creating Micro-Marketing Pricing Strategies Using Supermarket Scanner Data", *Marketing Science* 16(4), 315-337.
