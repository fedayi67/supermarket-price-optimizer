"""Download and tidy the public orange juice data (Dominick's Finer Foods, Chicago).

The raw file is never stored in this repository. It is downloaded from the
CRAN package `bayesm`, which ships it as the `orangeJuice` dataset.
"""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://raw.githubusercontent.com/cran/bayesm/3.1-7/data/orangeJuice.rda"

# brand number -> (name, pack size in ounces)
PRODUCTS = {
    1: ("Tropicana Premium 64 oz", 64),
    2: ("Tropicana Premium 96 oz", 96),
    3: ("Florida's Natural 64 oz", 64),
    4: ("Tropicana 64 oz", 64),
    5: ("Minute Maid 64 oz", 64),
    6: ("Minute Maid 96 oz", 96),
    7: ("Citrus Hill 64 oz", 64),
    8: ("Tree Fresh 64 oz", 64),
    9: ("Florida Gold 64 oz", 64),
    10: ("Dominick's 64 oz", 64),
    11: ("Dominick's 128 oz", 128),
}
IDS = list(PRODUCTS)
PRICE_COLS = [f"price{i}" for i in IDS]


def load(path="data/orangeJuice.rda"):
    """Return one row per store, product and week."""
    import rdata

    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, path)
    return tidy(rdata.read_rda(path)["orangeJuice"]["yx"])


def tidy(raw):
    df = raw.astype(float).reset_index(drop=True)
    df = df.astype({"store": int, "brand": int, "week": int})
    size = df["brand"].map({k: v[1] for k, v in PRODUCTS.items()})
    per_ounce = df[PRICE_COLS].to_numpy()[np.arange(len(df)), df["brand"] - 1]
    df["price"] = per_ounce * size                      # dollars per pack
    df["packs"] = np.exp(df["logmove"]) / size          # logmove is log(ounces)
    df["cost"] = df["price"] * (1 - df["profit"] / 100) # profit is margin in %
    return df
