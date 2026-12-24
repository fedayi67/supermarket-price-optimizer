"""Charts for the README, drawn from the files in outputs/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
INK, SOFT, LINE, TEAL, EMBER, GREY = "#17262e", "#4b5d66", "#d5dee1", "#0d6478", "#bf4417", "#a9b8be"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": INK, "axes.edgecolor": LINE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 13})


def plan():
    t = pd.read_csv(OUT / "recommendations.csv").iloc[::-1].reset_index(drop=True)
    now = t["price_now"]
    fig, ax = plt.subplots(figsize=(9, 4.9), layout="constrained")
    ax.axvline(0, color=INK, lw=1)
    for i, r in t.iterrows():
        change = not (r["verdict"].startswith("Keep") or r["verdict"].startswith("No"))
        color = EMBER if change else GREY
        ax.plot([100 * (r["rerun_low"] / now[i] - 1), 100 * (r["rerun_high"] / now[i] - 1)], [i, i],
                color=color, lw=6, alpha=.35, solid_capstyle="round")
        ax.plot(r["change_pct"], i, "o", color=color, ms=9, mec="white", mew=1.5)
        text = rf"\${now[i]:.2f} → \${r['price_new']:.2f}" if change else f"keep ${now[i]:.2f}"
        ax.text(12, i, text, va="center", color=INK if change else SOFT,
                fontweight="bold" if change else "normal")
    ax.set(yticks=range(len(t)), xlim=(-11, 17), xticks=range(-10, 11, 5),
           xlabel="Price change in %. Dot: advice. Band: best price in 9 of 10 reruns.")
    ax.set_yticklabels(t["product"])
    ax.set_xticklabels([f"{v:+d}%" if v else "today" for v in range(-10, 11, 5)])
    ax.set_title("Three prices to change, eight to keep")
    fig.savefig(OUT / "plan.png", dpi=170)


def checks():
    f = pd.read_csv(OUT / "forecast_error.csv", index_col=0)["all"].drop("Price model without shrinking")[::-1]
    s = pd.read_csv(OUT / "swap_test.csv").groupby("method")["judged"].mean()
    s = s[["Each product on its own", "Without shrinking either", "Without the safety rules", "Full method"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained")
    for ax, d, best, unit, title in [
            (axes[0], 100 * f, "Price model", "{:.0f}%", "Forecast error, lower is better"),
            (axes[1], s, "Full method", "+{:.1f}%", "Profit gain judged on other weeks")]:
        ax.barh(range(len(d)), d, height=.55, color=[TEAL if k == best else GREY for k in d.index])
        for i, v in enumerate(d):
            ax.text(v + d.max() * .02, i, unit.format(v), va="center", fontweight="bold")
        ax.set(yticks=range(len(d)), xticks=[], xlim=(0, d.max() * 1.15), title=title)
        ax.set_yticklabels(d.index)
        ax.spines["bottom"].set_visible(False)
    fig.savefig(OUT / "checks.png", dpi=170)


if __name__ == "__main__":
    plan()
    checks()
