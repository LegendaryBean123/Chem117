from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CSV_FILE = "Book_1swqmispublicdata.csv"
OUT_DIR = Path("figures")

# (column value in the CSV, short label, unit)
PARAMS = [
    ("TEMPERATURE, WATER (DEGREES CENTIGRADE)", "Water temperature", "°C"),
    ("SALINITY - PARTS PER THOUSAND", "Salinity", "ppt"),
    ("OXYGEN, DISSOLVED (MG/L)", "Dissolved oxygen", "mg/L"),
    ("PH (STANDARD UNITS)", "pH", ""),
    ("TRANSPARENCY, SECCHI DISC (METERS)", "Water clarity (Secchi)", "m"),
    ("RESIDUE, TOTAL NONFILTRABLE (MG/L)", "Total suspended solids", "mg/L"),
    ("PHOSPHORUS, TOTAL, WET METHOD (MG/L AS P)", "Total phosphorus", "mg/L"),
    ("CHLOROPHYLL-A, FLUOROMETRIC METHOD, UG/L", "Chlorophyll-a", "µg/L"),
]
TREND_START = 1996  # the multi-station survey begins; earlier years are one station only
INK, MUTE, ACCENT, RED = "#14202a", "#8a96a0", "#0b4f8a", "#c1121f"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 110,
})


def load():
    df = pd.read_csv(CSV_FILE, low_memory=False, encoding_errors="replace")
    df["date"] = pd.to_datetime(df["End Date"], errors="coerce")
    df = df[df["End Depth"] <= 0.5].dropna(subset=["date", "Value"])  # surface samples
    df["year"] = df.date.dt.year
    df["month"] = df.date.dt.month
    df["decade"] = (df.year // 10 * 10).astype(str) + "s"
    return df


def seasonal_adjust(s):
    """Remove the typical month-of-year effect so years sampled in different
    months can be compared. Returns value minus that month's long-term median,
    plus the overall median (so the result stays in real units)."""
    month_med = s.groupby("month").Value.transform("median")
    return s.Value - month_med + s.Value.median()


def fig_trends(df):
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True)
    for ax, (name, label, unit) in zip(axes.flat, PARAMS):
        s = df[df["Parameter Name"] == name].copy()
        s["adj"] = seasonal_adjust(s)
        yr = s.groupby("year").adj.agg(["median", lambda x: x.quantile(.25),
                                        lambda x: x.quantile(.75), "size"])
        yr.columns = ["med", "q1", "q3", "n"]

        ax.fill_between(yr.index, yr.q1, yr.q3, color=ACCENT, alpha=.12, lw=0,
                        label="middle 50% of samples")
        ax.plot(yr.index, yr.med, "o", ms=3, color=ACCENT, label="annual median")
        roll = yr.med.rolling(5, center=True, min_periods=3).mean()
        ax.plot(yr.index, roll, color=INK, lw=1.8, label="5-year average")

        # Theil-Sen slope (robust to outliers) + Kendall test, survey era only
        t = yr[yr.index >= max(TREND_START, yr.index.min())]
        if len(t) >= 8:
            slope, icpt, *_ = stats.theilslopes(t.med, t.index)
            tau, p = stats.kendalltau(t.index, t.med)
            ax.plot(t.index, icpt + slope * t.index, "--", color=RED, lw=1.4)
            per_dec = slope * 10
            sig = "significant" if p < 0.05 else "not significant"
            ptxt = "p<0.01" if p < 0.01 else f"p={p:.2f}"
            ax.text(.02, .95, f"{per_dec:+.3g} {unit}/decade since {t.index.min()} ({sig}, {ptxt})",
                    transform=ax.transAxes, va="top", fontsize=9,
                    color=RED if p < 0.05 else MUTE)

        if TREND_START > yr.index.min():
            ax.axvspan(yr.index.min() - .5, TREND_START - .5, color=MUTE, alpha=.08, lw=0)
        ax.set_title(label, loc="left")
        ax.set_ylabel(unit)

    axes.flat[0].legend(loc="lower right", fontsize=8, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Year")
    fig.suptitle("Lower Galveston Bay: long-term trends (seasonally adjusted, surface samples)",
                 x=.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(.01, .955, "Shaded grey years: only one station (CM 2) was sampled. "
             "Red dashed line: Theil-Sen trend over the multi-station era.",
             fontsize=9, color=MUTE)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(OUT_DIR / "1_trends.png", dpi=150)
    plt.close(fig)


def fig_seasonal(df):
    decades = sorted(df.decade.unique())
    cmap = plt.get_cmap("viridis", len(decades))
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True)
    for ax, (name, label, unit) in zip(axes.flat, PARAMS):
        s = df[df["Parameter Name"] == name]
        for i, d in enumerate(decades):
            m = s[s.decade == d].groupby("month").Value.median()
            if len(m) >= 6:
                ax.plot(m.index, m.values, "-o", ms=3, lw=1.5, color=cmap(i), label=d)
        ax.set_title(label, loc="left")
        ax.set_ylabel(unit)
        ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(decades), frameon=False, fontsize=9)
    fig.suptitle("Seasonal cycle by decade (monthly median, all stations)",
                 x=.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(OUT_DIR / "2_seasonal_cycle.png", dpi=150)
    plt.close(fig)


def fig_decades(df):
    fig, axes = plt.subplots(4, 2, figsize=(11, 12))
    for ax, (name, label, unit) in zip(axes.flat, PARAMS):
        s = df[df["Parameter Name"] == name].copy()
        s["adj"] = seasonal_adjust(s)
        decs = [d for d in sorted(s.decade.unique()) if (s.decade == d).sum() >= 20]
        data = [s.loc[s.decade == d, "adj"] for d in decs]
        ticks = [f"{d}\nn={len(x)}" for d, x in zip(decs, data)]
        bp = ax.boxplot(data, tick_labels=ticks, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, lw=2), widths=.6)
        for b in bp["boxes"]:
            b.set(facecolor=ACCENT, alpha=.25, edgecolor=ACCENT)
        ax.set_title(label, loc="left")
        ax.set_ylabel(unit)
    fig.suptitle("Values by decade (seasonally adjusted, outliers hidden)",
                 x=.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(OUT_DIR / "3_by_decade.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    data = load()
    fig_trends(data)
    fig_seasonal(data)
    fig_decades(data)
    print(f"Saved figures to {OUT_DIR.resolve()}")
