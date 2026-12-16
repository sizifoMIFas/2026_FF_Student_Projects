from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).parent.parent
resultsfolder = root / "results"
resultsfolder.mkdir(exist_ok=True)

# one fixed colour per continent, so it is the same in every figure
# (no blue/orange: those are used for entries/exits in figure 1)
colors = {
    "Africa": "tab:red",
    "Asia": "tab:purple",
    "Europe": "tab:green",
    "Middle East": "tab:brown",
    "North America": "tab:pink",
    "Oceania": "tab:gray",
    "South America": "tab:olive",
}

bycontinent = pd.read_csv(resultsfolder / "by_continent.csv")
bydecade = pd.read_csv(resultsfolder / "by_decade.csv")
bycontinent_sens = pd.read_csv(resultsfolder / "by_continent_sensitivity.csv")
bydecade_sens = pd.read_csv(resultsfolder / "by_decade_sensitivity.csv")

sens_note = "\n(sensitivity: Middle East separate, Russia in Asia)"


def make_fig1(df, contcol, tag=""):
    """bars: irregular entries and exits per continent, with error bars (1 standard error)"""
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.2, df["share_entry"], width=0.4, yerr=df["se_entry"], capsize=4, label="entries")
    ax.bar(x + 0.2, df["share_exit"], width=0.4, yerr=df["se_exit"], capsize=4, label="exits")
    ax.set_xticks(x)
    ax.set_xticklabels(df[contcol])
    ax.tick_params(axis="x", rotation=30)
    ax.set_title("Irregular entries and exits by continent, 1900-1999" + (sens_note if tag else ""))
    ax.set_ylabel("share of known cases that were irregular")
    ax.legend()
    ax.set_xlabel("error bars: +/- 1 standard error", fontsize=8)
    fig.savefig(resultsfolder / f"fig1_by_continent{tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig2(df, contcol, tag=""):
    """lines: share by decade, one line per continent, entries on the left and exits on the right"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, kind in zip(axes, ["entry", "exit"]):
        for cont, sub in df.groupby(contcol):
            ax.plot(sub["decade"], sub["share_" + kind], marker="o", color=colors[cont], label=cont)
            small = sub[sub["n_" + kind] < 10]  # hollow marker = fewer than 10 known cases
            ax.plot(small["decade"], small["share_" + kind], "o", color=colors[cont], mfc="white")
        ax.set_title("Irregular " + {"entry": "entries", "exit": "exits"}[kind] + " by decade")
        ax.set_xlabel("decade")
        ax.set_xticks(range(1900, 2000, 10))
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("share of known cases that were irregular")
    axes[1].legend(title="continent", loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Irregular entries and exits by continent and decade" + (sens_note if tag else ""), y=1.06)
    fig.text(0.5, -0.06, "Hollow markers: fewer than 10 known cases in that continent and decade", ha="center", fontsize=8)
    fig.savefig(resultsfolder / f"fig2_by_decade{tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig3(df, contcol, tag=""):
    """scatter: entry share vs exit share, one point per continent-decade (size = number of cases)"""
    r_all = df["share_entry"].corr(df["share_exit"])
    big = df[(df["n_entry"] >= 10) & (df["n_exit"] >= 10)]
    r_big = big["share_entry"].corr(big["share_exit"])
    print(f"fig3{tag}: r = {r_all:.2f} (all {len(df)} cells), r = {r_big:.2f} (only {len(big)} cells with N >= 10)")

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 0.7], [0, 0.7], "--", color="lightgrey")
    for cont, sub in df.groupby(contcol):
        size = (sub["n_entry"] + sub["n_exit"]) / 2 * 3
        ax.scatter(sub["share_entry"], sub["share_exit"], s=size, color=colors[cont], alpha=0.6, label=cont)
    ax.set_xlim(-0.02, 0.7)
    ax.set_ylim(-0.02, 0.7)
    ax.set_xlabel("share of entries that were irregular")
    ax.set_ylabel("share of exits that were irregular")
    ax.set_title(f"Irregular entries vs exits, continent-decades (r = {r_all:.2f})" + (sens_note if tag else ""))
    legend = ax.legend(title="continent (dot size = cases)")
    for handle in legend.legend_handles:
        handle.set_sizes([40])
    fig.savefig(resultsfolder / f"fig3_entry_vs_exit{tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig4(df, contcol, kind, tag=""):
    """one small graph per continent: bars = share by decade, kind is "entry" or "exit" """
    word = {"entry": "entries", "exit": "exits"}[kind]
    conts = sorted(df[contcol].unique())
    ncols = 3 if len(conts) <= 6 else 4
    nrows = int(np.ceil(len(conts) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), sharex=True, sharey=True)
    axes = axes.flatten()
    for ax, cont in zip(axes, conts):
        sub = df[df[contcol] == cont]
        small = sub["n_" + kind] < 10           # hatched bar = fewer than 10 known cases
        for part, hatch, alpha in [(sub[~small], None, 1), (sub[small], "//", 0.5)]:
            ax.bar(part["decade"], part["share_" + kind], width=8, yerr=part["se_" + kind],
                   capsize=2, color=colors[cont], hatch=hatch, alpha=alpha)
        ax.set_title(cont)
        ax.set_xticks(range(1900, 2000, 10))
        ax.tick_params(axis="x", rotation=45, labelsize=8, labelbottom=True)
    for ax in axes[len(conts):]:
        ax.set_visible(False)                    # hide unused panels
    for ax in axes[::ncols]:
        ax.set_ylabel("share irregular")
    fig.suptitle(f"Irregular {word} by decade, one graph per continent" + (sens_note if tag else ""), y=1.03)
    fig.text(0.5, -0.02, "Hatched bars: fewer than 10 known cases. Error bars: +/- 1 standard error", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(resultsfolder / f"fig4_{word}_per_continent{tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# main analysis (Middle East inside Asia)
make_fig1(bycontinent, "continent")
make_fig2(bydecade, "continent")
make_fig3(bydecade, "continent")

# sensitivity analysis (Middle East separate, Russia in Asia)
make_fig1(bycontinent_sens, "continent_sensitivity", tag="_sensitivity")
make_fig2(bydecade_sens, "continent_sensitivity", tag="_sensitivity")
make_fig3(bydecade_sens, "continent_sensitivity", tag="_sensitivity")
for kind in ["entry", "exit"]:
    make_fig4(bydecade, "continent", kind)
    make_fig4(bydecade_sens, "continent_sensitivity", kind, tag="_sensitivity")
