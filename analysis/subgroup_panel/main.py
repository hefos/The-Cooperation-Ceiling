import pathlib

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

here = pathlib.Path(__file__).resolve()

data_path = pathlib.Path(here.parents[2]/"data")
halo = [path_effects.Stroke(linewidth=3, foreground="white"), path_effects.Normal()]
figure_path = pathlib.Path(here.parents[2]/"tex")

# The sweep looped over these mutation rates (outer loop) but never saved mu.
# Rows were appended in this order, so mu can be recovered from row order.
MUS = [0.001, 0.005, 0.05, 0.1]
fixed_mu = 0.05  # mutation rate shown in the figure


def add_mu(df):
    """Recover mu: each (d, N, M, alpha_i, i, beta, epsilon, aspiration, r)
    combination appears once per mu, in the order of MUS."""
    df = df.copy()
    keys = ["d", "N", "M", "alpha_i", "i", "beta", "epsilon", "aspiration", "r"]
    groups = df.groupby(keys, dropna=False)
    sizes = groups.size()
    if sizes.ne(len(MUS)).any():
        raise ValueError(
            f"Expected {len(MUS)} rows per parameter setting and r, but found "
            f"sizes {sorted(sizes.unique())}. The CSV may have been appended to "
            "by more than one run, so mu cannot be recovered from row order."
        )
    df["mu"] = np.array(MUS)[groups.cumcount().to_numpy()]
    return df


aspiration_df = add_mu(pd.read_csv(data_path/"subgroups/aspiration/main.csv"))
moran_df = add_mu(pd.read_csv(data_path/"subgroups/moran/main.csv"))
moran_df["process"] = moran_df["process"].replace("moran", "Moran")
fermi_df = add_mu(pd.read_csv(data_path/"subgroups/fermi/main.csv"))
fermi_df["process"] = fermi_df["process"].replace("fermi", "Fermi")
introspection_df = add_mu(pd.read_csv(data_path/"subgroups/introspection/main.csv"))
wf_df = add_mu(pd.read_csv(data_path/"subgroups/wf/main.csv"))
wf_df["process"] = wf_df["process"].replace("wf", "Wright-Fisher")
fitness_df = pd.read_csv(data_path/"subgroup_fitness/main.csv")


def add_stats(df):
    df["statistics"] = df.groupby(
        ["N", "M", "alpha_i", "i", "beta", "epsilon", "aspiration", "mu"],
        dropna=False,
    ).ngroup()
    df["r lever"] = np.select(
        [df["r"] > df["d"], df["r"] < df["d"]],
        ["r > d", "r < d"],
        default="r = d"
    )
    df["r/d"] = df["r"]/df["d"]
    df["aspiration ratio"] = df["aspiration"] / df["M"]
    return df

def add_stats_asp_plot(df):
    df["statistics"] = df.groupby(
        ["N", "M", "alpha_i", "i", "beta", "epsilon", "mu"],
        dropna=False,
    ).ngroup()
    df["r lever"] = np.select(
        [df["r"] > df["d"], df["r"] < df["d"]],
        ["r > d", "r < d"],
        default="r = d"
    )
    df["r/d"] = df["r"]/df["d"]
    df["aspiration ratio"] = df["aspiration"] / df["M"]
    return df

moran_colour = "#0072B2"
fermi_colour = "#AE4C02"
aspiration_colour = "#009E73"
introspection_colour = "#E69F00"
wf_colour = "#C06898"
baseline_colour = "#555555"
r_below_colour = "#0072B2"
r_above_colour = "#D55E00"
fixed_d = 2

fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4))
(ax_ceiling, ax_intrinsic), (ax_group_size, ax_payoff) = axes

for df, colour, marker, line_style, label in (
    (fermi_df, fermi_colour, "s", "-", "Fermi"),
    (moran_df, moran_colour, "o", "-", "Moran"),
    (wf_df, wf_colour, "^", "-", "Wright-Fisher"),
):
    df = add_stats(df[(df["d"] == fixed_d) & (df["mu"] == fixed_mu)])

    sns.lineplot(
        data=df,
        x="r",
        y="p_C",
        units="statistics",
        estimator=None,
        alpha=0.12,
        linewidth=0.4,
        linestyle=line_style,
        legend=False,
        ax=ax_ceiling,
        color=colour,
        zorder=1,
    )

    sns.lineplot(
        data=df,
        x="r",
        y="p_C",
        estimator="median",
        errorbar=None,
        linewidth=1.5,
        ax=ax_ceiling,
        color=colour,
        label=label,
        marker=marker,
        markersize=4,
        markerfacecolor=colour,
        markeredgecolor=colour,
        markeredgewidth=0.8,
        linestyle=line_style,
        zorder=3,
        path_effects=halo,
    )
ax_ceiling.axvline(x=(7*fixed_d)/(8-fixed_d), color=baseline_colour, ls="dashed")

ax_ceiling.set_xlabel("r")
ax_ceiling.set_ylabel(r"$p_C$")
ax_ceiling.set_title("a) The ceiling is broken" + "\n" + r"when $r > \frac{d(N-1)}{N-d}$")
ax_ceiling.legend()

for df, colour, marker, line_style, label in (
    (introspection_df, introspection_colour, "p", "-", "introspection"),
    (aspiration_df, aspiration_colour, "d", "-", "aspiration"),
):
    df = add_stats(df[(df["d"] == fixed_d) & (df["mu"] == fixed_mu)])

    sns.lineplot(
        data=df,
        x="r",
        y="p_C",
        units="statistics",
        estimator=None,
        alpha=0.12,
        linewidth=0.4,
        linestyle=line_style,
        legend=False,
        ax=ax_intrinsic,
        color=colour,
        zorder=1,
    )

    sns.lineplot(
        data=df,
        x="r",
        y="p_C",
        estimator="median",
        errorbar=None,
        linewidth=1.5,
        ax=ax_intrinsic,
        color=colour,
        label=label,
        marker=marker,
        markersize=4,
        markerfacecolor=colour,
        markeredgecolor=colour,
        markeredgewidth=0.8,
        linestyle=line_style,
        zorder=3,
        path_effects=halo,
    )

ax_intrinsic.set_xlabel("r")
ax_intrinsic.set_ylabel(r"$p_C$")
ax_intrinsic.set_title(r"b) The intrinsic crossing is at $r=d$")
ax_intrinsic.axvline(x=fixed_d, color=baseline_colour, linestyle='dashed')
ax_intrinsic.legend()


df = pd.concat([
    introspection_df, aspiration_df, moran_df, fermi_df, wf_df
])
df = df[df["mu"] == fixed_mu]  # remove this line to pool all mutation rates in panel C

ax = sns.boxplot(
    data=df,
    x="process",
    y="p_C",
    hue="d",
    palette="crest",
    width=0.8,
    dodge=True,
    ax=ax_group_size,
    showfliers=False,
    legend=False
)

ax_group_size.set_xlabel("Dynamic")
ax_group_size.set_ylabel(r"$p_C$")
ax_group_size.tick_params(axis="x", labelrotation=-30)
ax_group_size.set_title("c) Increasing group size reduces\n cooperation")

legend = ax_group_size.legend(
    title="Left to Right:\nAscending d values",
    loc="best",
    frameon=True,
    fontsize=8,
    title_fontsize=9
)
legend.get_title().set_ha("center")

# Bottom-right slot is left empty: panel D (the TikZ diagram) is overlaid later.
ax_payoff.axis("off")

plt.tight_layout()
plt.savefig(here.parent/"main.pdf")
plt.savefig(figure_path/"subgroup_panel_figure_without_diagram.pdf")