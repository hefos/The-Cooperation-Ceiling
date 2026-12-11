import pathlib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

here = pathlib.Path(__file__).resolve()

data_path = pathlib.Path(here.parents[2]/"data/simulated_subgroups")

aspiration_df = pd.read_csv(data_path/"aspiration/main.csv")
moran_df = pd.read_csv(data_path/"moran/main.csv")
moran_df["process"] = moran_df["process"].replace("moran", "Moran")
fermi_df = pd.read_csv(data_path/"fermi/main.csv")
fermi_df["process"] = fermi_df["process"].replace("fermi", "Fermi")
fermi_df = fermi_df[fermi_df["beta"]>0]
introspection_df = pd.read_csv(data_path/"introspection/main.csv")
wf_df = pd.read_csv(data_path/"wf/main.csv")
wf_df["process"] = wf_df["process"].replace("wf", "Wright-Fisher")
moran_colour = "#0072B2"
fermi_colour = "#AE4C02"
aspiration_colour = "#009E73"
introspection_colour = "#E69F00"
wf_colour = "#C06898"
baseline_colour = "#555555"

def mean_across_seeds(df):
    return (
        df.groupby(["process", "r", "beta", "epsilon", "aspiration", "d"], as_index=False)
          ["p_C"]
          .mean()
    )

fig, axarray = plt.subplots(nrows=1, ncols=2, figsize=(8, 4))
ax=axarray.flatten()

extrinsic_df = mean_across_seeds(pd.concat([moran_df, fermi_df, wf_df]))
intrinsic_df = mean_across_seeds(pd.concat([introspection_df, aspiration_df]))


sns.histplot(
    data=extrinsic_df,
    x="p_C",
    alpha=0.45,
    hue="process",
    palette={
        "Moran":moran_colour,
        "Fermi":fermi_colour,
        "Wright-Fisher":wf_colour,
        "introspection":introspection_colour,
        "aspiration":aspiration_colour
    },
    ax=ax[0],
    bins=20,
    stat="density"
)

ax[0].set_title("a) Simulating interactions \nreinstates the ceiling")
ax[0].set_xlabel(r"mean $p_C$")

intrinsic_df = pd.concat([introspection_df, aspiration_df])

sns.histplot(
    data=intrinsic_df,
    x="p_C",
    alpha=0.45,
    hue="process",
    palette={
        "Moran":moran_colour,
        "Fermi":fermi_colour,
        "Wright-Fisher":wf_colour,
        "introspection":introspection_colour,
        "aspiration":aspiration_colour
    },
    ax=ax[1],
    bins=20,
    stat="density"
)

ax[1].set_title("b) Simulated intrinsic processes escape")
ax[1].set_xlabel(r"mean $p_C$")

ax[0].set_xlim(0,1)
ax[1].set_xlim(0,1)

ax[0].axvline(x=0.5, color=baseline_colour, linestyle="dashed")
ax[1].axvline(x=0.5, color=baseline_colour, linestyle="dashed")

plt.tight_layout()
plt.savefig(here.parent/"main.pdf")
plt.savefig(here.parents[2]/"tex/simulated_subgroups.pdf")