
#--------------------------------
# Imports
import pandas as pd
import matplotlib.pyplot as plt
#--------------------------------

df = pd.read_csv("BP_simple_graph_results.csv")

print("Skupno poskusov:", len(df))
print("Konvergiranih:", df["converged"].sum())
print("Nekonvergiranih:", (~df["converged"]).sum())

networks = ["Chain 8", "Ring 8", "Grid 3x3", "Grid 4x4"]

colors = {
    "Chain 8": "#1454B8",
    "Ring 8": "#64748B",
    "Grid 3x3": "#F28B82",
    "Grid 4x4": "#B91C1C",
}

df = df[
    df["network"].isin(networks)
    & df["converged"]
]

results = (
    df.groupby(["network", "s"])["relative_error"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(8, 4.5))

# Transparent background
fig.patch.set_alpha(0)
ax.patch.set_alpha(0)

for network in networks:
    group = results[results["network"] == network]

    ax.plot(
        group["s"],
        group["relative_error"] * 100,
        marker="o",
        linewidth=2.5,
        markersize=6,
        color=colors[network],
        label=network
    )

ax.set_xlabel("Moč interakcij (s)", fontsize=12)
ax.set_ylabel("Relativna napaka (%)", fontsize=12)

ax.set_xticks([1, 1.5, 2, 3, 5, 10])
ax.set_xticklabels(["1", "1,5", "2", "3", "5", "10"])

ax.grid(alpha=0.2, linestyle="--")

# Cleaner axes
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(frameon=False, fontsize=10)

plt.tight_layout()

# Transparent vector PDF
plt.savefig(
    "bp_interaction_error.pdf",
    transparent=True,
    bbox_inches="tight"
)

# Transparent PNG for PowerPoint
plt.savefig(
    "bp_interaction_error.png",
    transparent=True,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
#--------------------------------
