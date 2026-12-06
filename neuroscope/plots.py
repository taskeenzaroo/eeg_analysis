import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from neuroscope.stats import conditions


def participant_bars(group, participant_ids, save_path):
    #lateralization of every participant, left and right imagery side by side
    x = np.arange(len(participant_ids))
    width = 0.35

    fig, axes = plt.subplots(2, 1, figsize=(13, 9))

    for ax, band in zip(axes, ["Mu", "Beta"]):
        left = np.array(group[band]["Left"])
        right = np.array(group[band]["Right"])

        ax.bar(x - width / 2, left, width, label="Left-hand imagery")
        ax.bar(x + width / 2, right, width, label="Right-hand imagery")

        ax.axhline(0, color="black", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"P{i}" for i in participant_ids])
        ax.set_ylabel("Median lateralization (dB)")
        ax.set_title(f"{band} Band: Participant-Level Lateralization")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def group_distributions(group, participant_ids, save_path):
    records = []
    for band, cond in conditions:
        for pid, value in zip(participant_ids, group[band][cond]):
            records.append({
                "Participant": pid,
                "Band": band,
                "Condition": cond,
                "Lateralization": value
            })
    df = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, band in zip(axes, ["Mu", "Beta"]):
        subset = df[df["Band"] == band]

        sns.boxplot(data=subset, x="Condition", y="Lateralization", ax=ax,
                    showfliers=False, width=0.45)
        sns.stripplot(data=subset, x="Condition", y="Lateralization", ax=ax,
                      color="black", alpha=0.7, size=6, jitter=0.12)

        ax.axhline(0, color="gray", linestyle="--")
        ax.set_title(f"{band} Band")
        ax.set_ylabel("Median lateralization (dB)")
        ax.set_xlabel("Imagery condition")

    plt.suptitle("Distribution of EEG Lateralization Across Participants")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def paired_plot(group, save_path):
    #each line is one participant, left imagery -> right imagery
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, band in zip(axes, ["Mu", "Beta"]):
        left = np.array(group[band]["Left"])
        right = np.array(group[band]["Right"])

        for i in range(len(left)):
            ax.plot([0, 1], [left[i], right[i]], marker="o", alpha=0.65, linewidth=1.5)

        ax.axhline(0, color="gray", linestyle="--", alpha=0.7)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Left", "Right"])
        ax.set_title(f"{band} Band")
        ax.set_ylabel("Median lateralization (dB)")
        ax.set_xlim(-0.25, 1.25)
        ax.grid(axis="y", alpha=0.2)

    plt.suptitle("Within-Participant Changes in EEG Lateralization")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def consistency_heatmap(consistency, participant_ids, save_path):
    fig, ax = plt.subplots(figsize=(9, max(5, len(participant_ids) * 0.35)))
    im = ax.imshow(consistency, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(range(4))
    ax.set_xticklabels(["Mu Left", "Mu Right", "Beta Left", "Beta Right"])
    ax.set_yticks(range(len(participant_ids)))
    ax.set_yticklabels([f"P{i}" for i in participant_ids])

    for i in range(consistency.shape[0]):
        for j in range(consistency.shape[1]):
            value = consistency[i, j]
            ax.text(j, i, f"{value:.0f}%", ha="center", va="center",
                    color="white" if value > 60 else "black")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Positive trials (%)")

    ax.set_title("Consistency of EEG Lateralization Across Participants")
    ax.set_xlabel("Motor imagery condition")
    ax.set_ylabel("Participant")

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def forest_plot(table, save_path):
    #median + bootstrap ci for each band/condition, holm p on the right
    medians = table["Median_dB"].values
    ci_lower = table["CI_low"].values
    ci_upper = table["CI_high"].values
    p_adjusted = table["p_holm"].values

    errors = np.array([medians - ci_lower, ci_upper - medians])

    fig, ax = plt.subplots(figsize=(11, 5))
    y = np.arange(len(table))

    ax.errorbar(medians, y, xerr=errors, fmt="o", capsize=5, markersize=8, linewidth=2)
    ax.axvline(0, color="gray", linestyle="--")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{b} {c}" for b, c in zip(table["Band"], table["Condition"])])
    ax.invert_yaxis()
    ax.set_xlabel("Median lateralization (dB)")
    ax.set_title(f"EEG Lateralization: Median and 95% CI (n={table['n'].iloc[0]})")

    #p values in a separate column on the right
    text_x = ci_upper.max() + 0.3
    for i, p in enumerate(p_adjusted):
        ax.text(text_x, i, f"Holm p = {p:.4f}", va="center", fontsize=10)

    ax.set_xlim(min(ci_lower.min(), 0) - 0.4, text_x + 1.4)
    ax.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
