import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

conditions = [
    ("Mu", "Left"),
    ("Mu", "Right"),
    ("Beta", "Left"),
    ("Beta", "Right")
]


def participant_medians(all_lat):
    #one number per participant per condition = median of their trial lateralization values
    #(trials from the same person are not independent so the group test is on participants)
    group = {
        "Mu": {"Left": [], "Right": []},
        "Beta": {"Left": [], "Right": []}
    }
    for lat in all_lat:
        for band, cond in conditions:
            group[band][cond].append(np.median(lat[band][cond]))
    return group


def bootstrap_ci(values, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)

    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    boot_medians = np.median(samples, axis=1)

    lower, upper = np.percentile(boot_medians, [2.5, 97.5])
    return lower, upper


def group_stats(group):
    #is lateralization above 0 for each band and condition? one sided wilcoxon + holm for 4 tests
    rows = []

    for band, cond in conditions:
        values = np.asarray(group[band][cond], dtype=float)

        try:
            result = wilcoxon(values, alternative="greater", method="auto")
            stat, p = result.statistic, result.pvalue
        except ValueError:
            stat, p = np.nan, np.nan

        lower, upper = bootstrap_ci(values)

        rows.append({
            "Band": band,
            "Condition": cond,
            "n": len(values),
            "Median_dB": np.median(values),
            "CI_low": lower,
            "CI_high": upper,
            "Positive": int((values > 0).sum()),
            "Wilcoxon_stat": stat,
            "p": p
        })

    table = pd.DataFrame(rows)

    #holm correction for the four comparisons
    table["p_holm"] = multipletests(table["p"].fillna(1.0), alpha=0.05, method="holm")[1]
    table["Significant"] = table["p_holm"] < 0.05
    return table


def left_vs_right(group):
    #does left or right hand imagery give stronger lateralization? (paired, two sided)
    rows = []
    for band in ["Mu", "Beta"]:
        left = np.asarray(group[band]["Left"], dtype=float)
        right = np.asarray(group[band]["Right"], dtype=float)
        difference = right - left

        try:
            result = wilcoxon(difference, alternative="two-sided", method="auto")
            stat, p = result.statistic, result.pvalue
        except ValueError:
            stat, p = np.nan, np.nan

        rows.append({
            "Band": band,
            "Median_left": np.median(left),
            "Median_right": np.median(right),
            "Median_diff": np.median(difference),
            "Wilcoxon_stat": stat,
            "p": p
        })
    return pd.DataFrame(rows)


def consistency_matrix(all_lat):
    #% of trials with positive lateralization for every participant and condition
    consistency = []
    for lat in all_lat:
        row = []
        for band, cond in conditions:
            values = np.asarray(lat[band][cond])
            row.append(np.mean(values > 0) * 100)
        consistency.append(row)
    return np.array(consistency)
