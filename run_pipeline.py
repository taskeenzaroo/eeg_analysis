#run the whole analysis for all participants and save tables + figures
#example: python run_pipeline.py --data-dir data --n-participants 100

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neuroscope.preprocessing import load_eeg, set_bads
from neuroscope.analysis import analyze_participant
from neuroscope import stats, plots
from bad_channels import bad_channels


def find_file(data_dir, pid, run):
    #files are named S001R04.edf
    name = f"S{pid:03d}{run}.edf"
    for path in [data_dir / name, data_dir / f"S{pid:03d}" / name]:
        if path.exists():
            return path
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--n-participants", type=int, default=20)
    parser.add_argument("--run", default="R04")
    parser.add_argument("--min-trials", type=int, default=5,
                        help="skip a participant if left or right imagery has fewer trials than this")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_lat = []
    kept_ids = []
    log = []

    for pid in range(1, args.n_participants + 1):
        print(f"\n--- participant {pid} ---")

        path = find_file(data_dir, pid, args.run)
        if path is None:
            print("file not found, skipping")
            log.append({"Participant": pid, "Status": "excluded", "Reason": "file not found", "Bads": ""})
            continue

        if pid not in bad_channels:
            print("no bad channel decision for this participant in bad_channels.py, "
                  "using none. run inspect_channels.py first")
        bads = bad_channels.get(pid, [])

        try:
            filtered_raw = load_eeg(path)
            clean = set_bads(filtered_raw, bads)
            res = analyze_participant(clean, plot_path=fig_dir / f"psd_P{pid}.png")
        except Exception as e:
            print("failed:", e)
            log.append({"Participant": pid, "Status": "excluded", "Reason": str(e), "Bads": ", ".join(bads)})
            continue

        n = res["n_trials"]
        if n["Left"] < args.min_trials or n["Right"] < args.min_trials or n["Rest"] < 2:
            print("not enough trials", n)
            log.append({"Participant": pid, "Status": "excluded", "Reason": f"too few trials {n}", "Bads": ", ".join(bads)})
            continue

        #nan or inf in the lateralization values would break the group stats
        flat = np.concatenate([res["lat"][b][c] for b in res["lat"] for c in res["lat"][b]])
        if not np.all(np.isfinite(flat)):
            print("non finite values, skipping")
            log.append({"Participant": pid, "Status": "excluded", "Reason": "non finite values", "Bads": ", ".join(bads)})
            continue

        for band in ["Mu", "Beta"]:
            for cond in ["Left", "Right"]:
                s = res["summary"][band][cond]
                print(f"{band} {cond}: median {s['Median']:.2f} dB, {s['Positive_trials'] * 100:.0f}% positive trials")

        all_lat.append(res["lat"])
        kept_ids.append(pid)
        log.append({"Participant": pid, "Status": "kept", "Reason": "", "Bads": ", ".join(bads)})

    #-------- group level --------
    log_df = pd.DataFrame(log)
    log_df.to_csv(out_dir / "participant_log.csv", index=False)

    print(f"\n{len(kept_ids)} of {args.n_participants} participants kept")
    if len(kept_ids) < 3:
        print("not enough participants for group stats")
        return

    group = stats.participant_medians(all_lat)

    per_participant = pd.DataFrame({
        "Participant": kept_ids,
        "Mu_Left": group["Mu"]["Left"],
        "Mu_Right": group["Mu"]["Right"],
        "Beta_Left": group["Beta"]["Left"],
        "Beta_Right": group["Beta"]["Right"],
    })
    per_participant.to_csv(out_dir / "participant_lateralization.csv", index=False)

    table = stats.group_stats(group)
    table.to_csv(out_dir / "group_stats.csv", index=False)
    print("\n", table.round(4).to_string(index=False))

    lr = stats.left_vs_right(group)
    lr.to_csv(out_dir / "left_vs_right.csv", index=False)
    print("\nleft vs right imagery\n", lr.round(4).to_string(index=False))

    consistency = stats.consistency_matrix(all_lat)

    plots.participant_bars(group, kept_ids, fig_dir / "participant_lateralization.png")
    plots.group_distributions(group, kept_ids, fig_dir / "group_distributions.png")
    plots.paired_plot(group, fig_dir / "paired_left_right.png")
    plots.consistency_heatmap(consistency, kept_ids, fig_dir / "trial_consistency.png")
    plots.forest_plot(table, fig_dir / "neuroscope_statistical_summary.png")

    print("\nsaved everything in", out_dir)


if __name__ == "__main__":
    main()
