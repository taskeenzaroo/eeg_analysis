#look at one participant before deciding which channels are bad
#example: python inspect_channels.py 12 --data-dir data
#
#this is the manual part. the script flags suspicious channels with the robust z score and
#shows their psd in 3 time windows. then you decide and add the bad ones to bad_channels.py
#rule i used: mark a channel bad if it has ~5 db more power than its neighbouring electrodes
#across 15-40 hz in more than one time window

import argparse
from pathlib import Path

from neuroscope.preprocessing import load_eeg, find_bad_channels, plot_psd_badch, hf_floor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("participant", type=int)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--run", default="R04")
    parser.add_argument("--z", type=float, default=3.5)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    name = f"S{args.participant:03d}{args.run}.edf"
    path = data_dir / name
    if not path.exists():
        path = data_dir / f"S{args.participant:03d}" / name

    filtered_raw = load_eeg(path)

    bads, z_scores = find_bad_channels(filtered_raw, z_thresh=args.z)
    print("\nflagged by robust z score:", bads)
    print("hf floor (median 20-40 hz power):", round(hf_floor(filtered_raw), 1), "dB")

    if not bads:
        print("nothing flagged")
        return

    #plot the flagged channels, also look at the raw trace
    filtered_raw.plot(picks=bads, duration=40, scalings={"eeg": 100e-6})
    for tmin, tmax in [(0, 20), (20, 40), (40, 60)]:
        plot_psd_badch(filtered_raw, bads, tmin, tmax)


if __name__ == "__main__":
    main()
