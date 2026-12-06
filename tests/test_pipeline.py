#runs the pipeline on fake eeg so we know the code works without downloading the dataset
#python tests/test_pipeline.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import mne

from neuroscope.preprocessing import find_bad_channels, set_bads
from neuroscope.analysis import analyze_participant
from neuroscope import stats


ch_names_64 = ["Fc5.", "Fc3.", "Fc1.", "Fcz.", "Fc2.", "Fc4.", "Fc6.", "C5..", "C3..", "C1..", "Cz..", "C2..", "C4..", "C6..",
    "Cp5.", "Cp3.", "Cp1.", "Cpz.", "Cp2.", "Cp4.", "Cp6.", "Fp1.", "Fpz.", "Fp2.", "Af7.", "Af3.", "Afz.", "Af4.", "Af8.",
    "F7..", "F5..", "F3..", "F1..", "Fz..", "F2..", "F4..", "F6..", "F8..", "Ft7.", "Ft8.", "T7..", "T8..", "T9..", "T10.",
    "Tp7.", "Tp8.", "P7..", "P5..", "P3..", "P1..", "Pz..", "P2..", "P4..", "P6..", "P8..", "Po7.", "Po3.", "Poz.", "Po4.",
    "Po8.", "O1..", "Oz..", "O2..", "Iz.."]

def make_fake_raw(seed=0, lateralized=True):
    rng = np.random.default_rng(seed)
    sfreq = 160
    #real 64 channel names, c3 and c4 first so the rows are easy to find
    names = ["C3..", "C4.."] + [c for c in ch_names_64 if c not in ("C3..", "C4..")]
    n_ch = len(names)
    n_samples = sfreq * 125

    data = rng.normal(0, 10e-6, size=(n_ch, n_samples))

    #trials: 4s each, 4s rest in between, 15 of them
    t = np.arange(n_samples) / sfreq
    onsets, descriptions = [], []
    start = 2.0
    for i in range(15):
        onsets.append(start)
        descriptions.append("T0")
        onsets.append(start + 4)
        descriptions.append("T1" if i % 2 == 0 else "T2")
        start += 8

    #fake mu rhythm on c3/c4, lower on the opposite side during imagery
    mu = 15e-6 * np.sin(2 * np.pi * 10 * t)
    data[0] += mu
    data[1] += mu
    if lateralized:
        for onset, desc in zip(onsets, descriptions):
            idx = (t >= onset) & (t < onset + 4)
            if desc == "T1":      #left imagery -> c4 (row 1) drops
                data[1, idx] -= 0.7 * mu[idx]
            elif desc == "T2":    #right imagery -> c3 (row 0) drops
                data[0, idx] -= 0.7 * mu[idx]

    info = mne.create_info(names, sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(mne.Annotations(onsets, [4] * len(onsets), descriptions))
    raw.filter(1, 40, picks="eeg", verbose=False)
    return raw


def test_one_participant():
    raw = make_fake_raw()
    bads, z = find_bad_channels(raw)
    #c3 and c4 can never be bad, fake mu makes them look noisy so drop them from the list
    bads = [b for b in bads if b not in ("C3..", "C4..")]
    clean = set_bads(raw, bads[:1])
    res = analyze_participant(clean)

    assert res["n_trials"]["Left"] > 0 and res["n_trials"]["Right"] > 0
    #fake data is lateralized so the median mu lateralization should be positive
    assert res["summary"]["Mu"]["Left"]["Median"] > 0
    assert res["summary"]["Mu"]["Right"]["Median"] > 0
    print("one participant ok", res["n_trials"])


def test_group():
    all_lat = []
    for seed in range(8):
        raw = make_fake_raw(seed=seed)
        all_lat.append(analyze_participant(raw)["lat"])

    group = stats.participant_medians(all_lat)
    table = stats.group_stats(group)
    print(table.round(4).to_string(index=False))
    assert len(table) == 4
    assert (table.loc[table["Band"] == "Mu", "Median_dB"] > 0).all()

    lr = stats.left_vs_right(group)
    assert len(lr) == 2
    print("group ok")


if __name__ == "__main__":
    test_one_participant()
    test_group()
