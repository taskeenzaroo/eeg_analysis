import numpy as np
import mne
import matplotlib.pyplot as plt
from pathlib import Path

#blink heavy channels we don't use when looking for bad channels
frontal_electrodes_prefix = ("Fp", "Af")
roi = ["C3..", "C4.."]      #channels our analysis depends on


def load_eeg(file_path):
    #load the edf file, print the basic info and filter 1-40 hz
    file_path = Path(file_path)
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)

    print(file_path.name, "|", len(raw.ch_names), "channels |",
          round(raw.times[-1] / 60, 2), "min |", raw.info["sfreq"], "Hz")

    filtered_raw = raw.copy().filter(
        l_freq=1,
        h_freq=40,
        picks="eeg",
        verbose=False
    )
    return filtered_raw


def find_bad_channels(filtered_raw, z_thresh=3.5):
    eeg = filtered_raw.copy().pick("eeg")
    names = eeg.ch_names
    #std of every channel
    stds = eeg.get_data().std(axis=1)

    #true for non frontal channels
    use = np.array([not n.startswith(frontal_electrodes_prefix) for n in names])
    median = np.median(stds[use])
    #mad = median of distances of every channel's std from the median
    mad = np.median(np.abs(stds[use] - median))
    if mad == 0:
        mad = 1e-12

    #robust zscore, how far the channel is from the median std
    robust_z = 0.6745 * (stds - median) / mad
    #flag only non frontal channels
    bads = [n for n, z, u in zip(names, robust_z, use)
            if u and abs(z) > z_thresh]
    return bads, dict(zip(names, np.round(robust_z, 2)))


def plot_psd_badch(raw, picks, tmin, tmax):
    #psd of the suspicious channels in a time window, so we can compare them to the neighbours
    segment = raw.copy().crop(tmin=tmin, tmax=tmax)
    psd = segment.compute_psd(picks=picks, method="welch", fmin=1, fmax=40,
                              n_fft=320, n_overlap=160, verbose=False)
    data, freqs = psd.get_data(return_freqs=True)
    colors = plt.cm.turbo(np.linspace(0, 1, len(psd.ch_names)))

    fig, ax = plt.subplots(figsize=(12, 5))
    for ch, color, p in zip(psd.ch_names, colors, data):
        ax.plot(freqs, 10 * np.log10(p * 1e12), color=color, linewidth=1.8, label=ch)
    ax.axvspan(8, 13, color="gray", alpha=0.15, label="Mu (8-13 Hz)")
    ax.axvspan(13, 30, color="gold", alpha=0.10, label="Beta (13-30 Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power spectral density (dB µV²/Hz)")
    ax.set_title(f"Electrode PSD ({tmin}-{tmax} s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    plt.show()


def hf_floor(raw):
    #median 20-40 hz power over all channels. if one participant has a high floor
    #on every channel its the participant, not a bad channel
    psd = raw.compute_psd(fmin=20, fmax=40, n_fft=320, n_overlap=160, verbose=False)
    data = psd.get_data()
    return np.median(10 * np.log10(data.mean(axis=1) * 1e12))


def set_bads(raw, bads):
    #mark the channels bad on a copy so the original stays untouched
    clean = raw.copy()
    clean.info["bads"] = list(bads)
    return clean
