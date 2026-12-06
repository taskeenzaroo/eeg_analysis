import numpy as np
import mne
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from neuroscope.preprocessing import roi

#np.trapz got renamed in numpy 2
trapz = getattr(np, "trapezoid", None) or np.trapz

freq_bands = {
    "Mu": (8, 13),
    "Beta": (13, 30)
}


def avg_referencing(filtered_raw):
    #bad channels are left out of the average
    avg_ref_filtered = filtered_raw.copy().set_eeg_reference(
        ref_channels="average",
        projection=False,
        verbose=False
    )
    return avg_ref_filtered


def create_epochs(filtered_file, verbose=False):
    #if C3 or C4 itself was marked bad there is nothing to analyse
    for ch in roi:
        if ch in filtered_file.info["bads"]:
            raise ValueError(f"{ch} is marked as bad, cant do the lateralization")

    events, event_id = mne.events_from_annotations(filtered_file, verbose=False)

    if verbose:
        print("Number of events:", len(events))
        print("Event ID:", event_id)
        codes, counts = np.unique(events[:, 2], return_counts=True)
        for code, count in zip(codes, counts):
            print(f"Event {code}: {count} occurences")

    for needed in ["T0", "T1", "T2"]:
        if needed not in event_id:
            raise ValueError(f"event {needed} not found, got {list(event_id)}")

    #4 sec epochs, only C3 and C4
    epochs = mne.Epochs(
        filtered_file,
        events,
        event_id={"Rest": event_id["T0"], "Left": event_id["T1"], "Right": event_id["T2"]},
        tmin=0,
        tmax=4 - 1 / filtered_file.info["sfreq"],
        baseline=None,
        picks=roi,
        preload=True,
        verbose=False
    )

    right_epoch = epochs["Right"]
    left_epoch = epochs["Left"]
    rest_epoch = epochs["Rest"]
    return right_epoch, left_epoch, rest_epoch


def calculate_psd(right_epoch, left_epoch, rest_epoch):
    #psd tells us how the power is distributed across frequencies
    left_psd = left_epoch.compute_psd(method="welch", fmin=1, fmax=40, verbose=False)
    right_psd = right_epoch.compute_psd(method="welch", fmin=1, fmax=40, verbose=False)
    rest_psd = rest_epoch.compute_psd(method="welch", fmin=1, fmax=40, verbose=False)
    return left_psd, right_psd, rest_psd


def plot_psd_c3_c4(left_psd, right_psd, rest_psd, save_path=None):
    #C3 in blue and C4 in red so we can tell them apart
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, (psd_data, title) in zip(axes, [(left_psd, "Left-hand imagery"),
                                           (right_psd, "Right-hand imagery"),
                                           (rest_psd, "Rest")]):
        data = psd_data.get_data().mean(axis=0)
        freqs = psd_data.freqs

        ax.plot(freqs, 10 * np.log10(data[0] * 1e12), color="blue", label="C3")
        ax.plot(freqs, 10 * np.log10(data[1] * 1e12), color="red", label="C4")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Power (dB µV²/Hz)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def calculate_band_power(left_psd, right_psd, rest_psd):
    #band power = area under the psd curve in the frequency range
    #data is (trials, channels, frequencies)
    left_data, freq = left_psd.get_data(return_freqs=True)
    right_data = right_psd.get_data()
    rest_data = rest_psd.get_data()

    results = {}
    for band, (fmin, fmax) in freq_bands.items():
        freq_range = (freq >= fmin) & (freq <= fmax)

        left_power = trapz(left_data[:, :, freq_range], x=freq[freq_range], axis=-1)
        right_power = trapz(right_data[:, :, freq_range], x=freq[freq_range], axis=-1)
        rest_power = trapz(rest_data[:, :, freq_range], x=freq[freq_range], axis=-1)

        #stored in µV²
        results[band] = {
            "Left": left_power * 1e12,
            "Right": right_power * 1e12,
            "Rest": rest_power * 1e12
        }

    return results


def calculate_power_change(band_power):
    #change in power relative to rest in dB (negative = power dropped = ERD)
    results = {}

    for band in band_power:
        left_power = band_power[band]["Left"]
        right_power = band_power[band]["Right"]
        rest_power = band_power[band]["Rest"]

        #geometric mean of rest trials for each channel
        rest_baseline = np.exp(np.log(rest_power).mean(axis=0))

        left_change = 10 * np.log10(left_power / rest_baseline)
        right_change = 10 * np.log10(right_power / rest_baseline)

        results[band] = {
            "Left": left_change,
            "Right": right_change
        }

    return results


def calculate_lateralization(power_change):
    #positive value = contralateral pattern (more power drop on the opposite side)
    #column 0 is C3, column 1 is C4
    results = {}
    for band in power_change:
        left_change = power_change[band]["Left"]
        right_change = power_change[band]["Right"]

        #left hand imagery -> right hemisphere (C4) should drop more, so C3 - C4 > 0
        left_lateralization = left_change[:, 0] - left_change[:, 1]

        #right hand imagery -> left hemisphere (C3) should drop more, so C4 - C3 > 0
        right_lateralization = right_change[:, 1] - right_change[:, 0]

        results[band] = {
            "Left": left_lateralization,
            "Right": right_lateralization
        }
    return results


def inspect_lateralization(lateralization_results):
    #median and proportion of positive trials for every band and condition
    results = {}
    for band in lateralization_results:
        results[band] = {}
        for cond in ["Left", "Right"]:
            values = lateralization_results[band][cond]
            results[band][cond] = {
                "Median": np.median(values),
                "Positive_trials": np.mean(values > 0)
            }
    return results


def significance_test(lateralization_results):
    #trial level test for one participant (not the main result, the group test is)
    p_values = {}
    for band in lateralization_results:
        p_values[band] = {}
        for cond in ["Left", "Right"]:
            values = lateralization_results[band][cond]
            try:
                stat, p = wilcoxon(values, alternative="greater")
            except ValueError:
                #all differences zero or no data
                p = np.nan
            p_values[band][cond] = p
    return p_values


def analyze_participant(filtered_raw, verbose=False, plot_path=None):
    #filtered_raw should already have its bad channels marked
    avg_ref_filtered = avg_referencing(filtered_raw)

    right_epoch, left_epoch, rest_epoch = create_epochs(avg_ref_filtered, verbose=verbose)

    n_trials = {"Left": len(left_epoch), "Right": len(right_epoch), "Rest": len(rest_epoch)}

    left_psd, right_psd, rest_psd = calculate_psd(right_epoch, left_epoch, rest_epoch)
    if plot_path:
        plot_psd_c3_c4(left_psd, right_psd, rest_psd, save_path=plot_path)

    band_power = calculate_band_power(left_psd, right_psd, rest_psd)
    power_change = calculate_power_change(band_power)
    lateralization_results = calculate_lateralization(power_change)

    summary = inspect_lateralization(lateralization_results)
    p_values = significance_test(lateralization_results)

    if verbose:
        for band in summary:
            for cond in ["Left", "Right"]:
                s = summary[band][cond]
                print(f"{band} {cond}: median {s['Median']:.2f} dB, "
                      f"{s['Positive_trials'] * 100:.0f}% positive trials, "
                      f"p = {p_values[band][cond]:.3f}")

    return {
        "lat": lateralization_results,
        "summary": summary,
        "p_values": p_values,
        "band_power": band_power,
        "power_change": power_change,
        "n_trials": n_trials
    }
