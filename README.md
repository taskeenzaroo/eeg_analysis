# NeuroScope: EEG motor imagery lateralization

Does imagining a hand movement change brain activity on the opposite side of the head?

Research says the left sensorimotor cortex controls the right hand and the right one controls the left hand.
So when someone only *imagines* moving their left hand, mu (8-13 Hz) and beta (13-30 Hz) power should drop more
at C4 (right side) than at C3 (left side), and the other way round for the right hand.
This project tests that on real EEG recordings from 109 participants.

## Result

Lateralization is positive when the side opposite to the imagined hand dropped more in power.
All four conditions were significantly above zero after Holm correction.

| Band | Imagery | Median (dB) | 95% CI | Participants > 0 | Holm p |
|------|---------|-------------|--------|------------------|--------|
| Mu   | Left    | 0.36 | [0.12, 0.75] | 69/109 | 0.0002 |
| Mu   | Right   | 0.22 | [0.10, 0.50] | 67/109 | 0.0038 |
| Beta | Left    | 0.20 | [0.07, 0.35] | 67/109 | 0.0022 |
| Beta | Right   | 0.30 | [0.13, 0.51] | 69/109 | 0.0002 |

![Forest plot](results/figures/neuroscope_statistical_summary.png)

- The pattern matches the research: the hemisphere opposite to the imagined hand showed a bigger drop in mu and beta power.
- The effect is **small** (about 0.2 to 0.4 dB) and shows in roughly 61% to 63% of participants. It is a group level tendency, not something every person shows.
- Left and right hand imagery did not differ from each other (paired Wilcoxon: mu p = 0.38, beta p = 0.70).
- The result was stable as the sample grew: with the first 20 participants only beta-left was significant, with 59 all four were, and with all 109 the intervals got tighter.

## Data

EEG Motor Movement/Imagery dataset from PhysioNet (recorded with BCI2000): 109 participants, 64 channels, mostly 160 Hz, EDF files named like `S001R04.edf`.
Run 4 is imagined left/right fist movement. Events: `T0` rest, `T1` left, `T2` right.
The data files are not in this repo. Download them from PhysioNet and put them in `data/`
(either `data/S001R04.edf` or `data/S001/S001R04.edf`).

- Goldberger et al. (2000), PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23).
- Schalk et al. (2004), BCI2000: a general-purpose brain-computer interface system. *IEEE Trans. Biomed. Eng.* 51(6).

## What the pipeline does

1. load the edf and band-pass filter 1-40 Hz
2. flag bad channels (robust z score on channel std), checked by eye with psd plots
3. average reference (bad channels left out)
4. cut 4 second epochs for rest / left / right at C3 and C4
5. welch psd -> mu and beta band power
6. power change vs rest in dB (negative = event related desynchronization)
7. lateralization = how much more the *opposite* side dropped (positive = what the research predicts)
   - left imagery: C3 - C4
   - right imagery: C4 - C3
8. one median per participant (trials from the same person are not independent), then a one sided Wilcoxon test against 0,
   bootstrap 95% CI, and Holm correction for the 4 tests

## Structure

```
bad_channels.py        bad channel decisions per participant
inspect_channels.py    look at a new participant and decide the bad channels
run_pipeline.py        runs everything, saves tables and figures in results/
neuroscope/
    preprocessing.py   loading, filtering, bad channel detection, optional ICA
    analysis.py        epochs, psd, band power, lateralization
    stats.py           group tests, bootstrap, holm
    plots.py           group figures
tests/test_pipeline.py runs the pipeline on fake eeg (no download needed)
```

## How to run

```
pip install -r requirements.txt
python tests/test_pipeline.py                       # check that everything works
python inspect_channels.py 21 --data-dir data       # decide bad channels for a participant
python run_pipeline.py --data-dir data --n-participants 109
```

Outputs in `results/`: `group_stats.csv`, `left_vs_right.csv`, `participant_lateralization.csv`,
`participant_log.csv` (who was kept or excluded) and the figures.

Optional cleaning, off by default (use a different `--out-dir` each time to compare):

```
python run_pipeline.py --data-dir data --n-participants 109 --reject-uv 150 --out-dir results_reject
python run_pipeline.py --data-dir data --n-participants 109 --ica --reject-uv 150 --out-dir results_ica
```

## Limitations

- **Bad channels were only checked by eye for the first 20 participants.** For participants 21 to 109 no channels were removed.
- **No artifact removal in the reported result.** No ICA or epoch rejection was applied, so blinks and movement are not cleaned apart from bad channel handling and filtering.
- **Nobody was excluded.** All 109 participants passed the only checks (enough trials, finite values), so the sample is not noise screened.
- Participants 88, 92 and 100 were recorded at 128 Hz instead of 160 Hz and have fewer trials.
- Only run 4 is used, so there are about 7 to 8 trials per condition per person. Runs 8 and 12 are also left/right imagery and would triple that.
- Only C3 and C4 are analysed, with rest as the baseline.
- The tests are one sided because the direction was set in advance from the research. The effects are small, so this says nothing about how well a single person's imagery could be classified.
