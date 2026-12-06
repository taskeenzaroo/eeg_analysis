# NeuroScope: EEG motor imagery lateralization

Does imagining a hand movement change brain activity on the opposite side of the head?

Research says the left sensorimotor cortex controls the right hand and the right one controls the left hand.
So when someone only *imagines* moving their left hand, mu (8-13 Hz) and beta (13-30 Hz) power should drop more
at C4 (right side) than at C3 (left side), and the other way round for the right hand.
This project checks that on real EEG recordings.

## Data

EEG motor movement/imagery recordings (64 channels, 160 Hz, EDF files named like `S001R04.edf`).
Run 4 = imagined left/right fist movement. Events: `T0` rest, `T1` left, `T2` right.
Download the files and put them in `data/` (either `data/S001R04.edf` or `data/S001/S001R04.edf`).

## What the pipeline does

1. load the edf and band-pass filter 1-40 Hz
2. look for bad channels (robust z score on channel std, then checked by eye with psd plots)
3. average reference (bad channels left out)
4. cut 4 second epochs for rest / left / right at C3 and C4
5. welch psd -> mu and beta band power
6. power change vs rest in dB (negative = ERD)
7. lateralization = how much more the *opposite* side dropped (positive = what the research predicts)
   - left imagery: C3 - C4
   - right imagery: C4 - C3
8. one median per participant -> one sided Wilcoxon test against 0, bootstrap 95% CI, Holm correction for the 4 tests

## Structure

```
bad_channels.py        my bad channel decision for every participant
inspect_channels.py    look at a new participant and decide his bad channels
run_pipeline.py        runs everything, saves tables and figures in results/
neuroscope/
    preprocessing.py   loading, filtering, bad channel detection
    analysis.py        epochs, psd, band power, lateralization
    stats.py           group tests, bootstrap, holm
    plots.py           group figures
tests/test_pipeline.py runs the pipeline on fake eeg (no download needed)
```

## How to run

```
pip install -r requirements.txt
python tests/test_pipeline.py                       # check that everything works
python inspect_channels.py 21 --data-dir data        # new participant? decide bad channels first
python run_pipeline.py --data-dir data --n-participants 20
```

Outputs in `results/`: `group_stats.csv`, `left_vs_right.csv`, `participant_lateralization.csv`,
`participant_log.csv` (who was kept/excluded and why) and the figures.

## Notes

- participants are excluded if the file is missing, the epochs fail, or there are fewer than 5 left/right trials.
  they are all listed in `participant_log.csv`.
- the group test is done on participants (one median each) because trials from the same person aren't independent.
- only run 4 is used right now. runs 8 and 12 are also left/right imagery so using them would give 3x the trials.
- the tests use fake eeg, so passing them means the code works, it says nothing about the real result.
