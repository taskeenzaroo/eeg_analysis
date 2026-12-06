# bad channels i marked for each participant after looking at the raw plots and psd plots
# (see inspect_channels.py to do the same for a new participant)
# empty list = looked at the suspicious channels, they were fine so nothing was removed
#
# note: participant 3 and 9 had a higher power floor across all channels, that's the participant
# not a single channel so i didn't mark anything there

bad_channels = {
    1:  ["T8.."],
    2:  ["T7..", "F7..", "F8.."],
    3:  [],
    4:  ["Ft8."],
    5:  [],
    6:  ["T7.."],
    7:  ["T7..", "T10."],
    8:  [],
    9:  [],
    10: [],
    11: ["Tp7."],
    12: [],
    13: ["T10."],
    14: ["F7.."],
    15: ["T8.."],
    16: ["T8..", "Tp8."],
    17: ["Ft7."],
    18: [],
    19: [],
    20: [],
}
