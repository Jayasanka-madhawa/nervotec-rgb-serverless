import numpy as np


def peak_finder_bp(src_signal, trim_last=True, max_val=1.0):
    peak_indices = []
    peak_index = -1
    peak_value = -1
    src_signal = (src_signal - src_signal.mean(axis=0)) / src_signal.std(axis=0)
    baseline = np.nanmean(src_signal)

    src_signal = np.array(src_signal)

    for index, val in enumerate(src_signal):
        if val > baseline:
            if peak_value == -1 or val > peak_value:
                peak_index = index
                peak_value = val
        elif val < baseline and peak_index != -1:
            if peak_value > max_val:
                peak_indices.append(peak_index)
            peak_index = -1
            peak_value = -1

    if peak_index != -1:
        peak_indices.append(peak_index)

    if trim_last:
        peak_indices = peak_indices[1:-1]

    if len(peak_indices) < 1:
        return peak_indices.append(np.argmax(src_signal))

    return np.array(peak_indices)


def bp_numerical_classifier(sbp_gt, dbp_gt):
    if sbp_gt < 120 and dbp_gt < 80:
        out = 'Normal'
    elif (120 <= sbp_gt <= 139) or (80 <= dbp_gt <= 89):
        out = 'Prehypertension'
    else:
        out = 'Hypertension'

    return out
