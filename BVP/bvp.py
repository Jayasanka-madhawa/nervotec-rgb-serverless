from . import bvp_methods as bvp_methods
import numpy as np
from scipy.signal import butter
import scipy
from signal_processing import detrend



def calculate_CHROME_DEHAAN(rgb_signal, fps, bandpass=True):
    bvps = []
    for roi in range(rgb_signal.shape[0]):
        bvp = bvp_methods.CHROME_DEHAAN(rgb_signal.transpose(0,2,1)[roi,:],fps)
        bvp = detrend(bvp, 100)
        if bandpass:
            [b, a] = butter(1, [0.6 / fps * 2, 3.3 / fps * 2], btype='bandpass')
            bvp = scipy.signal.filtfilt(b, a, np.double(bvp))
        bvps.append(bvp)
    return np.array(bvps)


def calculate_POS_WANG(rgb_signal, fps, bandpass=True):
    bvps = []
    for roi in range(rgb_signal.shape[0]):
        bvp = bvp_methods.POS_WANG(rgb_signal.transpose(0,2,1)[roi,:],fps)
        bvp = detrend(bvp, 100)
        if bandpass:
            [b, a] = butter(1, [0.6 / fps * 2, 3.3 / fps * 2], btype='bandpass')
            bvp = scipy.signal.filtfilt(b, a, np.double(bvp))
        bvps.append(bvp)

    return np.array(bvps)

def calculate_ICA_POH(rgb_signal, fps, bandpass=True):
    bvps = []
    for roi in range(rgb_signal.shape[0]):
        bvp = bvp_methods.ICA_POH(rgb_signal.transpose(0,2,1)[roi,:],fps)
        bvp = detrend(bvp, 100)
        if bandpass:
            [b, a] = butter(1, [0.6 / fps * 2, 3.3 / fps * 2], btype='bandpass')
            bvp = scipy.signal.filtfilt(b, a, np.double(bvp))
        bvps.append(bvp)
    return np.array(bvps)

