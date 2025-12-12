import numpy as np
import pyhrv
import scipy

def estimate_hrv(nni, fps, freq=False):
    """
    Estimates HRV (Heart Rate Variability) parameters including RMSSD, SDNN, PNN50, lf power, hf power, and ratio.

    Parameters:
    nni (array): NNI (Normal-to-Normal Interval) time series data.
    fps (int): Sampling frequency of the data in frames per second.
    freq (bool, optional): Boolean flag to indicate whether to include lf, hf, and ratio values. Defaults to False.

    Returns:
    list: List containing HRV estimates [rmssd, sdnn, pnn50, lf, hf, ratio].

    Notes:
    The current threshold settings (31/10/2022) are:
    - sdnn: 0.75
    - rmssd: 0.5
    - pnn50: 0.5
    - lf power, hf power, ratio: 0.75
    """
    nni_50 = nni_threshold(nni, 0.5) / fps
    nni_75 = nni_threshold(nni, 0.75) / fps
    sdnn = pyhrv.time_domain.sdnn(nni=nni_75)['sdnn'] if len(nni_75) > 1 else 0  # noqa
    rmssd = pyhrv.time_domain.rmssd(nni=nni_50)['rmssd'] if len(nni_50) > 1 else 0  # noqa
    pnn50 = pyhrv.time_domain.nn50(nni=nni_50)['pnn50'] if len(nni_50) > 1 else 0  # noqa
    if freq:
        if len(nni_75) > 3:
            vlf, lf, hf = pyhrv.frequency_domain.welch_psd(nni=nni_75, show=False, mode='dev')[0]['fft_abs']  # noqa
        else:
            vlf, lf, hf = (0, 1, 1)
        ratio = lf / hf
    else:
        lf = 0
        hf = 0
        ratio = 0

    return [rmssd, sdnn, pnn50, lf, hf, ratio]


def get_hrv_estimates_per_roi(nni_per_roi, fps, freq=False):

    hrv_per_lm = []
    for nni in nni_per_roi:
        hrv_per_lm.append(estimate_hrv(nni, fps, freq))
    return np.array(hrv_per_lm)


def multiple_peaks_finding(bvp_signals, hr_per_roi, fps):

    peaks_for_roi = []

    for roi in range(bvp_signals.shape[0]):
        ppg_peaks, _ = scipy.signal.find_peaks(bvp_signals[roi],distance = (fps * (60 / hr_per_roi[roi]))*0.7)
        peaks_for_roi.append(ppg_peaks)
    return peaks_for_roi


def nni_per_signal(peaks):
    """
    Calculates NNI (Normal-to-Normal Interval) from peak indices.

    Parameters:
    peaks (array): Array containing peak indices.

    Returns:
    array: Array containing NNI values.

    """
    nni = []
    peaks = np.array(peaks)
    for n in range(peaks.shape[0]):
        if n == 0:
            continue
        else:
            nni.append(peaks[n] - peaks[n - 1])
    return np.array(nni)


def nni_per_roi(peaks_indices_per_roi):


    nni_per_lm = []
    for peaks_per_lm in peaks_indices_per_roi:
        nni_per_lm.append(nni_per_signal(peaks_per_lm))

    return nni_per_lm

   

def nni_threshold(nni, threshold):
    """
    Applies thresholding to NNI (Normal-to-Normal Interval) data.

    Parameters:
    nni (array): NNI data.
    threshold (float): Threshold value.

    Returns:
    array: NNI data after thresholding.

    """
    nni_copy = np.array(nni)
    # set to 3std, can change in the future
    mean = np.nanmean(nni_copy)
    std = np.std(nni_copy)
    lower = mean - threshold * std
    upper = mean + threshold * std

    for n in range(nni_copy.shape[0]):
        if n < 5:
            if nni_copy[n] < lower:
                nni_copy[n] = mean
            if nni_copy[n] > upper:
                if n == 1:
                    continue
                nni_copy[n] = np.mean(nni_copy[0:n - 1])

            continue
        if nni_copy[n] < lower:  #false positive
            nni_copy[n] = mean
        if nni_copy[n] > upper:  #false negative
            prev_5 = nni_copy[n - 5:n]
            nni_copy[n] = np.mean(prev_5)

    return nni_copy


def calculate_stress_level(sdnn):
    """
    Calculates stress level based on SDNN (Standard Deviation of Normal-to-Normal intervals).
    
    Parameters:
    sdnn (float): SDNN value in milliseconds
    
    Returns:
    str: Stress level classification ("High Stress", "Medium Stress", or "Low Stress")
    
    Notes:
    Stress level classification:
    - SDNN < 20: High Stress
    - 20 <= SDNN <= 50: Medium Stress  
    - SDNN > 50: Low Stress
    """
    if sdnn < 20:
        return "High Stress"
    elif 20 <= sdnn <= 50:
        return "Medium Stress"
    else:
        return "Low Stress"
