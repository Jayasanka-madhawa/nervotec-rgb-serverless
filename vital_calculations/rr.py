
import numpy as np
import scipy
from scipy.signal import butter
from vital_calculations.calculate_vitals import remove_outliers_and_average

def bvp_to_rr_signal(bvp_signal, fps, min_hz=0.15, max_hz=0.4):

    [b, a] = butter(1, [min_hz / fps * 2, max_hz / fps * 2], btype='bandpass')
    bvp_signal = scipy.signal.filtfilt(b, a, np.double(bvp_signal))

    len_data = len(bvp_signal)
    frequency = np.fft.fftfreq(len_data, d=1 / fps)
    frequency = frequency[range(int(len_data / 2))]  # only positive frequencies

    psd_var = np.fft.fft(bvp_signal) / len_data
    psd_var = psd_var[range(int(len_data / 2))]
    psd = np.power(np.abs(psd_var), 2)
    rr = frequency[np.argmax(psd)] * 60
    rr = 12 if (rr > 24 or rr < 6) else rr
    
    return rr


def rr_from_bvp(bvp_per_roi, fps, min_hz=0.15, max_hz=0.4):

    rr_per_roi = []

    for roi in range(bvp_per_roi.shape[0]):
        rr_per_roi.append(bvp_to_rr_signal(bvp_per_roi[roi], fps, min_hz, max_hz))

    rr = remove_outliers_and_average(rr_per_roi, method='zscore')

    return rr
