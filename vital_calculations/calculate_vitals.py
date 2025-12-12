from BPM.bpm_methods import bvp_to_bpm
from .hrv import multiple_peaks_finding, get_hrv_estimates_per_roi, nni_per_roi
import numpy as np


def remove_outliers_and_average(values, method='iqr', threshold=1.5):
    
    values = np.array(values)
    valid_indices = np.ones(len(values), dtype=bool)
    
    if len(values) <= 2:
        # Not enough data points to reliably detect outliers
        return np.mean(values).item()
    
    if method == 'iqr':
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        
        # Find indices of outliers
        outlier_indices = np.where((values < lower_bound) | (values > upper_bound))[0]
        valid_indices[outlier_indices] = False
        
    elif method == 'zscore':
        mean = np.mean(values)
        std = np.std(values)
        if std == 0:  # Avoid division by zero
            return mean.item()
            
        z_scores = np.abs((values - mean) / std)
        outlier_indices = np.where(z_scores > threshold)[0]
        valid_indices[outlier_indices] = False
    
    # Check if we still have values after removing outliers
    if np.sum(valid_indices) == 0:
        # If all values were considered outliers, return the median
        return np.median(values).item()
    
    # Calculate the average of the remaining values
    filtered_values = values[valid_indices]
    return np.mean(filtered_values).item()

def calculate_vitals(bvp, fps):


    hr_per_roi = bvp_to_bpm(bvp, fps=fps, min_hz=0.6)
    
    peaks_indices_per_roi = multiple_peaks_finding(bvp, hr_per_roi=hr_per_roi, fps=fps)
    nni = nni_per_roi(peaks_indices_per_roi)
    hrv_per_roi = get_hrv_estimates_per_roi(nni, fps, freq=True)

    rmssd_per_roi = hrv_per_roi[:, 0]
    sdnn_per_roi = hrv_per_roi[:, 1]
    pnn50_per_roi = hrv_per_roi[:, 2]
    # lf_per_roi = hrv_per_roi[:, 3]
    # hf_per_roi = hrv_per_roi[:, 4]
    # ratio_per_roi = hrv_per_roi[:, 5]

    hr = remove_outliers_and_average(hr_per_roi, method='zscore')
    rmssd = remove_outliers_and_average(rmssd_per_roi, method='zscore')
    sdnn = remove_outliers_and_average(sdnn_per_roi, method='zscore')
    pnn50 = remove_outliers_and_average(pnn50_per_roi, method='zscore')
    
    vitals = {
        'hr': hr,
        'rmssd': rmssd, 
        'sdnn': sdnn,
        'pnn50': pnn50
    }
    return vitals
