import numpy as np


def get_spo2(rgb_signal, a=1.0, b=0.02):
    """
    Returns an estimated SpO2 value.
    
    Parameters
    ----------
    rgb_signal : array
        RGB signal data
    a : int, optional
        A constant, by default 1.
    b : float, optional
        B constant, by default 0.02.

    """
    r_signal = rgb_signal[:, 0]
    b_signal = rgb_signal[:, 2]

    ac_r = np.std(r_signal, axis=1)
    dc_r = np.mean(r_signal, axis=1)
    ac_b = np.std(b_signal, axis=1)
    dc_b = np.mean(b_signal, axis=1)

    spo2 = a - b * ((ac_r / dc_r) / (ac_b / dc_b))

    for i in range(len(spo2)):
        if np.isnan(spo2[i]):
            spo2[i] = 98

    return spo2
