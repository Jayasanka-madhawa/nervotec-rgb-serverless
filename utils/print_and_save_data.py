import pandas as pd
import os
import pickle
from tabulate import tabulate
from statistics import mean, median
import numpy as np


def print_window_results(hr, rr, RMSSD, SDNN, PNN50, sbp, dbp):
    """
    Prints the vital sign results for a given window.

    Args:
        hr (float): Heart rate value
        rr (float): Respiratory rate value 
        RMSSD (float): Root mean square of successive differences HRV measure
        SDNN (float): Standard deviation of NN intervals HRV measure
        PNN50 (float): Proportion of NN intervals differing by >50ms HRV measure
        sbp (float): Systolic blood pressure value
        dbp (float): Diastolic blood pressure value

    Returns:
        None
    """
    print("Window Results:")
    print(f"HR: {hr:.0f} bpm")
    print(f"RR: {rr:.0f} brpm")
    print(f"RMSSD: {RMSSD:.2f} ms")
    print(f"SDNN: {SDNN:.2f} ms")
    print(f"PNN50: {PNN50:.0f}%")
    print(f"SBP: {sbp:.0f} mmHg")
    print(f"DBP: {dbp:.0f} mmHg")
    print("")  # blank line for readability
