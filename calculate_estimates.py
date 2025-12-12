from BVP import calculate_ICA_POH, calculate_CHROME_DEHAAN, calculate_POS_WANG
from vital_calculations import get_spo2, calculate_vitals, rr_from_bvp
from models.blood_pressure import bp_numerical_classifier
from utils import (print_window_results,health_score_calculator)
from vital_calculations.hrv import calculate_stress_level
from toolconfig import ToolConfig

def calculate_estimates( attempt_id, rgb_signal, fps, window_count ,device_id=None ):

    # if rgb_averaging:
    #     rgb_signal = moving_average(rgb_list, 5, True)  # window size = 5 is found out experimentally
    # else:
    #     rgb_signal = rgb_list

    spo2_raw = get_spo2(rgb_signal)

    # Calculating Vitals

    bvp_pos = calculate_POS_WANG(rgb_signal, fps)
    bvp_pos_raw = calculate_POS_WANG(rgb_signal, fps, bandpass=False)
    bvp_ica = calculate_ICA_POH(rgb_signal, fps)
    bvp_chrome = calculate_CHROME_DEHAAN(rgb_signal, fps)

    tools = ToolConfig()

    sbp, _, _ =  tools.models.blood_pressure_predictor(bvp_ica)
    _, dbp, _ = tools.models.blood_pressure_predictor(bvp_chrome)
    bp_class = bp_numerical_classifier(sbp, dbp)
    glucose = tools.models.glucose_predictor(rgb_signal)
    hemo = tools.models.hemoglobin_predictor(rgb_signal)

    vitals = calculate_vitals(bvp_pos, fps)
    
    hr = vitals['hr']
    RMSSD = vitals['rmssd']
    SDNN = vitals['sdnn']
    PNN50 = vitals['pnn50']

    ########## RR calculation ##############
    rr = rr_from_bvp(bvp_pos_raw, fps, min_hz=0.15, max_hz=0.4)
    ################################################

    # print('\nUsing B BVPs')
    print_window_results(hr, rr, RMSSD, SDNN, PNN50, sbp, dbp)

    ## Need to add to the GUI
    health_score = health_score_calculator(hr,SDNN,bp_class,glucose,hemo)

    # Calculate stress level for this window
    stress_level = calculate_stress_level(SDNN)

    
    estimates_dict = dict(window_count=float(window_count),
                            SPO2="{:.2f}".format((spo2_raw[0] * 100.0).item()),
                            HR="{:.2f}".format(hr),
                            RR="{:.2f}".format(rr),
                            RMSSD="{:.2f}".format(RMSSD),
                            SDNN="{:.2f}".format(SDNN),
                            PNN50="{:.2f}".format(PNN50),
                            SBP="{:.2f}".format(sbp),
                            DBP="{:.2f}".format(dbp),
                            HEMOGLOBIN="{:.2f}".format(hemo),
                            GLUCOSE="{:.2f}".format(glucose),
                            HEALTH_SCORE="{:.2f}".format(health_score),
                            STRESS_LEVEL=stress_level)

    estimates_dict['job_id'] = attempt_id
    estimates_dict["device_id"] = device_id
    # estimates_tuple = (window_count, spo2_raw * 100.0, [hr_B_wod_ro],
    #                    [rr_dict_fft],
    #                    [hrv_dict_B_wod_ro], None)
    estimates_tuple = None
    bvp_B_wod = None

    return estimates_dict, estimates_tuple, rgb_signal, bvp_B_wod