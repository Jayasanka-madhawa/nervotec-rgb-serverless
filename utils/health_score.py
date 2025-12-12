from toolconfig import ToolConfig


def health_score_calculator(hr, sdnn, bp_class, hb1ac, hemo):
    tools = ToolConfig()
    hr_score = 0.1
    hrv_score = 0.1
    bp_score = 0.3
    hb1ac_score = 0.3
    hemo_score = 0.2

    if hr > 145:
        hr_score = hr_score - (hr_score * (hr - 145) / (240 - 145))

    if sdnn < 60:
        hrv_score = hrv_score - (hrv_score * (60 - sdnn) / (60))

    if bp_class == 'Prehypertension':
        bp_score = bp_score * 2 / 4
    elif bp_class == 'Hypertension':
        bp_score = bp_score * 1 / 4

    if hb1ac > 6.2:
        hb1ac_score = hb1ac_score - (
                    hb1ac_score * (hb1ac - 6.2) / (tools.models.glucose_predictor.gluco_max -
                                                    tools.models.glucose_predictor.gluco_min))

    if hemo < 12 or hemo > 18:
        hemo_score = hemo_score * 1 / 4

    final_score = (hr_score + hrv_score + bp_score + hb1ac_score + hemo_score) * 100
    return final_score
