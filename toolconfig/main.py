from models.glucose import Glucose
from models.blood_pressure import BloodPressure

from models.hemoglobin import Hemo


class ToolConfig:
    def __init__(self):
        self.models = ModelConfig()


class ModelConfig:
    def __init__(self):
        self.glucose_predictor = Glucose()
        self.blood_pressure_predictor = BloodPressure()
        self.hemoglobin_predictor = Hemo()
