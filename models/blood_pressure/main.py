import scipy
import torch
from .model import BloodPressureModel
from .utils import peak_finder_bp, bp_numerical_classifier
import numpy as np


class BloodPressure:
    def __init__(self):
        self.bvps_max, self.bvps_min = 2.543653273107206, -3.
        self.gt_max, self.gt_min = 179.85321581666366, 60.00172925861498
        evaluation_model_path = "ml_models/best_BP_NET_newdata_MSE_shuffled_decoder_denoise_raw_transfer_lr0.001.pt"
        self.model = BloodPressureModel(in_channels=1)
        pretrained_dict = torch.load(evaluation_model_path, map_location=torch.device('cpu'))['model']

        model_dict = self.model.state_dict()
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict)
        self.model.eval()

    def __call__(self, bvp):
        bvp_10sec = scipy.signal.resample(bvp, 1250, axis=1)
        bvp_10sec = (bvp_10sec - self.bvps_min) / (self.bvps_max - self.bvps_min)

        bvp_10sec = torch.tensor(bvp_10sec)[:, None, :].float()

        pred = self.model(bvp_10sec)

        predicted_bp = pred[:, 0, :].cpu().detach().numpy() * (self.gt_max - self.gt_min) + self.gt_min

        sbp_pre = []
        dbp_pre = []

        for i in predicted_bp:
            sbp = np.average(i[peak_finder_bp(i, True, 1.5)])
            dbp = np.average(i[peak_finder_bp(-i, True, 1.5)])

            sbp_pre.append(sbp)
            dbp_pre.append(dbp)

        sbp_final, dbp_final = np.average(sbp_pre), np.average(dbp_pre)
        return sbp_final, dbp_final, bp_numerical_classifier(sbp_final, dbp_final)
