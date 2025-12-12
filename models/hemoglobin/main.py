import torch
from .model import HemoglobinModel


class Hemo:
    def __init__(self):
        self.hemo_max, self.hemo_min = 17.0, 7.4
        self.model = HemoglobinModel(18)
        pretrained_dict = torch.load('ml_models/best_HemoRGB_NET_MSE_LDS_True_triang_9_sqrt_inv_shuffled_lr_0.001.pt',
                                     map_location=torch.device('cpu'))['model']
        model_dict = self.model.state_dict()
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict)
        self.model.eval()

    def __call__(self, rgb_signal):
        rgb_signal = torch.tensor(rgb_signal).float()
        rgb_shape = rgb_signal.shape
        input_rgb_models = rgb_signal.reshape((rgb_shape[0] * rgb_shape[1], rgb_shape[2]))[None, :, :256]

        hemo = self.model(input_rgb_models)[0, 0, 0].item() * (self.hemo_max - self.hemo_min) + self.hemo_min

        return hemo
