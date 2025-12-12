import torch
from .model import GlucoseModel


class Glucose:
    def __init__(self):
        self.gluco_max, self.gluco_min = 10.5, 4.8
        self.model = GlucoseModel(in_channels=18)
        pretrained_dict = torch.load('ml_models/best_Gluco_NET_MSE_LDS_True_laplace_9_inverse_shuffled_lr_0.001.pt',
                                     map_location=torch.device('cpu'))['model']
        model_dict = self.model.state_dict()
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict)
        self.model.eval()

    def __call__(self, rgb_signal):
        rgb_signal = torch.tensor(rgb_signal).float()
        rgb_shape = rgb_signal.shape
        input_rgb_models = rgb_signal.reshape((rgb_shape[0] * rgb_shape[1], rgb_shape[2]))[None, :, :256]
        glucose = self.model(input_rgb_models)[0, 0, 0].item() * (self.gluco_max - self.gluco_min) + self.gluco_min
        return glucose
