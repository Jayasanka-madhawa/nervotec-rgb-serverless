import torch
import torch.nn as nn
from models.unet import Unet, InterAxialBlock, IncBlock


class HemoglobinModel(Unet):
    def __init__(self, in_channels):
        self.in_channels = in_channels
        self.de11 = None
        self.de10 = None
        self.de8 = None
        self.de7 = None
        self.de6 = None
        self.de5 = None
        self.de4 = None
        self.de9 = None
        self.de3 = None
        self.de2 = None
        self.de1 = None
        self.en5 = None
        self.en4 = None
        self.en3 = None
        self.en2 = None
        self.en1 = None
        self.inter = None
        super().__init__()

    def forward(self, x):
        x = self.inter(x)

        x = nn.ConstantPad1d((1, 1), 0)(x)
        e1 = self.en1(x)

        e2 = self.en2(e1)

        e3 = self.en3(e2)

        e4 = self.en4(e3)

        e5 = self.en5(e4)

        d1 = self.de1(e5)

        cat = torch.cat([d1, e4], 1)

        d2 = self.de2(cat)

        cat = torch.cat([d2, e3[:, :, :-1]], 1)

        d3 = self.de3(cat)

        cat = torch.cat([d3, e2[:, :, :-1]], 1)  # MADE A CHANGE HERE, ADDED -1

        d4 = self.de4(cat)

        cat = torch.cat([d4, e1[:, :, :-1]], 1)  # MADE A CHANGE HERE, ([d4[:,:,:-2],e1],1) this is the original one

        d5 = self.de5(cat)[:, :, :-2]

        d6 = self.de6(d5)[:, :, :-1]

        d7 = self.de7(d6)

        d8 = self.de8(d7)

        d9 = self.de9(d8)

        d10 = self.de10(d9)

        d11 = self.de11(d10)

        return d11

    def model_definition(self):
        self.inter = nn.Sequential(InterAxialBlock(self.in_channels, self.in_channels))

        self.en1 = nn.Sequential(nn.Conv1d(self.in_channels, 32, 3, padding=1),
                                 nn.BatchNorm1d(32),
                                 nn.LeakyReLU(0.2),
                                 nn.Conv1d(32, 32, 5, stride=2, padding=2),
                                 IncBlock(32, 32))

        self.en2 = nn.Sequential(nn.Conv1d(32, 64, 3, padding=1),
                                 nn.BatchNorm1d(64),
                                 nn.LeakyReLU(0.2),
                                 nn.Conv1d(64, 64, 5, stride=2, padding=2),
                                 IncBlock(64, 64))

        self.en3 = nn.Sequential(nn.Conv1d(64, 128, 3, padding=1),
                                 nn.BatchNorm1d(128),
                                 nn.LeakyReLU(0.2),
                                 nn.Conv1d(128, 128, 3, stride=2, padding=1),
                                 IncBlock(128, 128))

        self.en4 = nn.Sequential(nn.Conv1d(128, 256, 3, padding=1),
                                 nn.BatchNorm1d(256),
                                 nn.LeakyReLU(0.2),
                                 nn.Conv1d(256, 256, 5, stride=2, padding=1),
                                 IncBlock(256, 256))

        self.en5 = nn.Sequential(nn.Conv1d(256, 512, 3, padding=1),
                                 nn.BatchNorm1d(512),
                                 nn.LeakyReLU(0.2),
                                 IncBlock(512, 512))

        self.de1 = nn.Sequential(nn.ConvTranspose1d(512, 256, 1),
                                 nn.BatchNorm1d(256),
                                 nn.LeakyReLU(0.2),
                                 IncBlock(256, 256))

        self.de2 = nn.Sequential(nn.Conv1d(512, 256, 3, padding=1),
                                 nn.BatchNorm1d(256),
                                 nn.LeakyReLU(0.2),
                                 nn.ConvTranspose1d(256, 128, 3, stride=2),
                                 IncBlock(128, 128))

        self.de3 = nn.Sequential(nn.Conv1d(256, 128, 3, stride=1, padding=1),
                                 nn.BatchNorm1d(128),
                                 nn.LeakyReLU(0.2),
                                 nn.ConvTranspose1d(128, 64, 3, stride=2),
                                 IncBlock(64, 64))

        self.de4 = nn.Sequential(nn.Conv1d(128, 64, 3, stride=1, padding=1),
                                 nn.BatchNorm1d(64),
                                 nn.LeakyReLU(0.2),
                                 nn.ConvTranspose1d(64, 32, 3, stride=2),
                                 IncBlock(32, 32))

        self.de5 = nn.Sequential(nn.Conv1d(64, 32, 3, stride=1, padding=1),
                                 nn.BatchNorm1d(32),
                                 nn.LeakyReLU(0.2),
                                 nn.ConvTranspose1d(32, 16, 3, stride=2),
                                 IncBlock(16, 16))

        self.de6 = nn.Sequential(nn.ConvTranspose1d(16, 8, 2, stride=2),
                                 nn.BatchNorm1d(8),
                                 nn.LeakyReLU(0.2))

        self.de7 = nn.Sequential(nn.ConvTranspose1d(8, 4, 2, stride=2),
                                 nn.BatchNorm1d(4),
                                 nn.LeakyReLU(0.2))

        self.de8 = nn.Sequential(nn.Conv1d(4, 2, 3, stride=3),
                                 nn.BatchNorm1d(2),
                                 nn.LeakyReLU(0.2))

        self.de9 = nn.Sequential(nn.Conv1d(2, 1, 3, stride=3),
                                 nn.BatchNorm1d(1),
                                 nn.ReLU())

        self.de10 = nn.Sequential(nn.Conv1d(1, 1, 3, stride=3),
                                  nn.BatchNorm1d(1),
                                  nn.ReLU())

        self.de11 = nn.Sequential(nn.Conv1d(1, 1, 8, stride=8),
                                  nn.BatchNorm1d(1),
                                  nn.ReLU())
