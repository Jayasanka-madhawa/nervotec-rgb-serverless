import torch
import torch.nn as nn


class IncBlock(nn.Module):
    def __init__(self, in_channels, out_channels, size=15, stride=1, padding=7):
        super(IncBlock, self).__init__()

        self.conv1x1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels // 4, kernel_size=size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_channels // 4))

        self.conv2 = nn.Sequential(nn.Conv1d(in_channels, out_channels // 4, kernel_size=1, bias=False),
                                   nn.BatchNorm1d(out_channels // 4),
                                   nn.LeakyReLU(0.2),
                                   nn.Conv1d(out_channels // 4, out_channels // 4, kernel_size=size + 2, stride=stride,
                                             padding=padding + 1),
                                   nn.BatchNorm1d(out_channels // 4))

        self.conv3 = nn.Sequential(nn.Conv1d(in_channels, out_channels // 4, kernel_size=1, bias=False),
                                   nn.BatchNorm1d(out_channels // 4),
                                   nn.LeakyReLU(0.2),
                                   nn.Conv1d(out_channels // 4, out_channels // 4, kernel_size=size + 4, stride=stride,
                                             padding=padding + 2),
                                   nn.BatchNorm1d(out_channels // 4))

        self.conv4 = nn.Sequential(nn.Conv1d(in_channels, out_channels // 4, kernel_size=1, bias=False),
                                   nn.BatchNorm1d(out_channels // 4),
                                   nn.LeakyReLU(0.2),
                                   nn.Conv1d(out_channels // 4, out_channels // 4, kernel_size=size + 6, stride=stride,
                                             padding=padding + 3),
                                   nn.BatchNorm1d(out_channels // 4))
        self.relu = nn.ReLU()

    def forward(self, x):
        res = self.conv1x1(x)
        c1 = self.conv1(x)
        c2 = self.conv2(x)
        c3 = self.conv3(x)
        c4 = self.conv4(x)
        concat = torch.cat((c1, c2, c3, c4), dim=1)
        concat += res

        return self.relu(concat)


class InterAxialBlock(nn.Module):
    # 3
    def __init__(self, in_channels=1, out_channels=1):
        super(InterAxialBlock, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, 8, 3)
        self.bn1 = nn.BatchNorm1d(8)

        self.conv2 = nn.Conv1d(8, 16, 3)
        self.bn2 = nn.BatchNorm1d(16)

        self.conv3 = nn.Conv2d(1, 1, (3, 3), 2)
        self.bn3 = nn.BatchNorm2d(1)

        self.conv4 = nn.Conv2d(1, 1, (3, 15), padding=(0, 7))
        self.bn4 = nn.BatchNorm2d(1)

        self.conv5 = nn.Conv1d(1, out_channels, 3, padding=1)
        self.bn5 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.LeakyReLU(0.2)

        self.mp1 = nn.MaxPool1d(2)
        self.mp2 = nn.MaxPool2d((2, 2))

    def forward(self, x):
        
        x = self.relu1(self.bn1(self.conv1(x)))

        x = self.relu1(self.bn2(self.conv2(x)))
        # 3d -> 4d
        x = x.view(x.shape[0], 1, x.shape[1], x.shape[2])

        x = self.relu1(self.bn3(self.conv3(x)))

        x = self.mp2(x)

        x = self.relu1(self.bn4(self.conv4(x)))

        x = torch.squeeze(x, dim=1)
        x = self.relu1(self.bn5(self.conv5(x)))

        return x


class Unet(nn.Module):
    def __init__(self):
        super(Unet, self).__init__()
        self.model_definition()

    def forward(self, x):
        out = self.model(x)
        return out

    def model_definition(self):
        raise NotImplementedError("model definition should implement in a child model!")