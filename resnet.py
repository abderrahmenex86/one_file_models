import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(Block, self).__init__()
        self.container = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        self.shortcut = (
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
                bias=False,
            )
            if stride != 1
            else nn.Identity()
        )

    def forward(self, x):
        out = self.container(x)
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet18(nn.Module):
    def __init__(self, in_channels=3, num_classes=1000):
        super(ResNet18, self).__init__()
        self.conv_0 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn_0 = nn.BatchNorm2d(64)
        self.pool_0 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer_1 = self._make_layer(64, 64, blocks=2, stride=1)
        self.layer_2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer_3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer_4 = self._make_layer(256, 512, blocks=2, stride=2)

        self.pool_1 = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

        self._initialize_weights()

    def forward(self, x):
        x = self.conv_0(x)
        x = F.relu(self.bn_0(x))
        x = self.pool_0(x)

        x = self.layer_1(x)
        x = self.layer_2(x)
        x = self.layer_3(x)
        x = self.layer_4(x)

        x = self.pool_1(x)
        x = x.view(x.size(0), -1)

        x = self.fc(x)

        return x

    def _make_layer(self, in_c, out_c, blocks, stride):
        layers = []

        layers.append(Block(in_c, out_c, stride))

        for _ in range(1, blocks):
            layers.append(Block(out_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
