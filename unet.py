import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        out = self.block(x)
        return out


class Down(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.down(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )

    def forward(self, x):
        return self.up(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=21):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.contract_1 = ConvBlock(in_channels, 64)
        self.down_1 = Down()
        self.contract_2 = ConvBlock(64, 128)
        self.down_2 = Down()
        self.contract_3 = ConvBlock(128, 256)
        self.down_3 = Down()
        self.contract_4 = ConvBlock(256, 512)
        self.down_4 = Down()
        self.contract_5 = ConvBlock(512, 1024)
        self.up_4 = Up(1024, 512)
        self.expand_4 = ConvBlock(1024, 512)
        self.up_3 = Up(512, 256)
        self.expand_3 = ConvBlock(512, 256)
        self.up_2 = Up(256, 128)
        self.expand_2 = ConvBlock(256, 128)
        self.up_1 = Up(128, 64)
        self.expand_1 = ConvBlock(128, 64)
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        c_1 = self.contract_1(x)
        d_1 = self.down_1(c_1)

        c_2 = self.contract_2(d_1)
        d_2 = self.down_2(c_2)

        c_3 = self.contract_3(d_2)
        d_3 = self.down_3(c_3)

        c_4 = self.contract_4(d_3)
        d_4 = self.down_4(c_4)

        c_5 = self.contract_5(d_4)

        u_4 = self.up_4(c_5)
        e_4 = self.expand_4(torch.cat([u_4, c_4], dim=1))

        u_3 = self.up_3(e_4)
        e_3 = self.expand_3(torch.cat([u_3, c_3], dim=1))

        u_2 = self.up_2(e_3)
        e_2 = self.expand_2(torch.cat([u_2, c_2], dim=1))

        u_1 = self.up_1(e_2)
        e_1 = self.expand_1(torch.cat([u_1, c_1], dim=1))

        out = self.final_conv(e_1)
        return out
