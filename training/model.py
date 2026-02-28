import torch.nn as nn
import torch

def conv_block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):

    def __init__(self, in_ch):
        super().__init__()

        self.c1 = conv_block(in_ch, 64)
        self.p1 = nn.MaxPool2d(2)

        self.c2 = conv_block(64, 128)
        self.p2 = nn.MaxPool2d(2)

        self.c3 = conv_block(128, 256)
        self.p3 = nn.MaxPool2d(2)

        self.c4 = conv_block(256, 512)

    def forward(self, x):

        x1 = self.c1(x)
        x2 = self.c2(self.p1(x1))
        x3 = self.c3(self.p2(x2))
        x4 = self.c4(self.p3(x3))

        return x1, x2, x3, x4


class SiameseUNet(nn.Module):

    def __init__(self, in_ch=3, num_classes=3):
        super().__init__()

        self.encoder = Encoder(in_ch)

        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.c5 = conv_block(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.c6 = conv_block(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.c7 = conv_block(128, 64)

        self.out = nn.Conv2d(64, num_classes, 1)

    def forward(self, t1, t2):

        e1a,e2a,e3a,e4a = self.encoder(t1)
        e1b,e2b,e3b,e4b = self.encoder(t2)

        d4 = torch.abs(e4a - e4b)
        d3 = torch.abs(e3a - e3b)
        d2 = torch.abs(e2a - e2b)
        d1 = torch.abs(e1a - e1b)

        x = self.up1(d4)
        x = self.c5(torch.cat([x, d3], dim=1))

        x = self.up2(x)
        x = self.c6(torch.cat([x, d2], dim=1))

        x = self.up3(x)
        x = self.c7(torch.cat([x, d1], dim=1))

        return self.out(x)