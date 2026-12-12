"""Small shared single-view segmenter. Outputs source, support, payload, center."""

import torch
from torch import nn


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.MaxPool2d(2)
        self.a, self.b, self.c, self.d = (
            block(3, 16),
            block(16, 32),
            block(32, 48),
            block(48, 80),
        )
        self.e, self.f, self.g = block(128, 48), block(80, 32), block(48, 16)
        self.out = nn.Conv2d(16, 4, 1)

    def forward(self, x):
        def join(s, y):
            return torch.cat((s, nn.functional.interpolate(y, scale_factor=2)), dim=1)

        a = self.a(x)
        b = self.b(self.down(a))
        c = self.c(self.down(b))
        d = self.d(self.down(c))
        e = self.e(join(c, d))
        f = self.f(join(b, e))
        return self.out(self.g(join(a, f)))
