"""A small feed-forward network for activity classification.

    MLP:       1200 -> Linear -> ReLU -> Dropout -> Linear -> ReLU -> Dropout -> Linear -> 4 logits
               (hidden=[64, 64])
    Baseline:  1200 -> Linear -> 4 logits
               (hidden=[]: no hidden layers, which is exactly logistic regression)

Each Linear layer computes W x + b. ReLU, max(0, z), is the nonlinearity (tanh or sigmoid
can be chosen instead in the app's Train tab); without one,
stacked Linear layers would collapse into one Linear layer, i.e. the baseline.
Dropout randomly zeroes 20% of hidden units during training to reduce overfitting
(it is switched off by model.eval()). The output is 4 logits, one per activity;
softmax turns them into probabilities. There is no softmax inside the model because
CrossEntropyLoss applies it itself.
"""

import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


class ActivityNet(nn.Module):
    def __init__(self, n_inputs=1200, n_classes=4, hidden=(64, 64), dropout=0.2, activation="relu"):
        super().__init__()
        layers, width = [], n_inputs
        for size in hidden:
            layers += [nn.Linear(width, size), ACTIVATIONS[activation](), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def load_model(path):
    """Load a checkpoint saved by train.py. Returns (model in eval mode, checkpoint dict)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    model = ActivityNet(cfg["n_inputs"], cfg["n_classes"], tuple(cfg["hidden"]), cfg["dropout"],
                        cfg.get("activation", "relu"))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


class TemporalConvNet(nn.Module):
    """HW4: a 1D CNN over time with dilated convolutions and residual connections (a TCN).

    Input: the same flattened window as the MLP, [x0, y0, z0, x1, ...] (1,200 values). It is
    reshaped to 3 channels (x, y, z) x 400 time steps.

    Each block: Conv1d (kernel 7, dilation d) -> ReLU -> dropout, then the block's input is
    added back (a residual connection, as in ResNet). A dilated filter looks at samples d apart,
    so with dilations 1, 2, 4, 8 the model sees 1 + 6 x (1+2+4+8) = 91 samples (0.91 s, about one
    stride) while every block has the same number of weights. With dilations 1, 1, 1, 1 it is a
    plain 1D CNN that sees 25 samples (0.25 s, half a step).

    After the blocks, the average over time gives one value per channel, then a Linear layer
    gives the 4 activity scores.
    """

    def __init__(self, dilations=(1, 2, 4, 8), channels=32, kernel=7, dropout=0.2, n_classes=4, in_channels=3):
        super().__init__()
        self.dilations = list(dilations)
        self.in_channels = in_channels                          # 3 (x, y, z) or 1 (magnitude)
        self.first = nn.Conv1d(in_channels, channels, kernel_size=1)     # x, y, z -> channels, mixes the axes
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(channels, channels, kernel, dilation=d, padding=d * (kernel - 1) // 2),
                          nn.ReLU(), nn.Dropout(dropout))
            for d in dilations)
        self.out = nn.Linear(channels, n_classes)
        self.receptive_field = 1 + (kernel - 1) * sum(dilations)   # in samples (100 per second)

    def forward(self, x):
        x = x.view(len(x), -1, self.in_channels).transpose(1, 2)    # (n, 1200) -> (n, 3 axes, 400 time steps)
        x = self.first(x)
        for block in self.blocks:
            x = x + block(x)                          # residual connection
        return self.out(x.mean(dim=2))                # average over time -> 4 scores
