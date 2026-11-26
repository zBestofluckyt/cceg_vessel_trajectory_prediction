"""The three motion backbones used in the Track A experiments."""

import torch
from torch import nn

from .itransformer import ITransformerTrajectory
from .tcn import TCNModel

BACKBONES = ("lstm", "tcn", "itransformer")


class LSTMDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(2, 256, 2, batch_first=True, dropout=0.1)
        self.proj = nn.Linear(256, 2)


class LSTM2L(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(6, 256, 2, batch_first=True, dropout=0.1)
        self.decoder = LSTMDecoder()

    def rollout(self, history):
        _, state = self.encoder(history)
        position = history[:, -1:, :2]
        positions, features = [], []
        for _ in range(30):
            hidden, state = self.decoder.rnn(position, state)
            position = self.decoder.proj(hidden)
            positions.append(position)
            features.append(hidden)
        return torch.cat(positions, dim=1), torch.cat(features, dim=1)

    def forward(self, history):
        return self.rollout(history)[0]


def build_backbone(name):
    if name == "lstm":
        return LSTM2L()
    if name == "tcn":
        return TCNModel()
    if name == "itransformer":
        return ITransformerTrajectory()
    raise ValueError(f"Unknown backbone: {name}")
