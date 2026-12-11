"""MLP denoiser used by notebooks/04_diffusion_modeling.ipynb.

This module is the noise predictor, not a full diffusion training loop.
The notebook owns the noise schedule and the sampling steps.
"""

import torch
import torch.nn as nn


class Simple1DDiffusionModel(nn.Module):
    def __init__(self, seq_len):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, seq_len),
        )

    def forward(self, x):
        return self.net(x)
