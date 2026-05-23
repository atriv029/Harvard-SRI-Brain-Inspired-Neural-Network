import torch
import torch.nn as nn
import numpy as np
import pandas as pd

class SimpleSurpriseClassifier(nn.Module):
    def __init__(self, input_size=768):
        super().__init__()

        self.layers = nn.Sequential(
            # First layer: 768 -> 256
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Second layer: 256 -> 128
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Third layer: 128 -> 64
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Output layer: 64 -> 2 (neutral vs surprise)
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.layers(x)

model = SimpleSurpriseClassifier()
print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

