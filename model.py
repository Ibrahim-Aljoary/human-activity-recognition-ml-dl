"""1D convolutional network for fixed-length phone sensor windows."""
from torch import nn

from har import ACTIVITIES, CHANNELS


class ActivityCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(len(CHANNELS), 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64 * 4, len(ACTIVITIES)),
        )

    def forward(self, windows):
        return self.layers(windows)
