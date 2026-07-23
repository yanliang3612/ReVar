import torch
from torch import nn


class Classifier(nn.Module):
    """Linear node classifier."""

    def __init__(self, hidden_size, num_classes):
        super().__init__()
        self.linear = nn.Linear(hidden_size, num_classes)
        self.reset_parameters()

    def forward(self, representations):
        logits = self.linear(representations)
        predictions = torch.argmax(logits, dim=1)
        return logits, predictions

    def reset_parameters(self):
        self.linear.reset_parameters()
