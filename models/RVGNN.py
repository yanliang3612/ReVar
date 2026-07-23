import torch
import torch.nn.functional as F
from torch import nn

from src.utils import reset


class RVGNN(nn.Module):
    """ReVar encoder, classifier, and SNN consistency objective."""

    def __init__(
        self,
        encoder,
        classifier,
        unique_labels,
        tau=0.1,
        thres=0.9,
        device=0,
    ):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier
        self.tau = tau
        self.thres = thres
        self.num_unique_labels = len(unique_labels)
        self.device = torch.device(
            f"cuda:{device}" if torch.cuda.is_available() else "cpu"
        )
        self.softmax = nn.Softmax(dim=1)
        self.reset_parameters()

    def forward(self, data):
        return self.encoder(data)

    def snn(self, query, supports, labels):
        query = F.normalize(query, dim=-1)
        supports = F.normalize(supports, dim=-1)
        similarities = query @ supports.T / self.tau
        return self.softmax(similarities) @ labels

    def loss(
        self,
        anchor,
        positive,
        anchor_supports,
        positive_supports,
        support_labels,
        ground_truth,
        train_mask,
    ):
        with torch.no_grad():
            labeled_targets = ground_truth[train_mask].unsqueeze(-1)
            ground_truth_matrix = torch.zeros(
                train_mask.sum().item(),
                self.num_unique_labels,
                device=self.device,
            )
            ground_truth_matrix.scatter_(1, labeled_targets, 1)

        anchor_probabilities = self.snn(
            anchor,
            anchor_supports,
            support_labels,
        )

        with torch.no_grad():
            targets = self.snn(
                positive,
                positive_supports,
                support_labels,
            )
            confidence = targets.max(dim=1).values
            selected_mask = torch.logical_or(confidence > self.thres, train_mask)
            selected_indices = torch.arange(
                len(targets),
                device=targets.device,
            )[selected_mask]

            targets.masked_fill_(targets < 1e-4, 0)
            targets[train_mask] = ground_truth_matrix
            targets = targets[selected_indices]

        anchor_probabilities = anchor_probabilities[selected_indices]
        return torch.mean(
            torch.sum(torch.log(anchor_probabilities ** (-targets)), dim=1)
        )

    def cls(self, data):
        representations = self.encoder(data)
        return self.classifier(representations)

    def reset_parameters(self):
        reset(self.encoder)
        reset(self.classifier)
