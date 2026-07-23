from collections import defaultdict

import numpy as np
import torch


def make_label_dict(targets, mask):
    """Map each class label to its labeled node indices."""
    label_dict = defaultdict(list)
    for index in mask.nonzero(as_tuple=False).view(-1).tolist():
        label_dict[str(targets[index].item())].append(index)
    return label_dict


def make_labels_matrix(batch_size, num_classes, device):
    """Create balanced one-hot labels ordered by class."""
    return torch.eye(num_classes, device=device).repeat_interleave(
        batch_size,
        dim=0,
    )


class Sampler:
    """Sample the same number of labeled support nodes from every class."""

    def __init__(self, args, data, labels, mask):
        del data
        self.num_classes = len(torch.unique(labels))
        self.device = torch.device(
            f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
        )
        self.label_dict = make_label_dict(labels, mask)
        self.batch_size = min(map(len, self.label_dict.values()))
        self.label_matrix = make_labels_matrix(
            self.batch_size,
            self.num_classes,
            self.device,
        )

    def sample(self):
        samples = [
            np.random.choice(
                self.label_dict[str(class_index)],
                self.batch_size,
                replace=False,
            )
            for class_index in range(self.num_classes)
        ]
        support_indices = np.concatenate(samples)
        return self.label_matrix, support_indices, self.batch_size
