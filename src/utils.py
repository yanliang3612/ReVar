import random

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score


def set_random_seeds(seed=0):
    """Seed Python, NumPy, and PyTorch for deterministic repetitions."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def reset(value):
    """Recursively reset a module or a container of modules."""
    if hasattr(value, "reset_parameters"):
        value.reset_parameters()
        return

    if hasattr(value, "children"):
        for child in value.children():
            reset(child)


def config2string(args):
    """Serialize enabled arguments into the compact legacy log format."""
    fields = [
        f"{name}_{value}"
        for name, value in vars(args).items()
        if value is not False
    ]
    return "_".join(fields)


def _metrics_for_split(predictions, labels):
    prediction_array = predictions.detach().cpu().numpy()
    label_array = labels.detach().cpu().numpy()

    accuracy = (predictions == labels).float().mean().item() * 100
    balanced_accuracy = (
        balanced_accuracy_score(label_array, prediction_array) * 100
    )
    macro_f1 = f1_score(
        label_array,
        prediction_array,
        average="macro",
    ) * 100
    return accuracy, balanced_accuracy, macro_f1


def compute_accuracy(
    predictions,
    labels,
    train_mask,
    val_mask,
    test_mask,
):
    """Return accuracy, balanced accuracy, and macro-F1 for all splits."""
    split_metrics = [
        _metrics_for_split(predictions[mask], labels[mask])
        for mask in (train_mask, val_mask, test_mask)
    ]

    accuracies = tuple(metrics[0] for metrics in split_metrics)
    balanced_accuracies = tuple(metrics[1] for metrics in split_metrics)
    macro_f1_scores = tuple(metrics[2] for metrics in split_metrics)
    return accuracies + balanced_accuracies + macro_f1_scores
