from typing import Tuple

import numpy as np
import torch
from torch import Tensor
from torch_geometric.datasets import (
    Planetoid as Planetoid,
)  # Preserve src.data.Planetoid.


def data_mask(data, *, seed=0):
    """Create the semi-supervised Amazon split used by the experiments."""
    torch.manual_seed(seed)
    train_per_class = {
        1: 20,
        10: 20,
        20: 20,
        50: 50,
        100: 100,
    }.get(int(data.imb_ratio))
    if train_per_class is None:
        raise ValueError(f"Unsupported imbalance ratio: {data.imb_ratio}")

    return gen_masks(data.y, train_per_class, 30, 1)


def data_mask_computersrandom(data, *, seed=0):
    torch.manual_seed(seed)
    return gen_masks_computersrandom(data.y, 20, 30, 1)


def data_mask_csrandom(data, *, seed=0):
    torch.manual_seed(seed)
    return gen_masks_csrandom(data.y, 20, 30, 1)


def _gen_masks_with_class_counts(
    labels: Tensor,
    train_counts,
    val_per_class: int,
    num_splits: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    num_classes = int(labels.max()) + 1
    train_mask = torch.zeros(
        labels.size(0),
        num_splits,
        dtype=torch.bool,
    )
    val_mask = torch.zeros_like(train_mask)

    for class_index in range(num_classes):
        class_indices = (labels == class_index).nonzero(as_tuple=False).view(-1)
        permutations = torch.stack(
            [torch.randperm(class_indices.size(0)) for _ in range(num_splits)],
            dim=1,
        )
        class_indices = class_indices[permutations]

        class_train_count = (
            train_counts[class_index]
            if isinstance(train_counts, (list, tuple))
            else train_counts
        )
        train_indices = class_indices[:class_train_count]
        train_mask.scatter_(0, train_indices, True)

        val_indices = class_indices[
            class_train_count : class_train_count + val_per_class
        ]
        val_mask.scatter_(0, val_indices, True)

    test_mask = ~(train_mask | val_mask)
    return train_mask, val_mask, test_mask


def gen_masks_computersrandom(
    labels: Tensor,
    train_per_class: int = 20,
    val_per_class: int = 30,
    num_splits: int = 20,
) -> Tuple[Tensor, Tensor, Tensor]:
    del train_per_class
    train_counts = [4, 21, 14, 5, 51, 3, 4, 8, 21, 2]
    return _gen_masks_with_class_counts(
        labels,
        train_counts,
        val_per_class,
        num_splits,
    )


def gen_masks_csrandom(
    labels: Tensor,
    train_per_class: int = 20,
    val_per_class: int = 30,
    num_splits: int = 20,
) -> Tuple[Tensor, Tensor, Tensor]:
    del train_per_class
    train_counts = [7, 4, 20, 4, 13, 21, 3, 9, 7, 1, 14, 20, 4, 41, 8]
    return _gen_masks_with_class_counts(
        labels,
        train_counts,
        val_per_class,
        num_splits,
    )


def gen_masks(
    labels: Tensor,
    train_per_class: int = 20,
    val_per_class: int = 30,
    num_splits: int = 20,
) -> Tuple[Tensor, Tensor, Tensor]:
    return _gen_masks_with_class_counts(
        labels,
        train_per_class,
        val_per_class,
        num_splits,
    )


def make_longtailed_data_remove(
    edge_index,
    labels,
    class_counts,
    num_classes,
    ratio,
    train_mask,
):
    """Construct the long-tailed training graph by removing low-degree nodes."""
    counts = torch.as_tensor(class_counts, device=labels.device)
    sorted_counts, order = counts.sort(descending=True)
    target_counts = counts.tolist()
    decay = np.power(1 / ratio, 1 / (num_classes - 1))
    largest = sorted_counts[0].item()
    class_indices = get_idx_info(labels, num_classes, train_mask)
    rounds = 10
    node_mask = torch.ones_like(train_mask)
    row, col = edge_index

    for rank, class_index in enumerate(order.tolist()):
        target = int(largest * np.power(decay, rank))
        if target < 1:
            raise ValueError("Imbalance ratio leaves a class without samples.")

        count = target_counts[class_index]
        if count <= target:
            continue
        target_counts[class_index] = target

        # Recompute degrees after each round. The removal quota is cumulative.
        indices = class_indices[class_index]
        for step in range(1, rounds + 1):
            quota = step * (count - target) // rounds
            if not quota:
                continue
            edge_mask = node_mask[row] & node_mask[col]
            degree = torch.bincount(col[edge_mask], minlength=labels.size(0))
            lowest = degree[indices].topk(quota, largest=False).indices
            node_mask[indices] = True
            node_mask[indices[lowest]] = False

    edge_mask = node_mask[row] & node_mask[col]
    train_mask = node_mask & train_mask
    index_info = get_idx_info(labels, num_classes, train_mask)
    return target_counts, train_mask, index_info, node_mask, edge_mask


def more_information(data):
    num_classes = data.y.max().item() + 1
    training_labels = data.y[data.train_mask]
    class_counts = [
        int((training_labels == class_index).sum().item())
        for class_index in range(num_classes)
    ]
    return class_counts, num_classes


def get_idx_info(labels, num_classes, train_mask):
    node_indices = torch.arange(len(labels), device=labels.device)
    return [
        node_indices[(labels == class_index) & train_mask]
        for class_index in range(num_classes)
    ]
