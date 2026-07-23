import os.path as osp
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import InMemoryDataset, download_url
from torch_geometric.io import read_planetoid_data
from torch_scatter import scatter_add


class Planetoid(InMemoryDataset):
    """Local copy of the PyG Planetoid loader used by the original code."""

    url = "https://github.com/kimiyoung/planetoid/raw/master/data"
    geom_gcn_url = (
        "https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master"
    )

    def __init__(
        self,
        root: str,
        name: str,
        split: str = "public",
        num_train_per_class: int = 20,
        num_val: int = 500,
        num_test: int = 1000,
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
    ):
        self.name = name
        self.split = split.lower()
        if self.split not in {"public", "full", "geom-gcn", "random"}:
            raise ValueError(f"Unsupported Planetoid split: {split}")

        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

        if self.split == "full":
            self._use_full_split()
        elif self.split == "random":
            self._use_random_split(
                num_train_per_class,
                num_val,
                num_test,
            )

    def _use_full_split(self):
        data = self.get(0)
        data.train_mask.fill_(True)
        data.train_mask[data.val_mask | data.test_mask] = False
        self.data, self.slices = self.collate([data])

    def _use_random_split(self, train_per_class, num_val, num_test):
        data = self.get(0)
        data.train_mask.fill_(False)

        for class_index in range(self.num_classes):
            indices = (data.y == class_index).nonzero(as_tuple=False).view(-1)
            indices = indices[
                torch.randperm(indices.size(0))[:train_per_class]
            ]
            data.train_mask[indices] = True

        remaining = (~data.train_mask).nonzero(as_tuple=False).view(-1)
        remaining = remaining[torch.randperm(remaining.size(0))]

        data.val_mask.fill_(False)
        data.val_mask[remaining[:num_val]] = True
        data.test_mask.fill_(False)
        data.test_mask[remaining[num_val : num_val + num_test]] = True
        self.data, self.slices = self.collate([data])

    @property
    def raw_dir(self) -> str:
        if self.split == "geom-gcn":
            return osp.join(self.root, self.name, "geom-gcn", "raw")
        return osp.join(self.root, self.name, "raw")

    @property
    def processed_dir(self) -> str:
        if self.split == "geom-gcn":
            return osp.join(self.root, self.name, "geom-gcn", "processed")
        return osp.join(self.root, self.name, "processed")

    @property
    def raw_file_names(self) -> List[str]:
        names = ["x", "tx", "allx", "y", "ty", "ally", "graph", "test.index"]
        return [f"ind.{self.name.lower()}.{name}" for name in names]

    @property
    def processed_file_names(self) -> str:
        return "data.pt"

    def download(self):
        for name in self.raw_file_names:
            download_url(f"{self.url}/{name}", self.raw_dir)

        if self.split == "geom-gcn":
            for split_index in range(10):
                base_url = (
                    f"{self.geom_gcn_url}/splits/{self.name.lower()}"
                )
                download_url(
                    f"{base_url}_split_0.6_0.2_{split_index}.npz",
                    self.raw_dir,
                )

    def process(self):
        data = read_planetoid_data(self.raw_dir, self.name)

        if self.split == "geom-gcn":
            train_masks, val_masks, test_masks = [], [], []
            for split_index in range(10):
                filename = (
                    f"{self.name.lower()}_split_0.6_0.2_{split_index}.npz"
                )
                split = np.load(osp.join(self.raw_dir, filename))
                train_masks.append(torch.from_numpy(split["train_mask"]))
                val_masks.append(torch.from_numpy(split["val_mask"]))
                test_masks.append(torch.from_numpy(split["test_mask"]))

            data.train_mask = torch.stack(train_masks, dim=1)
            data.val_mask = torch.stack(val_masks, dim=1)
            data.test_mask = torch.stack(test_masks, dim=1)

        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])

    def __repr__(self) -> str:
        return f"{self.name}()"


def data_mask(data):
    """Create the semi-supervised Amazon split used by the experiments."""
    torch.manual_seed(0)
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


def data_mask_computersrandom(data):
    torch.manual_seed(0)
    return gen_masks_computersrandom(data.y, 20, 30, 1)


def data_mask_csrandom(data):
    torch.manual_seed(0)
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
            [
                torch.randperm(class_indices.size(0))
                for _ in range(num_splits)
            ],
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
    count_tensor = torch.as_tensor(class_counts, device=labels.device)
    sorted_counts, sorted_classes = torch.sort(count_tensor, descending=True)

    inverse_order = torch.empty_like(sorted_classes)
    inverse_order[sorted_classes] = torch.arange(
        num_classes,
        device=sorted_classes.device,
    )

    decay = np.power(1 / ratio, 1 / (num_classes - 1))
    sorted_target_counts = []
    sorted_rounds = []
    for rank in range(num_classes):
        target_count = int(sorted_counts[0].item() * np.power(decay, rank))
        if target_count < 1:
            raise ValueError("Imbalance ratio leaves a class without samples.")
        sorted_target_counts.append(
            min(target_count, int(sorted_counts[rank].item()))
        )
        sorted_rounds.append(1 if rank == 0 else 10)

    target_counts = [
        sorted_target_counts[inverse_order[index].item()]
        for index in range(num_classes)
    ]
    removal_rounds = [
        sorted_rounds[inverse_order[index].item()]
        for index in range(num_classes)
    ]
    remove_counts = [
        int(count_tensor[index].item()) - target_counts[index]
        for index in range(num_classes)
    ]

    removed_indices = [[] for _ in range(num_classes)]
    node_indices = torch.arange(len(train_mask), device=labels.device)
    original_mask = train_mask.clone()
    class_indices = [
        node_indices[(labels == class_index) & original_mask]
        for class_index in range(num_classes)
    ]

    for class_index in sorted_classes.tolist():
        for round_index in range(1, removal_rounds[class_index] + 1):
            node_mask = labels.new_ones(labels.size(), dtype=torch.bool)
            node_mask[sum(removed_indices, [])] = False

            row, col = edge_index
            edge_mask = node_mask[row] & node_mask[col]
            degree = scatter_add(
                torch.ones_like(col[edge_mask]),
                col[edge_mask],
                dim_size=labels.size(0),
            )
            class_degree = degree[class_indices[class_index]]

            remove_count = (
                round_index * remove_counts[class_index]
            ) // removal_rounds[class_index]
            _, local_remove_indices = torch.topk(
                class_degree,
                remove_count,
                largest=False,
            )
            removed = class_indices[class_index][local_remove_indices]
            removed_indices[class_index] = removed.tolist()

    node_mask = labels.new_ones(labels.size(), dtype=torch.bool)
    node_mask[sum(removed_indices, [])] = False

    row, col = edge_index
    edge_mask = node_mask[row] & node_mask[col]
    train_mask = node_mask & train_mask
    index_info = [
        node_indices[(labels == class_index) & train_mask]
        for class_index in range(num_classes)
    ]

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
