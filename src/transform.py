import copy

import torch
from torch_geometric.transforms import Compose
from torch_geometric.utils import dropout_edge


class DropFeatures:
    """Drop complete feature dimensions with probability ``p``."""

    def __init__(self, p):
        if not 0 < p < 1:
            raise ValueError(f"Dropout probability must be in (0, 1), got {p}.")
        self.p = p

    def __call__(self, data):
        draws = torch.rand(data.x.size(1), dtype=torch.float32, device=data.x.device)
        data.x[:, draws < self.p] = 0
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"


class DropEdges:
    """Drop graph edges with probability ``p``."""

    def __init__(self, p, force_undirected=False):
        if not 0 < p < 1:
            raise ValueError(f"Dropout probability must be in (0, 1), got {p}.")
        self.p = p
        self.force_undirected = force_undirected

    def __call__(self, data):
        data.edge_index, kept = dropout_edge(
            data.edge_index,
            p=self.p,
            force_undirected=self.force_undirected,
        )
        if data.edge_attr is not None:
            data.edge_attr = data.edge_attr[kept]
        return data

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(p={self.p}, "
            f"force_undirected={self.force_undirected})"
        )


def get_graph_drop_transform(drop_edge_p, drop_feat_p):
    """Build a transform that copies a graph before applying augmentation."""
    transforms = [copy.deepcopy]
    if drop_edge_p > 0:
        transforms.append(DropEdges(drop_edge_p))
    if drop_feat_p > 0:
        transforms.append(DropFeatures(drop_feat_p))
    return Compose(transforms)
