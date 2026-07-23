import copy

import torch
from torch_geometric.transforms import Compose
from torch_geometric.utils.dropout import dropout_adj


class DropFeatures:
    """Drop complete feature dimensions with probability ``p``."""

    def __init__(self, p):
        if not 0 < p < 1:
            raise ValueError(f"Dropout probability must be in (0, 1), got {p}.")
        self.p = p

    def __call__(self, data):
        drop_mask = torch.empty(
            (data.x.size(1),),
            dtype=torch.float32,
            device=data.x.device,
        ).uniform_(0, 1) < self.p
        data.x[:, drop_mask] = 0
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
        edge_attributes = data.edge_attr if "edge_attr" in data else None
        data.edge_index, edge_attributes = dropout_adj(
            data.edge_index,
            edge_attributes,
            p=self.p,
            force_undirected=self.force_undirected,
        )
        if edge_attributes is not None:
            data.edge_attr = edge_attributes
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
