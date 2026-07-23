from torch import nn
from torch_geometric.nn import (
    BatchNorm,
    ChebConv,
    GATConv,
    GCNConv,
    SAGEConv,
    SGConv,
    Sequential,
)


class GNN(nn.Module):
    """Configurable GNN encoder used by ReVar."""

    def __init__(self, layer_sizes, batchnorm_momentum=0.99, args=None):
        super().__init__()
        self.input_size = layer_sizes[0]
        self.representation_size = layer_sizes[-1]
        self.model = Sequential(
            "x, edge_index",
            self._build_layers(layer_sizes, batchnorm_momentum, args),
        )

    @staticmethod
    def _build_layers(layer_sizes, batchnorm_momentum, args):
        if args.net == "SGC":
            output_dim = layer_sizes[-1]
            return [
                (
                    SGConv(
                        layer_sizes[0],
                        output_dim,
                        K=len(layer_sizes) - 1,
                        cached=True,
                    ),
                    "x, edge_index -> x",
                ),
                BatchNorm(output_dim, momentum=batchnorm_momentum),
                nn.PReLU(),
            ]

        layers = []
        for input_dim, output_dim in zip(layer_sizes[:-1], layer_sizes[1:]):
            convolution = GNN._make_convolution(
                args,
                input_dim,
                output_dim,
            )
            layers.extend(
                [
                    (convolution, "x, edge_index -> x"),
                    BatchNorm(output_dim, momentum=batchnorm_momentum),
                    nn.PReLU(),
                ]
            )
        return layers

    @staticmethod
    def _make_convolution(args, input_dim, output_dim):
        if args.net == "GCN":
            return GCNConv(input_dim, output_dim)
        if args.net == "GAT":
            if output_dim % args.n_head:
                raise ValueError(
                    f"Output dimension {output_dim} must be divisible by "
                    f"the number of GAT heads ({args.n_head})."
                )
            return GATConv(
                input_dim,
                output_dim // args.n_head,
                heads=args.n_head,
            )
        if args.net == "SAGE":
            return SAGEConv(input_dim, output_dim)
        if args.net == "CHEB":
            return ChebConv(input_dim, output_dim, args.chebgcn_para)
        raise ValueError(f"Unsupported GNN encoder: {args.net}")

    def forward(self, data):
        return self.model(data.x, data.edge_index)

    def reset_parameters(self):
        self.model.reset_parameters()
