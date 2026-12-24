import argparse


def _add_boolean_switch(parser, name, default, help_text):
    """Add explicit --flag and --no-flag forms while preserving old defaults."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=name, action="store_true", help=help_text)
    group.add_argument(
        f"--no-{name}",
        dest=name,
        action="store_false",
        help=f"Disable: {help_text.lower()}",
    )
    parser.set_defaults(**{name: default})


def _build_parser(sweep=False):
    defaults = {
        "dataset": "Flickr" if sweep else "CiteSeer",
        "imb_ratio": 1 if sweep else 100,
        "dim": 128 if sweep else 512,
        "layers": 2 if sweep else 4,
        "tau": 0.1 if sweep else 0.13,
        "thres": 0.8 if sweep else 0.6,
        "lam": 0.5 if sweep else 0.25,
        "lam2": 2.5 if sweep else 2.85,
        "df_1": 0.5 if sweep else 0.4,
        "df_2": 0.2,
        "de_1": 0.5 if sweep else 0.65,
        "de_2": 0.2 if sweep else 0.35,
    }

    parser = argparse.ArgumentParser(
        description="Train ReVar for imbalanced node classification."
    )

    data = parser.add_argument_group("data")
    data.add_argument("--datadir", default="/tmp/data")
    data.add_argument(
        "--dataset",
        default=defaults["dataset"],
        help=("Cora, CiteSeer, PubMed, Computers-semi, Computers-random, or CS-random"),
    )
    data.add_argument("--repetitions", type=int, default=5)
    data.add_argument(
        "--imb_ratio",
        type=float,
        default=defaults["imb_ratio"],
        help="Class imbalance ratio.",
    )

    data.add_argument(
        "--skip-long-tail",
        action="store_true",
        help="Keep the initial Cora, CiteSeer or PubMed class split and all graph edges.",
    )
    data.add_argument(
        "--resample-splits",
        action="store_true",
        help="Use each repetition's seed for Computers and CS splits (default seed 0).",
    )

    encoder = parser.add_argument_group("encoder")
    encoder.add_argument("--dim", type=int, default=defaults["dim"])
    encoder.add_argument("--layers", type=int, default=defaults["layers"])
    encoder.add_argument("--n_head", type=int, default=8, help="Number of GAT heads.")
    encoder.add_argument("--net", default="GCN", help="GCN, GAT, SAGE, SGC, or CHEB")
    encoder.add_argument(
        "--chebgcn_para",
        type=int,
        default=2,
        help="Chebyshev filter size used by ChebConv.",
    )

    optimization = parser.add_argument_group("optimization")
    optimization.add_argument("--epochs", "-e", type=int, default=2000)
    optimization.add_argument("--lr", "-lr", type=float, default=0.005)
    optimization.add_argument("--decay", type=float, default=1e-2)
    optimization.add_argument("--patience", type=int, default=200)

    objective = parser.add_argument_group("objective")
    objective.add_argument("--tau", type=float, default=defaults["tau"])
    objective.add_argument("--thres", type=float, default=defaults["thres"])
    objective.add_argument("--lam", type=float, default=defaults["lam"])
    objective.add_argument("--lam2", type=float, default=defaults["lam2"])

    augmentation = parser.add_argument_group("augmentation")
    augmentation.add_argument("--df_1", type=float, default=defaults["df_1"])
    augmentation.add_argument("--df_2", type=float, default=defaults["df_2"])
    augmentation.add_argument("--de_1", type=float, default=defaults["de_1"])
    augmentation.add_argument("--de_2", type=float, default=defaults["de_2"])

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--device", type=int, default=0, help="CUDA device index.")
    runtime.add_argument("--project", default="rvgnn", help="Logging project name.")
    if sweep:
        runtime.add_argument("--sweep_id", default="")

    _add_boolean_switch(
        parser,
        "supervised",
        True,
        "Use supervised contrastive learning.",
    )
    _add_boolean_switch(
        parser,
        "balancedmask",
        False,
        "Use a class-balanced labeled mask for SNN.",
    )
    _add_boolean_switch(
        parser,
        "classcenter",
        True,
        "Use class centroids as pseudo-label supports.",
    )

    return parser


def parse_args():
    return _build_parser().parse_known_args()[0]


def parse_args_sweep():
    return _build_parser(sweep=True).parse_known_args()[0]
