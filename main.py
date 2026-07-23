from pathlib import Path

import torch

from models import RVGNN_Trainer
from src.argument import parse_args
from src.utils import config2string, set_random_seeds


USE_WANDB = False


def log_summary(args, train_summary):
    """Print the result and append it to the project log."""
    summary_log = train_summary["log_txt"]
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    with (log_dir / args.project).open("a", encoding="utf-8") as log_file:
        print(f"\n[Config] {config2string(args)}\n", file=log_file)
        print(summary_log, file=log_file)

    print(summary_log)


def main():
    args = parse_args()
    set_random_seeds(0)
    torch.set_num_threads(2)

    trainer = RVGNN_Trainer(args)
    train_summary = trainer.train()

    if USE_WANDB:
        import wandb

        wandb.init(
            project=args.project,
            settings=wandb.Settings(start_method="fork"),
            config=args,
        )
        wandb.log(train_summary)
    else:
        log_summary(args, train_summary)


if __name__ == "__main__":
    main()
