import torch
import wandb

from models import RVGNN_Trainer
from src.argument import parse_args_sweep
from src.utils import set_random_seeds


def run_sweep(default_config):
    def train():
        with wandb.init(
            project="Imbalance",
            settings=wandb.Settings(start_method="fork"),
        ) as run:
            run.config.setdefaults(default_config)
            set_random_seeds(0)
            torch.set_num_threads(2)

            trainer = RVGNN_Trainer(run.config)
            wandb.log(trainer.train())

    wandb.agent(sweep_id=default_config.sweep_id, function=train)


def main():
    default_config = parse_args_sweep()

    if default_config.sweep_id:
        run_sweep(default_config)
        return

    set_random_seeds(0)
    torch.set_num_threads(2)
    with wandb.init(project="Imbalance", config=default_config):
        trainer = RVGNN_Trainer(default_config)
        wandb.log(trainer.train())


if __name__ == "__main__":
    main()
