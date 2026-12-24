"""Small deterministic graphs exercise the training protocol without downloads."""

import unittest
from unittest.mock import patch

import torch
from torch_geometric.data import Data

from models.trainer import BaseTrainer, METRIC_NAMES, RVGNN_Trainer
from src.argument import _build_parser
from src.utils import set_random_seeds


def graph(classes):
    labels = torch.arange(classes).repeat_interleave(100)
    nodes = torch.arange(labels.numel())
    return Data(
        x=torch.ones(len(nodes), 1),
        y=labels,
        edge_index=torch.stack((nodes, nodes.roll(1))),
        train_mask=nodes % 100 < 20,
        val_mask=(nodes % 100 >= 20) & (nodes % 100 < 50),
        test_mask=nodes % 100 >= 50,
    )


def load_split(dataset, fold, *flags):
    args = _build_parser().parse_args(
        ["--dataset", dataset, "--imb_ratio", "10", *flags]
    )
    set_random_seeds(fold)
    trainer = RVGNN_Trainer(args)
    trainer._init_dataset(fold)
    return trainer.data


@patch("torch.cuda.is_available", return_value=False)
class TrainingTest(unittest.TestCase):
    def test_split_options_are_opt_in(self, _cuda):
        for sweep in (False, True):
            args = _build_parser(sweep).parse_args([])
            self.assertFalse(args.skip_long_tail)
            self.assertFalse(args.resample_splits)

    def test_citation_splits(self, _cuda):
        for name, classes, original, initial in [
            ("Cora", 7, 54, 86),
            ("CiteSeer", 6, 45, 66),
            ("PubMed", 3, 28, 42),
        ]:
            with self.subTest(dataset=name), patch("models.trainer.Planetoid") as load:
                load.side_effect = lambda *a, n=classes, **kw: [graph(n)]
                default = load_split(name, 0)
                first = load_split(name, 0, "--skip-long-tail")
                self.assertEqual(default.train_mask.sum().item(), original)
                self.assertEqual(first.train_mask.sum().item(), initial)
                self.assertTrue(
                    torch.equal(first.edge_index, graph(classes).edge_index)
                )
                self.assertLess(default.num_edges, first.num_edges)
                self.assertFalse((default.train_mask & ~first.train_mask).any())

    def test_split_seeds(self, _cuda):
        for name, loader, classes, count in [
            ("Computers-semi", "Amazon", 10, 110),
            ("Computers-random", "Amazon", 10, 133),
            ("CS-random", "Coauthor", 15, 176),
        ]:
            with self.subTest(dataset=name), patch(f"models.trainer.{loader}") as load:
                load.side_effect = lambda *a, n=classes, **kw: [graph(n)]
                fixed = load_split(name, 0)
                repeated = load_split(name, 1)
                changed = load_split(name, 1, "--resample-splits")
                replay = load_split(name, 1, "--resample-splits")
                for key in ("train_mask", "val_mask", "test_mask"):
                    self.assertTrue(torch.equal(fixed[key], repeated[key]))
                    self.assertTrue(torch.equal(changed[key], replay[key]))
                self.assertFalse(torch.equal(changed.train_mask, fixed.train_mask))
                self.assertEqual(changed.train_mask.sum().item(), count)
                self.assertFalse((changed.train_mask & changed.val_mask).any())
                self.assertFalse((changed.train_mask & changed.test_mask).any())
                self.assertFalse((changed.val_mask & changed.test_mask).any())

    def test_validation_f1_uses_selected_epochs(self, _cuda):
        trainer = BaseTrainer(_build_parser().parse_args(["--repetitions", "2"]))
        for fold in range(2):
            for key in METRIC_NAMES:
                trainer.running_results[key] = [0, 0]
            trainer.running_results["val_acc"] = [60, 80]
            trainer.running_results["val_f1"] = [95, 50 + 2 * fold]
            trainer.running_results["test_f1"] = [99, 70 + 2 * fold]
            trainer.save_results(fold)

        result = trainer.summary()
        self.assertEqual(trainer.epoch_list, [1, 1])
        self.assertEqual(result["validation_f1_mean"], 51)
        self.assertEqual(result["val_f1"], 51)
        self.assertEqual(result["test_f1_mean"], 71)
