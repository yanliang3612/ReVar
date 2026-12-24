import os.path as osp
import statistics

import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch.optim import Adam
from torch_geometric.datasets import Amazon, Coauthor

from layers import Classifier, GNN
from src.classcenter import classcenter
from src.data import (
    Planetoid,
    data_mask,
    data_mask_computersrandom,
    data_mask_csrandom,
    get_idx_info,
    make_longtailed_data_remove,
    more_information,
)
from src.imbalance import Imbalance, Imbalance_
from src.sampling import Sampler
from src.supconloss import supconloss2
from src.transform import get_graph_drop_transform
from src.utils import compute_accuracy, set_random_seeds

from .RVGNN import RVGNN


METRIC_NAMES = (
    "train_acc",
    "val_acc",
    "test_acc",
    "train_bacc",
    "val_bacc",
    "test_bacc",
    "train_f1",
    "val_f1",
    "test_f1",
)
PLANETOID_DATASETS = {"Cora", "CiteSeer", "PubMed"}
LOG_INTERVAL = 50


class BaseTrainer:
    """Shared experiment bookkeeping and evaluation logic."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(
            f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

        self.path = osp.join(args.datadir, args.dataset)
        self.hidden_layers = [args.dim] * args.layers

        self.epoch_list = []
        self.results = {name: [] for name in METRIC_NAMES}
        self._reset_epoch_tracking()

    def _reset_epoch_tracking(self):
        self.best_val = 0.0
        self.epochs_without_improvement = 0
        self.running_results = {name: [] for name in METRIC_NAMES}

    def evaluate(self, data, status, epoch=-1):
        self.model.eval()
        with torch.no_grad():
            _, predictions = self.model.cls(data)

        scores = compute_accuracy(
            predictions,
            data.y,
            self.train_mask,
            self.val_mask,
            self.test_mask,
        )
        metrics = dict(zip(METRIC_NAMES, scores))
        for name, value in metrics.items():
            self.running_results[name].append(float(value))

        if metrics["val_acc"] > self.best_val:
            self.best_val = metrics["val_acc"]
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        if epoch % LOG_INTERVAL:
            return

        status += (
            "| train_acc: {train_acc:.2f} | valid_acc: {val_acc:.2f} "
            "| test_acc: {test_acc:.2f} "
            "| train_bacc: {train_bacc:.2f} | valid_bacc: {val_bacc:.2f} "
            "| test_bacc: {test_bacc:.2f} "
            "| train_f1: {train_f1:.2f} | valid_f1: {val_f1:.2f} "
            "| test_f1: {test_f1:.2f}"
        ).format(**metrics)
        print(status)

    def save_results(self, fold):
        accuracies = self.running_results["val_acc"]
        selected_epoch = accuracies.index(max(accuracies))
        self.epoch_list.append(selected_epoch)

        for name, values in self.running_results.items():
            self.results[name].append(values[selected_epoch])

        if fold + 1 < self.args.repetitions:
            self._reset_epoch_tracking()

    def _mean(self, metric_name):
        return statistics.mean(self.results[metric_name])

    def _standard_error(self, metric_name):
        values = self.results[metric_name]
        if len(values) == 1:
            return 0.0
        return statistics.stdev(values) / (len(values) ** 0.5)

    def summary(self):
        train_acc = self._mean("train_acc")
        val_acc = self._mean("val_acc")
        test_acc = self._mean("test_acc")
        val_f1 = self._mean("val_f1")
        test_f1 = self._mean("test_f1")
        test_bacc = self._mean("test_bacc")

        acc_error = self._standard_error("test_acc")
        bacc_error = self._standard_error("test_bacc")
        f1_error = self._standard_error("test_f1")

        log = (
            f"** | test acc: {test_acc:.2f} +- {acc_error:.2f} "
            f"| test bacc: {test_bacc:.2f} +- {bacc_error:.2f} "
            f"| test f1: {test_f1:.2f} +- {f1_error:.2f} "
            f"| val acc: {val_acc:.2f} | val f1: {val_f1:.2f} "
            f"| train acc: {train_acc:.2f} | **\n"
        )
        return {
            "test_acc_mean": test_acc,
            "test_acc_std": acc_error,
            "test_bacc_mean": test_bacc,
            "test_bacc_std": bacc_error,
            "test_f1_mean": test_f1,
            "test_f1_std": f1_error,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "validation_f1_mean": val_f1,
            "train_acc": train_acc,
            "log_txt": log,
        }


class RVGNN_Trainer(BaseTrainer):
    """Train and evaluate ReVar over repeated data splits."""

    def __init__(self, args):
        super().__init__(args)
        self.transform1 = get_graph_drop_transform(
            drop_edge_p=args.de_1,
            drop_feat_p=args.df_1,
        )
        self.transform2 = get_graph_drop_transform(
            drop_edge_p=args.de_2,
            drop_feat_p=args.df_2,
        )

    def _init_model(self):
        self.unique_labels = self.labels.unique()
        self.num_classes = len(self.unique_labels)
        self.encoder = GNN([self.data.x.size(1)] + self.hidden_layers, args=self.args)
        self.classifier = Classifier(self.hidden_layers[-1], self.num_classes)
        self.model = RVGNN(
            self.encoder,
            self.classifier,
            self.unique_labels,
            self.args.tau,
            self.args.thres,
            device=self.args.device,
        ).to(self.device)
        self.optimizer = Adam(
            self.model.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.decay,
        )

    @staticmethod
    def _apply_split(data, split_fn, seed):
        masks = split_fn(data, seed=seed)
        data.train_mask, data.val_mask, data.test_mask = (
            mask.squeeze(1) for mask in masks
        )

    def _load_planetoid(self):
        data = Planetoid(
            self.path,
            self.args.dataset,
            transform=T.NormalizeFeatures(),
            split="public",
        )[0]
        data.imb_ratio = self.args.imb_ratio

        imbalance_handler = Imbalance_(
            self.args.dataset,
            data,
            self.args.imb_ratio,
        )
        data.train_mask = imbalance_handler.split_semi_dataset()

        class_counts, num_classes = more_information(data)
        if getattr(self.args, "skip_long_tail", False):
            self.class_num_list = class_counts
            self.idx_info = get_idx_info(data.y, num_classes, data.train_mask)
            self.train_node_mask = torch.ones_like(data.train_mask)
            return data

        (
            self.class_num_list,
            data.train_mask,
            self.idx_info,
            self.train_node_mask,
            train_edge_mask,
        ) = make_longtailed_data_remove(
            data.edge_index,
            data.y,
            class_counts,
            num_classes,
            self.args.imb_ratio,
            data.train_mask,
        )
        data.edge_index = data.edge_index[:, train_edge_mask]
        return data

    def _init_dataset(self, fold=0):
        dataset = self.args.dataset
        split_seed = fold if getattr(self.args, "resample_splits", False) else 0
        if dataset in PLANETOID_DATASETS:
            data = self._load_planetoid()
        elif dataset == "Computers-semi":
            data = Amazon(self.path, "Computers")[0]
            data.imb_ratio = self.args.imb_ratio
            self._apply_split(data, data_mask, split_seed)
            data.train_mask = Imbalance(
                "Computers", data, self.args.imb_ratio
            ).split_semi_dataset()
        elif dataset == "Computers-random":
            data = Amazon(self.path, "Computers")[0]
            self._apply_split(data, data_mask_computersrandom, split_seed)
        elif dataset == "CS-random":
            data = Coauthor(self.path, "CS")[0]
            self._apply_split(data, data_mask_csrandom, split_seed)
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

        self.data = data.to(self.device)
        self.labels = self.data.y
        self.train_mask = self.data.train_mask
        self.val_mask = self.data.val_mask
        self.test_mask = self.data.test_mask
        self.balanced_train_mask = (
            self._make_balanced_train_mask()
            if self.args.balancedmask
            else self.train_mask
        )

    def _make_balanced_train_mask(self):
        class_indices = get_idx_info(
            self.labels, int(self.labels.max()) + 1, self.train_mask
        )
        samples_per_class = min(map(len, class_indices))
        balanced_mask = torch.zeros_like(self.train_mask)

        for indices in class_indices:
            permutation = torch.randperm(
                len(indices),
                device=indices.device,
            )
            balanced_mask[indices[permutation[:samples_per_class]]] = True
        return balanced_mask

    def _consistency_loss(
        self,
        anchor_representation,
        positive_representation,
        sampler,
    ):
        if self.args.classcenter:
            (
                anchor_supports,
                positive_supports,
                class_labels,
            ) = classcenter(
                self.num_classes,
                anchor_representation,
                positive_representation,
                self.labels,
                self.train_mask,
                self.device,
            )
        else:
            class_labels, support_indices, _ = sampler.sample()
            support_indices = torch.as_tensor(support_indices, device=self.device)
            anchor_supports = anchor_representation[support_indices]
            positive_supports = positive_representation[support_indices]

        return self.model.loss(
            anchor_representation,
            positive_representation,
            anchor_supports,
            positive_supports,
            class_labels,
            self.labels,
            self.balanced_train_mask,
        )

    def _supervised_loss(self, anchor, positive):
        anchor_logits, _ = self.model.cls(anchor)
        positive_logits, _ = self.model.cls(positive)
        anchor_loss = F.cross_entropy(
            anchor_logits[self.train_mask],
            self.labels[self.train_mask],
        )
        positive_loss = F.cross_entropy(
            positive_logits[self.train_mask],
            self.labels[self.train_mask],
        )
        return (anchor_loss + positive_loss) / 2

    def _representation_loss(
        self,
        anchor_representation,
        positive_representation,
    ):
        if self.args.supervised:
            return supconloss2(
                anchor_representation,
                positive_representation,
                self.train_mask,
                self.labels,
                self.num_classes,
            )
        similarity = F.cosine_similarity(
            anchor_representation, positive_representation, dim=-1
        )
        return 2 - 2 * similarity.mean()

    def _train_epoch(self, sampler):
        self.model.train()
        self.optimizer.zero_grad()

        anchor = self.transform1(self.data)
        positive = self.transform2(self.data)
        anchor_representation = self.model(anchor)
        positive_representation = self.model(positive)

        consistency_loss = self._consistency_loss(
            anchor_representation, positive_representation, sampler
        )
        supervised_loss = self._supervised_loss(anchor, positive)
        representation_loss = self._representation_loss(
            anchor_representation, positive_representation
        )
        loss = (
            supervised_loss
            + self.args.lam * consistency_loss
            + self.args.lam2 * representation_loss
        )
        loss.backward()
        self.optimizer.step()
        return consistency_loss, supervised_loss, representation_loss, loss

    def train(self):
        for fold in range(self.args.repetitions):
            set_random_seeds(fold)
            self._init_dataset(fold)
            sampler = None
            if not self.args.classcenter:
                sampler = Sampler(self.args, self.data, self.labels, self.train_mask)

            self._init_model()

            for epoch in range(1, self.args.epochs + 1):
                consistency, supervised, representation, loss = self._train_epoch(
                    sampler
                )
                status = ""
                if epoch % LOG_INTERVAL == 0:
                    status = (
                        f"[Fold: {fold + 1}][Epoch {epoch}/{self.args.epochs}] "
                        f"Consistency_Loss: {consistency.item():.4f} "
                        f"| Sup_loss: {supervised.item():.4f} "
                        f"| Unsup_loss: {representation.item():.4f} "
                        f"| Total_loss: {loss.item():.4f} "
                    )
                self.evaluate(self.data, status, epoch)

                if self.epochs_without_improvement >= self.args.patience:
                    break

            self.save_results(fold)

        return self.summary()


Base_Trainer = BaseTrainer
