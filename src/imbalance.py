import torch


IMBALANCED_CLASS_COUNTS = {
    "Cora": 3,
    "CiteSeer": 3,
    "PubMed": 1,
    "Computers": 5,
    "Photo": 4,
    "CS": 7,
}


class Imbalance:
    """Create the semi-supervised class-imbalanced training mask."""

    def __init__(self, name, data, ratio):
        self.name = name.split("-")[0]
        self.data = data
        self.total_nodes = len(data.x)
        self.labels = data.y
        self.ratio = int(ratio)
        self.original_train_mask = data.train_mask.clone()
        self.num_classes = data.y.max().item() + 1

        self._class_counts = self.n_data()
        self._target_counts = self.class_num_list()
        self._class_indices = self.get_idx_info()

    def n_data(self):
        training_labels = self.labels[self.original_train_mask]
        return [
            int((training_labels == class_index).sum().item())
            for class_index in range(self.num_classes)
        ]

    def class_num_list(self):
        if self.name not in IMBALANCED_CLASS_COUNTS:
            raise ValueError(f"Unsupported dataset: {self.name}")
        if self.ratio not in {1, 10, 20, 50, 100}:
            raise ValueError(f"Unsupported imbalance ratio: {self.ratio}")

        samples_per_class = self.ratio if self.ratio in {50, 100} else 20
        num_imbalanced_classes = IMBALANCED_CLASS_COUNTS[self.name]

        target_counts = []
        for class_index in range(self.num_classes):
            is_tail_class = (
                self.ratio > 1
                and class_index >= self.num_classes - num_imbalanced_classes
            )
            target_counts.append(
                int(samples_per_class / self.ratio)
                if is_tail_class
                else samples_per_class
            )
        return target_counts

    def get_idx_info(self):
        node_indices = torch.arange(
            len(self.labels),
            device=self.labels.device,
        )
        return [
            node_indices[
                (self.labels == class_index) & self.original_train_mask
            ]
            for class_index in range(self.num_classes)
        ]

    def split_semi_dataset(self):
        sampled_indices = []
        train_mask = self._class_indices[0].new_zeros(
            self.total_nodes,
            dtype=torch.bool,
        )

        for class_index in range(self.num_classes):
            class_indices = self._class_indices[class_index]
            target_count = self._target_counts[class_index]

            if self._class_counts[class_index] > target_count:
                permutation = torch.randperm(
                    len(class_indices),
                    device=class_indices.device,
                )
                class_indices = class_indices[permutation][:target_count]

            sampled_indices.append(class_indices)
            train_mask[class_indices] = True

        expected_count = sum(self._target_counts)
        if train_mask.sum().item() != expected_count:
            raise RuntimeError(
                "The requested class split exceeds the available training data."
            )
        if sum(map(len, sampled_indices)) != expected_count:
            raise RuntimeError("Inconsistent class split.")

        self.sampled_indices = sampled_indices
        return train_mask


class Imbalance_(Imbalance):
    """Backward-compatible handler that also stores split metadata on data."""

    def __init__(self, name, data, ratio):
        super().__init__(name, data, ratio)
        self._publish_metadata()

    def _publish_metadata(self):
        self.data.ratio = self.ratio
        self.data.n_cls = self.num_classes
        self.data.n_data = self._class_counts
        self.data.class_num_list = self._target_counts
        self.data.idx_info = self._class_indices

    def split_semi_dataset(self):
        train_mask = super().split_semi_dataset()
        self.data.imbalanced_idx_info = self.sampled_indices
        return train_mask

    def get_balanced_mask(self):
        num_per_class = min(self._target_counts)
        balanced_mask = torch.zeros(
            self.total_nodes,
            dtype=torch.bool,
            device=self.labels.device,
        )

        for class_indices in self.data.imbalanced_idx_info:
            permutation = torch.randperm(
                len(class_indices),
                device=class_indices.device,
            )
            balanced_mask[class_indices[permutation[:num_per_class]]] = True

        return balanced_mask
