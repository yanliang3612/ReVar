import torch
import torch.nn.functional as F


def supconloss(anchor_rep, positive_rep, mask, labels, num_classes):
    """Reference implementation of the supervised contrastive objective."""
    labeled_similarity = 0.0
    pair_count = 0

    for class_index in range(num_classes):
        class_mask = torch.logical_and(labels == class_index, mask)
        representations = torch.cat(
            (anchor_rep[class_mask], positive_rep[class_mask]),
            dim=0,
        )
        class_size = representations.shape[0]
        pair_count += class_size * (class_size - 1)

        for index in range(class_size):
            similarities = F.cosine_similarity(
                representations[index].repeat(class_size, 1),
                representations,
                dim=-1,
            )
            similarities[index] = 0
            labeled_similarity += similarities.sum()

    unlabeled_similarity = F.cosine_similarity(
        anchor_rep[~mask],
        positive_rep[~mask],
        dim=-1,
    ).mean()
    return 2 - 2 * (labeled_similarity / pair_count + unlabeled_similarity)


def supconloss2(anchor_rep, positive_rep, mask, labels, num_classes):
    """Vectorized implementation of the supervised contrastive objective."""
    labeled_similarity = 0.0
    pair_count = 0

    for class_index in range(num_classes):
        class_mask = torch.logical_and(labels == class_index, mask)
        representations = torch.cat(
            (anchor_rep[class_mask], positive_rep[class_mask]),
            dim=0,
        )
        class_size = representations.shape[0]
        pair_count += class_size * (class_size - 1)

        similarities = F.cosine_similarity(
            representations[None, :, :],
            representations[:, None, :],
            dim=-1,
        )
        off_diagonal = 1 - torch.eye(
            class_size,
            device=similarities.device,
        )
        labeled_similarity += (similarities * off_diagonal).sum()

    unlabeled_similarity = F.cosine_similarity(
        anchor_rep[~mask],
        positive_rep[~mask],
        dim=-1,
    ).mean()
    return 2 - 2 * (labeled_similarity / pair_count + unlabeled_similarity)
