import torch


def classcenter(
    num_classes,
    anchor_representation,
    positive_representation,
    labels,
    train_mask,
    device,
):
    """Compute one support centroid per class for both augmented views."""
    anchor_centroids = []
    positive_centroids = []

    for class_index in range(num_classes):
        class_mask = torch.logical_and(labels == class_index, train_mask)
        anchor_centroids.append(anchor_representation[class_mask].mean(dim=0))
        positive_centroids.append(positive_representation[class_mask].mean(dim=0))

    return (
        torch.stack(anchor_centroids).to(device),
        torch.stack(positive_centroids).to(device),
        torch.eye(num_classes, device=device),
    )
