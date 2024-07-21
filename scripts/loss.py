import torch


def mse_weighted_sequence_loss(input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> float:
    """
    Calculates the mean squared error between predicted sequences and real sequences,
    weighting the sequence steps according to the provided weights.

    Args
    ----
    input: torch.Tensor 
        Input tensor containing the predicted sequence.
    target: torch.Tensor 
        Target tensor containing the ground truth sequence.
    weights: torch.Tensor
        Weight tensor containing weights for each sequence step.

    Returns
    -------
    float 
        Computed weighted sequence loss
    """
    return (((input - target)**2).mean(dim=2) @ weights / weights.sum()).mean().item()
