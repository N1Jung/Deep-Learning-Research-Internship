import torch


def mse_weighted_sequence_loss(input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> float:
    return (((input - target)**2).mean(dim=2) @ weights / weights.sum()).mean().item()
