import torch
from torch.utils.data import DataLoader
from torch import nn
from torcheval.metrics import Metric


def eval(model: nn.Module,
         eval_data: DataLoader,
         loss_fn: nn.Module,
         device: torch.device, 
         eval_metrics: dict[str, Metric] = {},
         eval_type: str = "Validation") -> dict[str, float]:
    """
    Evaluate a PyTorch model on evaluation data.

    Parameters
    ----------
    model : nn.Module
        The PyTorch model to evaluate.
    eval_data : DataLoader
        DataLoader containing evaluation data.
    loss_fn : nn.Module
        Loss function for computing the evaluation loss.
    device : torch.device
        Device (CPU or GPU) used to perform evaluation on.
    eval_metrics : dict[str, Metric], optional
        Dictionary of evaluation metrics (e.g., accuracy, F1-score).
    eval_type : str, optional
        Type of evaluation (default is "Validation").

    Returns
    -------
    dict[str, float]
        A dictionary containing evaluation metrics and loss.
    """

    model.eval()
    
    running_loss = 0
    for m in eval_metrics:
        eval_metrics[m].reset()
    batch_size = 0
    scaling_factor = 1
    
    with torch.no_grad():
        
        for i, (x_eval, y_eval) in enumerate(eval_data):
            
            x_eval, y_eval = x_eval.to(device), y_eval.to(device)
            eval_outputs = model(x_eval)
            
            if i == 0:
                batch_size = x_eval.shape[0]
            
            loss = loss_fn(eval_outputs, y_eval)
            
            if batch_size != x_eval.shape[0]:
                scaling_factor = x_eval.shape[0] / batch_size
                running_loss += loss.item() * scaling_factor
            else:
                running_loss += loss.item()
            
            for m in eval_metrics:
                eval_metrics[m].update(eval_outputs, y_eval)
        
        metrics_result = {k: v.compute().item() for k, v in eval_metrics.items()}
        metrics_result[eval_type + ' Loss'] = running_loss / (i + scaling_factor)
        
    return metrics_result


def multi_step_eval(model: nn.Module,
                    eval_data: DataLoader,
                    loss_fn: nn.Module,
                    steps: int,
                    device: torch.device):
    return 0
    
    
