import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch import nn
from torcheval.metrics import Metric
from scripts.datasets import WeatherTimeSeriesDataSetV3
import numpy as np
import matplotlib.pyplot as plt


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
                    device: torch.device,
                    save_predictions = False):
    
    model.eval()
    
    loss = 0
    predictions = []
    
    with torch.no_grad():
        
        for i, (x_eval, y_eval, time) in enumerate(eval_data):
            x_eval, y_eval, time = x_eval.to(device), y_eval.to(device), time.to(device)
            x = x_eval
            for i in range(steps):
                x = model(x)
                if time.shape[-1] != 0:
                    x = torch.cat([x, time[i]], dim=1)
                x_eval = torch.roll(x_eval, -1, 1)
                x_eval[-1] = x
                x = x_eval
            loss += loss_fn(x, y_eval)
            if save_predictions:
                predictions.append({'ground_truth':y_eval.detach().cpu().numpy(), 'prediction':x.detach().cpu().numpy(), 'sequence_length': x_eval.shape[1]})
            
    return loss / len(eval_data), predictions
    
    
def plot_timeseries_predictions(test_df: pd.DataFrame, predictions: dict[str, np.ndarray], feature: str, index: int, gap: int = 6):
    
    prediction_steps = predictions[index]['prediction'].shape[0]
    sequence_length = predictions[index]['sequence_length']
    
    fig, ax = plt.subplots(figsize=(10, 15))
    data = test_df.iloc[np.arange(index, sequence_length * gap, gap)]
    new_time_index = [data.index[-1] + i * pd.DateOffset(hour=1) for i in range(1, prediction_steps + 1)]
    new_time_index = data.index.to_list() + new_time_index
    
    ...
    
        
    
    # def predict_n_steps(self, start: torch.Tensor, time_info: torch.Tensor, steps: int = 10):
    #     result = []
    #     x = start
    #     for i in range(steps):
    #         x = start
    #         x = self(x)
    #         result.append(x)
    #         if i < steps - 1:
    #             x = torch.cat([x, time_info[0][self.output_feature_dim:]], dim=1)
    #             start = torch.roll(start, shifts=-1, dims=1)
    #             start[:, -1] = x
    #     return torch.cat(result).reshape(-1, steps, self.output_feature_dim)