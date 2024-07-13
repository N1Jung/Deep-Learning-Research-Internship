import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch import nn
from torcheval.metrics import Metric
from scripts.datasets import WeatherTimeSeriesDataSetV3
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.ticker import MaxNLocator


def eval(model: nn.Module,
         eval_data: DataLoader,
         loss_fn: nn.Module,
         device: torch.device, 
         eval_metrics: dict[str, Metric] = {},
         eval_type: str = "Validation") -> dict[str, float]:
    """
    Evaluate a PyTorch model on evaluation data.

    Args
    ----
    model: nn.Module
        The PyTorch model to evaluate.
    eval_data: DataLoader
        DataLoader containing evaluation data.
    loss_fn: nn.Module
        Loss function for computing the evaluation loss.
    device: torch.device
        Device (CPU or GPU) used to perform evaluation on.
    eval_metrics: dict[str, Metric], optional
        Dictionary of evaluation metrics (e.g., accuracy, F1-score).
    eval_type: str, optional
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


from torch import nn
from scripts.loss import mse_weighted_sequence_loss
from random import randint


def multi_step_eval(model: nn.Module,
                    eval_data: DataLoader,
                    steps: int,
                    device: torch.device,
                    addtional_feature_size: int = 3,
                    save_predictions = False,
                    feature_names = []) -> tuple[float, list] | float:
    """
    Evaluate a PyTorch model using multi-step predictions.
    
    - The model is evaluated at each prediction step. The result is then combined with additional
    features such as the hour, month and day of the year, which encode seasonal information for the
    model. This is then added as the last element of the new input sequence, which is then used in
    the next prediction step.
    - The loss function used is a weighted sequence loss. It calculates the mean square error (MSE) 
    between the predicted sequences and the real sequences, whereby the 1-step prediction is not taken 
    into account. Each subsequent step is weighted more heavily with 
    linearly increasing weights. The weighted loss encourages the model to focus on longer-term predictions, 
    when this function is used, for example, to calculate a score for hyperparameter tuning.
    - If the save_prediction flag is set to true, the results are saved every 200 batches in a dictionary,
    which can then be used to plot the results.

    Args
    ----
    model: nn.Module
        The PyTorch model to evaluate.
    eval_data: DataLoader
        DataLoader containing evaluation data.
    steps: int
        Number of future steps to predict. 
    device: torch.device
        Device (CPU or GPU) used to perform evaluation on.
    addtional_feature_size: int, optional: 
        Size of additional features (if any) in input data. Defaults to 3.
    save_predictions: bool, optional: 
        Whether to save predictions. Defaults to False.
    feature_names: list, optional: 
        Names of predicted features (if saving predictions). Defaults to [].

    Raises
    ------
    ValueError
        If the feature names are not specified when the save_prediction flag is set to true

    Returns
    -------
    tuple[float, list] | float
        - If save_prediction is true, the tuple from the loss and a list of dictionaries
            - 'ground_truth': Ground truth values 
            - 'prediction': Predicted values
            - 'sequence_df': DataFrame containing the initial input sequence for visualisation purposes
        
        containing the prediction is returned
        - If save_prediction is false, the loss is returned.
    """
    model.eval()
    
    if save_predictions:
        if not feature_names:
            raise ValueError('If predictions are saved, the names of the predicted features must be known')
    
    loss = 0
    predictions = []
    save_frequency = 50
    
    with torch.no_grad():
        
        weights = torch.linspace(1, 2, steps-1, device=device)
        
        for i, (x_eval, y_eval) in enumerate(eval_data):
            
            x_eval, y_eval = x_eval.to(device), y_eval.to(device)
            x = x_eval
            
            if save_predictions and i % save_frequency == 0:
                random_int = randint(0, len(eval_data) - 1)
                initial_input_sequence = x_eval[random_int, :, :-addtional_feature_size].detach().clone().cpu().numpy()
            
            if addtional_feature_size > 0:
                features = y_eval[:, :, -addtional_feature_size:]
                y_eval = y_eval[:, :, :-addtional_feature_size]
            
            for j in range(steps):
                x = model(x_eval)
                if addtional_feature_size > 0:
                    x = torch.cat([x, features[:, j]], dim=1)
                x_eval = x_eval.roll(-1, 1)
                x_eval[:, -1] = x
            
            # 1-step prediction is not taken into account for the multi-step loss; each subsequent step is weighted more heavily
            loss += mse_weighted_sequence_loss(x_eval[:, -(steps-1):, :-addtional_feature_size], y_eval[:, -(steps-1):], weights)
            
            if save_predictions and i % save_frequency == 0:
                ground_truth = y_eval[random_int].detach().cpu().numpy()
                prediction = x_eval[random_int, -steps:, :-addtional_feature_size].detach().cpu().numpy()
                sequence_df = pd.DataFrame(initial_input_sequence, index=np.arange(-initial_input_sequence.shape[0]+1, 1), columns=feature_names)
                predictions.append({'ground_truth': ground_truth, 'prediction': prediction, 'sequence_df': sequence_df})

    return (loss / len(eval_data), predictions) if save_predictions else loss / len(eval_data)
