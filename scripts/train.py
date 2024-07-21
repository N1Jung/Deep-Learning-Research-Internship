from tqdm.notebook import tqdm_notebook
from torch.optim import Optimizer
from torcheval.metrics import Metric
import mlflow
from collections import Counter
import torch
from torch.utils.data import DataLoader
from torch import nn
from typing import Any
from torch.optim.lr_scheduler import LRScheduler
import pandas as pd
from sklearn.model_selection import BaseCrossValidator, cross_val_score
from scripts.eval import eval
from scripts.stopper import EarlyStopper


def train_step(model: nn.Module, 
               x_batch: torch.Tensor | tuple[torch.Tensor], 
               y_batch: torch.Tensor, 
               optimizer: Optimizer, 
               loss_fn: nn.Module, 
               device: torch.device, 
               training_metrics: dict[str, Metric] = {}) -> torch.Tensor:
    """
    Performs a single training step for a neural network model.

    Args
    ----
    model: nn.Module 
        The neural network model.
    x_batch: torch.Tensor
        Input batch.
    y_batch: torch.Tensor
        Target batch.
    optimizer: Optimizer 
        Optimizer for updating model parameters.
    loss_fn: nn.Module 
        Loss function.
    device: torch.device:
        Device (CPU or GPU) used for computation.
    training_metrics: dict[str, Metric], optional
        Dictionary of training metrics to update. Defaults to {}.

    Returns
    -------
    torch.Tensor
        Loss value for the current step.
    """
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)
    optimizer.zero_grad()
    outputs = model(x_batch)
    loss = loss_fn(outputs, y_batch)
    for m in training_metrics:
        training_metrics[m].update(outputs, y_batch.int())
    loss.backward()
    optimizer.step()
    return loss


def train_epoch(model: nn.Module, 
                training_data: DataLoader, 
                optimizer: Optimizer, 
                loss_fn: nn.Module, 
                epoch: Counter, 
                device: torch.device, 
                training_metrics: dict[str, Metric] = {},
                disable_tqmd: bool = False,
                log_frequency: int = 0) -> None:
    """
    Perform a single training epoch for a neural network model.
    
    - This function trains the model for one epoch using the provided training data.
    - It computes gradients, updates model parameters, and tracks training metrics.
    - The progress is displayed using a tqdm progress bar.
    - If log_frequency is greater than 0, metrics are logged using mlflow.

    Parameters
    ----------
    model : nn.Module
        The neural network model.
    training_data : DataLoader
        DataLoader for training data.
    optimizer : Optimizer
        Optimizer for updating model parameters.
    loss_fn : nn.Module
        Loss function.
    epoch : Counter
        Counter containing the current epoch and step number.
    device : torch.device
        Device (CPU or GPU) used for computation.
    training_metrics : dict[str, Metric], optional
        Dictionary of training metrics to update, by default None.
    disable_tqmd : bool, optional
        Whether to disable tqdm progress bar, by default False.
    log_frequency : int, optional
        Frequency for logging metrics, by default 0.

    Raises
    ------
    ValueError
        If log_frequency is less than 0.
    """
    
    if log_frequency < 0:
        raise ValueError('log_frequency needs to be greater or equal than zero.')
    
    model.train(True)
    
    running_loss = 0
    for m in training_metrics:
        training_metrics[m].reset()
    
    with tqdm_notebook(training_data, unit="batch", disable=disable_tqmd) as data:
        data.set_description(f"Epoch {epoch['epoch']+1}")
        for i, (x_batch, y_batch) in enumerate(data):
            loss = train_step(model, x_batch, y_batch, optimizer, loss_fn, device, training_metrics)
            running_loss += loss.item()
            data.set_postfix(loss=(loss_metric:=round(running_loss/(i+1), 8)))
            if log_frequency > 0 and (i + 1) % log_frequency == 0:
                training_metrics_results = {k: v.compute().item() for k, v in training_metrics.items()}
                training_metrics_results['Loss'] = loss_metric
                mlflow.log_metrics(training_metrics_results, step=epoch['step'])
            epoch['step'] += 1
            
            
def train(model: nn.Module, 
          training_data: DataLoader,
          validaton_data: DataLoader, 
          optimizer: Optimizer, 
          loss_fn: nn.Module,
          epochs: int, 
          training_metrics: dict[str, Metric] = {},
          validation_metrics: dict[str, Metric] = {},
          optimizer_params: dict[str, Any] = {},
          loss_fn_params: dict[str, Any] = {},
          lr_scheduler: LRScheduler | None = None,
          lr_scheduler_params: dict[str, Any] = {},
          disable_tqmd: bool = False,
          train_log_frequency: int = 0,
          validation_log_frequency: int = 0) -> dict[str, float]:
    """
    Train a PyTorch model.

    Parameters
    ----------
    model : nn.Module
        The PyTorch model to train.
    training_data : DataLoader
        DataLoader containing training data.
    validation_data : DataLoader
        DataLoader containing validation data.
    optimizer : Optimizer
        Optimizer for updating model parameters.
    loss_fn : nn.Module
        Loss function for computing the training loss.
    epochs : int
        Number of training epochs.
    training_metrics : dict[str, Metric], optional
        Dictionary of training metrics (default is an empty dictionary).
    validation_metrics : dict[str, Metric], optional
        Dictionary of validation metrics (default is an empty dictionary).
    optimizer_params : dict[str, Any], optional
        Additional parameters for the optimizer (default is an empty dictionary).
    loss_fn_params : dict[str, Any], optional
        Additional parameters for the loss function (default is an empty dictionary).
    lr_scheduler : LRScheduler | None, optional
        Learning rate scheduler (default is None).
    lr_scheduler_params : dict[str, Any], optional
        Additional parameters for the learning rate scheduler (default is an empty dictionary).
    disable_tqdm : bool, optional
        Whether to disable tqdm progress bars (default is False).
    train_log_frequency : int, optional
        Frequency (in batches) for logging training metrics (default is 0, meaning no logging).
    validation_log_frequency : int, optional
        Frequency (in epochs) for logging validation metrics (default is 0, meaning no logging).
        
    Returns
    -------
    dict[str, float]
        The valedation metrics of the last epoch.
    """
  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
      
    optim: Optimizer = optimizer(params=model.parameters(), **optimizer_params)
    if lr_scheduler is not None:
        scheduler: LRScheduler = lr_scheduler(optim, **lr_scheduler_params)
    loss_func = loss_fn(**loss_fn_params)
    # stopper = EarlyStopper(patience=5)
    c = Counter({'step': 0, 'epoch': 0})
          
    for epoch in range(epochs):
        c['epoch'] = epoch
        train_epoch(model, training_data, optim, loss_func, c, device, training_metrics, disable_tqmd, train_log_frequency)
        eval_results = eval(model, validaton_data, loss_func, device, validation_metrics)
        if validation_log_frequency > 0 and (epoch + 1) % validation_log_frequency == 0:
            mlflow.log_metrics(eval_results, step=epoch, synchronous=False)
        # if stopper.early_stop(eval_results['Validation Loss']):
        #     mlflow.log_param('Training stopped at epoch', epoch)
        #     break
        if lr_scheduler is not None:
            scheduler.step()
    
    return eval_results


def run_cross_valedation(model: nn.Module, 
                         initial_weights: dict, 
                         train_dataloaders: list[DataLoader], 
                         valedation_dataloaders: list[DataLoader], 
                         mlflow_run_name: str,
                         **training_params) -> dict[str, float]:
    # Tried but decided to not use it
    for i, (train_split, validation_split) in enumerate(zip(train_dataloaders, valedation_dataloaders)):
        # Resetting the weights
        model.load_state_dict(initial_weights)
        
        with mlflow.start_run(run_name=mlflow_run_name, nested=True) as cv_run:
            validation_eval = train(model, train_split, validation_split, **training_params)
            
        
            
    return validation_eval