import hyperopt
from hyperopt import fmin, tpe, Trials
import mlflow
import numpy as np
from scripts.confiq import RANDOM_SEED
import torch
from scripts.factory import random_run_names
from typing import Callable
import os


def run_hyperopt_tuning(objective_fn: Callable, search_space: dict, model_name: str, name: str | None = None, max_evals: int=40):
    """
    Performs hyperparameter tuning using Hyperopt and logs the results with MLflow.

    Args
    ----
    objective_fn: Callable 
        The objective function to minimize.
    search_space: dict
        The hyperparameter search space.
    model_name: str
        Name of the model being tuned.
    name: str | None, optional
        Name for the MLflow run. Defaults to None.
    max_evals: int, optional
        Maximum number of evaluations. Defaults to 40.

    Returns
    -------
    dict
        Best hyperparameters found during tuning.
    """
    # Nested mlflow from here: https://mlflow.org/docs/latest/getting-started/quickstart-2/index.html
    
    with mlflow.start_run(run_name=name if name else next(random_run_names)) as run:
    
        trials = Trials()

        best_params = fmin(
            fn=objective_fn,
            space=search_space,
            algo=tpe.suggest,
            max_evals=max_evals,
            trials=trials,
            rstate=np.random.default_rng(RANDOM_SEED)
        )

        best_run = sorted(trials.results, key=lambda x: x["loss"])[0]
        best_options = hyperopt.space_eval(search_space, best_params)
    
        mlflow.log_params(best_options)
        mlflow.log_metric("Validation Score", best_run['loss'])
        mlflow.pytorch.log_model(best_run['model'], model_name)
        torch.save(best_run['model'].state_dict(), os.path.join('checkpoints', model_name, run.info.run_id))

    return best_options

