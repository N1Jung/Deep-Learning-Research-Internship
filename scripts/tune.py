import hyperopt
from hyperopt import fmin, tpe, Trials
import mlflow
import numpy as np
from scripts.confiq import RANDOM_SEED
import torch
from scripts.factory import random_run_names


def run_hyperopt_tuning(objective_fn, search_space, model_name, name=None, max_evals=40):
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
        torch.save(best_run['model'].state_dict(), f'checkpoints/{model_name}/{run.info.run_id}')
        
    return best_options

