import hyperopt
from hyperopt import hp, fmin, tpe, Trials, space_eval, STATUS_OK
import mlflow
import numpy as np
from scripts.confiq import RANDOM_SEED
import torch


def run_hyperopt_tuning(objective_fn, search_space, model_name, name='random-dog-123', max_evals=40):
    # Nested mlflow from here: https://mlflow.org/docs/latest/getting-started/quickstart-2/index.html
    
    with mlflow.start_run(run_name=name) as run:
    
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
        mlflow.pytorch.log_model(best_run['model'], "HeartClassifier")
        torch.save(best_run['model'].state_dict(), f'checkpoints/{model_name}/{run.info.run_id}')
        
    return best_options

