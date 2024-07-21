import mlflow
import torch
from torch.optim.lr_scheduler import StepLR
from scripts.train import train, run_cross_valedation
from scripts.utils import reset_seed, generate_random_names, flatten_nested_dict
from hyperopt import STATUS_OK
from enum import Enum
from functools import partial
from typing import Callable
import os

# Get random names for training; convert to iter so that next(random_run_names) retrives the next random name
random_run_names = iter(generate_random_names(1000 * 100))


class FunkType(Enum):
    """
    Enum for differentiating and registering the various function types used in run_training.
    """
    MODEL = 0
    DATA = 1
    TEST = 2
    SCORE = 3
    

def run_training(params: dict, log_model=False, disable_tqmd=True, nested_mlflow=True, save_model=False,
                 use_cross_validation=False, log_score=True, model_name='WeatherPredictor',
                 create_model: Callable | None = None, 
                 create_dataloader: Callable | None = None,
                 test_model: Callable | None = None,
                 scoring_func: Callable | None = None):
    """
    Runs the training process for hyperparameter tuning.

    Args
    ----
    params: dict
        Dictionary containing hyperparameters.
    log_model: bool, optional: 
        Whether to log the model. Defaults to False.
    disable_tqmd: bool, optional
        Whether to disable tqmd. Defaults to True.
    nested_mlflow: bool, optional 
        Whether nested mlflow is used. Defaults to True.
    save_model: bool, optional
        Whether to save the model. Defaults to False.
    use_cross_validation: bool, optional
        Whether to use cross validation. Defaults to False.
    log_score: bool, optional
        Whether to log the score of the objective/training function. Defaults to True.
    create_model: Callable | None
        Function to create the model. Defaults to None.
    create_dataloader: Callable | None
        Function to create data loaders for training, validation and testing. Defaults to None.
    test_model: Callable | None 
        Function to evaluate the model on test data. Defaults to None.
    scoring_func: Callable | None
        Function to compute the validation score. Defaults to None.

    Returns
    -------
    dict
        Dictionary containing loss(validation score), status, trained model, and parameters.
    """
    
    train_params = params.pop('train_params')
    training_metrics = train_params.pop('training_metrics', {})
    valedation_metrics = train_params.pop('valedation_metrics', {})
    model_params = params.pop('model_params')
    data_params = params.pop('data_params')
    params |= train_params | model_params | data_params
    
    with mlflow.start_run(run_name=next(random_run_names), nested=nested_mlflow) as run:
        
        mlflow.log_params(flatten_nested_dict(params))
    
        reset_seed()
        train_data, validation_data, test_data = create_dataloader(**data_params)
        
        reset_seed() 
        model: torch.nn.Module = create_model(**model_params)
        
        optim = torch.optim.AdamW
        optim_params = {
            'lr': params['lr'],
            'weight_decay': params['weight_decay']
        }
        loss_fn = params['loss']
        lr_scheduler = StepLR
        lr_scheduler_params = {
            'step_size': params['lr_scheduler_step'],
            'gamma': params['lr_scheduler_gamma']
        }
        
        if use_cross_validation:
            cross_valedation_results = run_cross_valedation(model, model.state_dict(), train_data, validation_data, next(random_run_names),
                                                      optimizer=optim, loss_fn=loss_fn, epochs=params['epochs'], optimizer_params=optim_params, 
                                                      lr_scheduler=lr_scheduler, lr_scheduler_params=lr_scheduler_params, 
                                                      disable_tqmd=disable_tqmd, train_log_frequency=20, validation_log_frequency=1, 
                                                      training_metrics=training_metrics, validation_metrics=valedation_metrics)
            mlflow.log_metrics(cross_valedation_results)
        else:
            validation_eval = train(model, 
                                    train_data, 
                                    validation_data if not type(validation_data) is tuple else validation_data[0], 
                                    optim, loss_fn, params['epochs'], optimizer_params=optim_params, 
                                    lr_scheduler=lr_scheduler, lr_scheduler_params=lr_scheduler_params, 
                                    disable_tqmd=disable_tqmd, 
                                    train_log_frequency=20, 
                                    validation_log_frequency=1, 
                                    training_metrics=training_metrics, validation_metrics=valedation_metrics)
        
        test_eval = test_model(model, test_data)
        mlflow.log_metrics(test_eval)
        
        score = scoring_func(model, validation_data, validation_eval)
        
        if log_score:
            mlflow.log_metric('Valedation Score', score)
        
        if log_model:
            mlflow.pytorch.log_model(model, model_name)
            
        if save_model:
            torch.save(model.state_dict(), os.path.join('checkpoints', model_name, run.info.run_id))

    return {
        'loss': score,
        'status': STATUS_OK,
        'model': model,
        'params': params
    }


class TrainFunctionFactory:
    """
    Factory class for creating training and objective functions for hyperparameter tuning.
    """
    
    # Dict, that contains all registered hooks/functions
    registry = {}
    
    @classmethod
    def create(cls, name: str, log_model=False, disable_tqmd=True, nested_mlflow=True, save_model=False, use_cross_validation=False, log_score=True):
        """
        Creates the objective/training function by inserting the 
        registered hooks in the run_training function using partiel function application 
        with functools partial.

        Args
        ----
        name: str
            Name of the model, for which the objective/training function is created for.
        log_model: bool, optional: 
            Whether to log the model. Defaults to False.
        disable_tqmd: bool, optional
            Whether to disable tqmd. Defaults to True.
        nested_mlflow: bool, optional 
            Whether nested mlflow is used. Defaults to True.
        save_model: bool, optional
            Whether to save the model. Defaults to False.
        use_cross_validation: bool, optional
            Whether to use cross validation. Defaults to False.
        log_score: bool, optional
            Whether to log the score of the objective/training function. Defaults to True.

        Raises
        ------
        ValueError
            If not all required functions are registered for the model

        Returns
        -------
        Callable
            Objective/training function
        """
        if len(cls.registry.get(name, {})) < 4:
            raise ValueError("Not all necessary functions are registred")
        return partial(run_training, 
                       log_model=log_model, 
                       disable_tqmd=disable_tqmd, 
                       nested_mlflow=nested_mlflow, 
                       save_model=save_model, 
                       use_cross_validation=use_cross_validation,
                       log_score=log_score, 
                       model_name=name,
                       create_model=cls.registry[name][FunkType.MODEL], 
                       create_dataloader=cls.registry[name][FunkType.DATA],
                       test_model=cls.registry[name][FunkType.TEST],
                       scoring_func=cls.registry[name][FunkType.SCORE])
        
    @classmethod
    def register(cls, name: str, type: FunkType):
        """
        Python decorator that registers a function for the specified 
        type to a model with the specified name.

        Args
        ----
        name: str
            Name of the model for which the function is registered.
        type: FunkType 
            Type of registered function.
        """
        def wrapper(func):
            if cls.registry.get(name):
                cls.registry[name][type] = func
            else:
                cls.registry[name] = {type: func}
            return func
        return wrapper
    