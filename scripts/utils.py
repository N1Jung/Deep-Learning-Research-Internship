import random
import numpy as np
import torch
from scripts.confiq import RANDOM_SEED
import unique_names_generator as gen
from unique_names_generator.data import ADJECTIVES, ANIMALS
import pandas as pd


def reset_seed():
    """
    Resets the seed to the one defined in confiq.py.
    """
    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    
def generate_random_names(num):
    """
    Generate random names based on adjectives and animals

    Args
    ----
    num: int
        Number of random names to generate

    Returns
    -------
    list
        List of all generated random names
    """
    return [gen.get_random_name(combo=[ADJECTIVES, ANIMALS], separator='-').lower() + "-" + str(random.randint(100, 999)) for _ in range(num)]
    

def to_dataframe(X: np.array, columns=None, index=None):
    """    
    Converts a NumPy array to a pandas DataFrame.

    Args
    ----
    X: np.array
        Input array.
    columns: list, optional
        Column names. Default is None.
    index: list, optional
        Index labels. Default is None.

    Returns
    -------
    pd.DataFrame 
        DataFrame created from the input array.
    """
    return pd.DataFrame(X, columns=columns, index=index, dtype=np.float32)


def flatten_nested_dict(d):
    """
    Flattens a nested dictionary.

    Args
    ----
    d: dict
        Nested dictionary to be flattened.

    Returns
    -------
    dict
        Flattened dictionary.
    """
    return pd.json_normalize(d, sep='_').to_dict(orient='records')[0]