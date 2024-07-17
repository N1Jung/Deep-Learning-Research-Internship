import random
import numpy as np
import torch
from scripts.confiq import RANDOM_SEED
import unique_names_generator as gen
from unique_names_generator.data import ADJECTIVES, ANIMALS
import pandas as pd


def reset_seed():
    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    
def generate_random_names(num):
    return [gen.get_random_name(combo=[ADJECTIVES, ANIMALS], separator='-').lower() + "-" + str(random.randint(100, 999)) for _ in range(num)]
    

def to_dataframe(X: np.array, columns=None, index=None):
    return pd.DataFrame(X, columns=columns, index=index, dtype=np.float32)


def flatten_nested_dict(d):
    return pd.json_normalize(d, sep='_').to_dict(orient='records')[0]