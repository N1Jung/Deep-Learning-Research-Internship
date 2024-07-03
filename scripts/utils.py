import random
import numpy as np
import torch
from scripts.confiq import RANDOM_SEED


def reset_seed():
    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    
    