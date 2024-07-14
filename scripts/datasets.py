import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Any

class SimpleTimeSeriesWindowDataset(Dataset):
    """ 
    A PyTorch dataset for time series data.
    
    Args
    ----
    data: pd.DataFrame | str 
        The input data (DataFrame or path to a Parquet file).
    sequence_length: int: 
        Length of the time series sequence.
    input_features: list[str]: 
        List of input feature column names.
    target_features: list[str], optional 
        List of target feature column names (default is input_features).
    lookback: int, optional: 
        Number of time steps to look back for target prediction (default is 1).
    sample: int, optional: 
        Sampling rate for creating sequences (default is 1).
    rollout: bool, optional: 
        Whether to create sequences for rollout prediction (default is False).
    """
    
    def __init__(self, data: pd.DataFrame | str, 
                       sequence_length: int,
                       input_features: list[str],
                       target_features: list[str] = [],
                       lookback: int = 1,
                       sample: int = 1,
                       rollout: bool = False) -> None:
        super(SimpleTimeSeriesWindowDataset, self).__init__()
        self.data: pd.DataFrame = data if not isinstance(data, str) else pd.read_parquet(data)
        # Hyperopt converts lists to tuple, which leads to a KeyError. 
        # So this needs to be converted to list if the input value is a tuple
        self.input_features = list(input_features)
        self.input_features_length = len(input_features)
        self.target_features = list(target_features) if len(target_features) > 1 else list(input_features)
        self.target: pd.DataFrame = self.data[self.target_features].shift(-lookback * sample)
        self.target.columns = [column + " Target" for column in self.target_features]
        self.data = pd.concat([self.data, self.target], axis=1).dropna()
        self.indices = [np.arange(i, i + sequence_length * sample, sample) for i in range(self.data.shape[0] - (sequence_length - 1) * sample)]
        self.sequence_length = sequence_length
        self.lookback = lookback
        self.sample = sample
        self.rollout = rollout
        
    def __getitem__(self, index: int):
        x: np.ndarray = self.data.iloc[self.indices[index]].to_numpy()
        if self.rollout:
            return x[:, :self.input_features_length], x[-self.lookback:, self.input_features_length:]
        return x[:, :self.input_features_length], x[-1, self.input_features_length:]
    
    def __len__(self) -> int:
        return len(self.indices)
