import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Any


class HeartDiseaseDataset(Dataset):
    # Not used
    
    def __init__(self, data: pd.DataFrame, categorical_features=['cp', 'restecg', 'slope', 'thal']) -> None:
        super(HeartDiseaseDataset, self).__init__()
        self.data = data
        self.categorical_features = categorical_features
        
    def __getitem__(self, index):
        x = self.data.iloc[index]
        x_num, x_cat, target = (
            x.drop(self.categorical_features + ['target']).to_numpy(), 
            x[self.categorical_features].to_numpy(),
            x['target'])
        return (x_num, x_cat.astype(np.int64)), np.array(target, dtype=np.float32)
    
    def __len__(self):
        return self.data.shape[0]
    
    
class HeartDiseaseDatasetSimple(Dataset):
    """
    A simple dataset class for heart disease data.

    Args
    ----
    data : pd.DataFrame
        The input data containing features and target.
    features : list, optional
        List of feature column names. Default is [].

    Attributes
    ----------
    data : pd.DataFrame
        The input data.
    features : list
        List of feature column names.
    """
    
    def __init__(self, data: pd.DataFrame, features=[]) -> None:
        super(HeartDiseaseDatasetSimple, self).__init__()
        self.data = data
        self.features = features
        
    def __getitem__(self, index):
        """
        Get a single data sample by index.

        Args
        ----
        index: int
            Index of the sample.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Features and target for the specified index.
        """
        x = self.data.iloc[index]
        features, target = x[self.features].to_numpy(), x['target']
        return features.astype(np.float32), np.array(target, dtype=np.float32)
    
    def __len__(self):
        return self.data.shape[0]
    

class SimpleTimeSeriesWindowDataset(Dataset):
    """ 
    A PyTorch dataset for time series data.
    
    Args
    ----
    data: pd.DataFrame | str 
        The input data (DataFrame or path to a Parquet file).
    sequence_length: int
        Length of the time series sequence.
    input_features: list[str]
        List of input feature column names.
    target_features: list[str], optional 
        List of target feature column names. Default is input_features.
    lookback: int, optional
        Number of time steps to look back for target prediction. Default is 1.
    sample: int, optional
        Sampling rate for creating sequences. Default is 1.
    rollout: bool, optional
        Whether to create sequences for rollout prediction. Default is False.
        
    Attributes
    ----------
    data: pd.DataFrame 
        The data of the dataset.
    input_features: list[str] 
        List of input feature column names.
    target_features: list[str]
        List of target feature column names.
    input_features_length: int 
        Length/Number of input features.
    target: pd.DataFrame 
        The target feature data.
    indices: np.ndarray
        Indices for sampling sequences from data.
    sequence_length: int
        Length of the time series sequence.
    lookback: int, optional 
        Number of time steps to look back for target prediction. Default is 1, e.g one step prediction.
    sample: int, optional
        Sampling rate for creating sequences. Default is 1, 
        meaning always the next element in the data is sampled.
    rollout: bool, optional
        Whether to create sequences for rollout prediction. Default is False.
        
    Example
    -------
    Create dataset with sampling rate of 6 and sequence lenth of 10. 
    That means data is sampled hourly from data.
    >>> dataset = SimpleTimeSeriesWindowDataset('data_path', 10, ['p (mbar)', 'T (degC)'], sample=6) 
    >>> dataset.data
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
        """
        Get a single data sample by index.

        Args
        ----
        index: int 
            Index of the sample.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            A tuple with input and target features for the specified index. 
            The input features have the following shape (sequence_length, input_features_length).
            The target feature has the shape (lookback, input_features_length) if rollout is true, otherwise 
            (1, input_features_length).
        """
        x: np.ndarray = self.data.iloc[self.indices[index]].to_numpy()
        if self.rollout:
            return x[:, :self.input_features_length], x[-self.lookback:, self.input_features_length:]
        return x[:, :self.input_features_length], x[-1, self.input_features_length:]
    
    def __len__(self) -> int:
        """
        Length of the dataset

        Returns
        -------
        int
            Length of the dataset
        """
        return len(self.indices)
