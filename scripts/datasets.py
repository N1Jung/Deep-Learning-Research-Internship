import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Any


class WeatherTimeSeriesDataSetV3(Dataset):

    def __init__(self, data: str | pd.DataFrame, 
                 sequence_length: int, 
                 input_features: list[str],
                 target_features: list[str] = [],
                 sample: int = 6, 
                 use_window_strategy: bool = True,
                 use_full_target_sequence: bool = False,
                 test_rollout: bool = False,
                 rollout_steps: int = 10) -> None:
        super(WeatherTimeSeriesDataSetV3, self).__init__()
        self.data: pd.DataFrame = data if not isinstance(data, str) else pd.read_parquet(data)
        self.sequence_length = sequence_length
        self.input_features = input_features
        self.target_features = target_features if len(target_features) > 1 else input_features
        self.num_target_features = len(self.target_features) 
        self.non_target_features = sorted(set(input_features).difference(target_features), key=input_features.index)
        self.sample = sample
        self.test_rollout = test_rollout
        self.rollout_steps = rollout_steps
        self.prepare_data()
        self.indices: list = self.window_strategy() if use_window_strategy else self.split_strategy()
        self.use_full_target_sequence = use_full_target_sequence
        
    def prepare_data(self):
        if not self.test_rollout:
            shifted_df = self.data[self.target_features].shift(-self.sample)
            self.target_features = [column + " Target" for column in self.target_features]
            shifted_df.columns = self.target_features
        else:
            shifted_df = self.data[self.input_features].shift(-self.sample * self.rollout_steps)
            self.target_features = [column + " Target" for column in self.input_features]
            shifted_df.columns = self.target_features
        self.data = pd.concat([self.data, shifted_df], axis=1).dropna().astype(np.float32)
        
    def split_strategy(self):
        return [np.arange(i + self.sample * (self.sequence_length - 1) * int(i/self.sample), 
                          i + self.sample * (self.sequence_length - 1) * int(i/self.sample) + self.sample * self.sequence_length, 
                          self.sample) 
                            for i in range(int(self.data.shape[0]/self.sequence_length))
                                if i + self.sample * (self.sequence_length - 1) * int(i/self.sample) + self.sample * self.sequence_length <= self.data.shape[0]]
        
    def window_strategy(self):
        return [np.arange(i, i + self.sequence_length * self.sample, self.sample) 
                    for i in range(self.data.shape[0]-self.sample*self.sequence_length)]

    def __getitem__(self, index) -> Any:
        x: pd.Series = self.data.iloc[self.indices[index]]
        features, target = x[self.input_features].to_numpy(), x[self.target_features].to_numpy()
        if self.test_rollout:
            return features, target[-self.rollout_steps:, :self.num_target_features], target[-self.rollout_steps:, self.num_target_features:]
        if not self.use_full_target_sequence:
            target = target[-1]
        return features, target
    
    def __len__(self):
        return len(self.indices)
    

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
        self.input_features = input_features
        self.input_features_length = len(input_features)
        self.target_features = target_features if len(target_features) > 1 else input_features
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


def main():
    df = pd.read_parquet('data/mpi_saale_cleaned_simple_timeencoding.parquet.gzip')
    data = WeatherTimeSeriesDataSetV3(df, 10, df.columns, df.columns.difference(['Hour', 'Month', 'Day of Year']))
    print(data.data[data.target_features].iloc[data.indices[0]])
    data = DataLoader(data)
    
    for X, y in data:
        print(y)
        break
    
    
if __name__ == '__main__':
    main()