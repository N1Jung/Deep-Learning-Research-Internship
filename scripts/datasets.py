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
                 use_full_target_sequence = False,
                 test_rollout = False) -> None:
        super(WeatherTimeSeriesDataSetV3, self).__init__()
        self.data: pd.DataFrame = data if not isinstance(data, str) else pd.read_parquet(data)
        self.sequence_length = sequence_length
        self.input_features = input_features
        self.target_features = target_features if len(target_features) > 1 else input_features
        self.sample = sample
        self.prepare_data()
        self.indices: list = self.window_strategy() if use_window_strategy else self.split_strategy()
        self.use_full_target_sequence = use_full_target_sequence
        self.test_rollout = test_rollout
        
    def prepare_data(self):
        shifted_df = self.data[self.target_features].shift(-self.sample)
        self.target_features = [column + " Target" for column in self.target_features]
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
        if not self.use_full_target_sequence:
            target = target[-1]
        if self.test_rollout:
            date_features = self.data.iloc[self.indices[index+self.sample]]
            date_features = date_features[['Hour', 'Month', 'Day of Year']].to_numpy()[-1]
            return features, target, date_features
        return features, target
    
    def __len__(self):
        if self.test_rollout:
            return len(self.indices) - self.sample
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