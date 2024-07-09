import torch
from torch import nn


class WeatherPredictor(torch.nn.Module):
    
    def __init__(self, feature_dim: int, hidden_size: int, output_feature_dim: int = 30, num_layers: int = 1, dropout: float = 0) -> None:
        super(WeatherPredictor, self).__init__()
        self.feature_dim = feature_dim
        self.output_feature_dim = output_feature_dim
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, batch_first=True)
        self.output = nn.Linear(hidden_size, output_feature_dim)
        
    def forward(self, x):
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        return self.output(x)