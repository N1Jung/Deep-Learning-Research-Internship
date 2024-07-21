import torch
from torch import nn

STR_TO_ACTIVATION_FUNC_MAP = {
    'relu': nn.ReLU,
    'gelu': nn.GELU,
    'leaky_relu': nn.LeakyReLU
}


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
    
    
class LinearBlock(nn.Module):
    
    def __init__(self, in_features: int, 
                 out_features: int, 
                 activation: str | dict = 'relu', 
                 dropout_rate=0.2, 
                 use_batch_norm=True) -> None:
        super(LinearBlock, self).__init__()
        self.linear = nn.Linear(in_features=in_features, out_features=out_features)
        self.dropout = nn.Dropout(dropout_rate)
        self.norm = nn.BatchNorm1d(out_features)
        if isinstance(activation, str):
            self.activation = STR_TO_ACTIVATION_FUNC_MAP[activation]()
        else:
            act = list(activation.keys())[0]
            params = activation[act]
            self.activation = STR_TO_ACTIVATION_FUNC_MAP[act](**params)
        self.use_batch_norm = use_batch_norm
        
    def forward(self, X):
        X = self.linear(X)
        X = self.dropout(X)
        if self.use_batch_norm:
            X = self.norm(X)
        return self.activation(X)
    
       
class HeartDiseaseClassifier(nn.Module):
    # This class was not used; implements a model able to learn embeddings
    
    def __init__(self,
                 num_features: int = 22, 
                 hidden_layer_size: int = 256,
                 num_hidden_layers: int = 1,
                 dropout_rate: float = 0.2,
                 activation: str | dict = 'relu',
                 embedding_dim: int = 3,
                 embedding_dropout_rate: float = 0.2,
                 use_bce_with_logits_loss: bool = False,
                 use_batch_norm: bool = True,
                 num_embeddings: list[int] = [5, 3, 3, 3]) -> None:
        super(HeartDiseaseClassifier, self).__init__()
        self.embedding_layers = nn.ModuleList([nn.Embedding(n, embedding_dim) for n in num_embeddings])
        self.embedding_dropout = nn.Dropout(embedding_dropout_rate)
        
        self.net_modules = [
            LinearBlock(num_features, hidden_layer_size, 
                        activation=activation, dropout_rate=dropout_rate, use_batch_norm=use_batch_norm),
            *[LinearBlock(hidden_layer_size, hidden_layer_size, 
                          activation=activation, dropout_rate=dropout_rate, use_batch_norm=use_batch_norm) 
                            for _ in range(num_hidden_layers)],
            LinearBlock(hidden_layer_size, int(hidden_layer_size / 4), 
                        activation=activation, dropout_rate=dropout_rate, use_batch_norm=use_batch_norm),
            nn.Linear(int(hidden_layer_size / 4), 1)]
        
        if not use_bce_with_logits_loss:
            self.net_modules += [nn.Sigmoid()]
        
        self.net = nn.Sequential(*self.net_modules)           
        
    def forward(self, x_cont, x_cat):
        if len(self.embedding_layers) > 0:
            x = torch.cat([emb_layer(x_cat[:, i]) for i, emb_layer in enumerate(self.embedding_layers)], 1)
            x = self.embedding_dropout(x)
            x = torch.cat([x_cont, x], 1)
        else:
            x = x_cont
        return self.net(x.float()).reshape(x.shape[0])
    
    
class HeartDiseaseClassifierSimple(nn.Module):
    
    def __init__(self,
                 num_features: int = 23, 
                 hidden_layer_size: int = 256,
                 num_hidden_layers: int = 1,
                 dropout_rate: float = 0.2,
                 activation: str | dict = 'relu',
                 use_batch_norm: bool = True) -> None:
        super(HeartDiseaseClassifierSimple, self).__init__()
        
        self.net_modules = [
            LinearBlock(num_features, hidden_layer_size, 
                        activation=activation, dropout_rate=dropout_rate, use_batch_norm=use_batch_norm),
            *[LinearBlock(hidden_layer_size, hidden_layer_size, 
                          activation=activation, dropout_rate=dropout_rate, use_batch_norm=use_batch_norm) 
                            for _ in range(num_hidden_layers)],
            LinearBlock(hidden_layer_size, int(hidden_layer_size / 4), 
                        activation=activation, dropout_rate=dropout_rate, use_batch_norm=use_batch_norm),
            nn.Linear(int(hidden_layer_size / 4), 1)]
        
        self.net = nn.Sequential(*self.net_modules) 
        self.sigmoid = nn.Sigmoid()
                  
        
    def forward(self, x):
        return self.sigmoid(self.net(x).reshape(x.shape[0]))
    