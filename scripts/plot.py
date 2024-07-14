import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.ticker import MaxNLocator
import pandas as pd, numpy as np


def plot_timeseries_predictions(sequence_df: pd.DataFrame, ground_truth: np.ndarray, prediction: np.ndarray, figsize=(10, 5)):
    
    font = {'weight' : 'bold',
        'size'   : 14}
    rc('font', **font)
    
    last_sequence_item = sequence_df.iloc[-1].to_numpy()[np.newaxis, ...]
    ground_truth = np.concatenate([last_sequence_item, ground_truth])
    prediction = np.concatenate([last_sequence_item, prediction])
    
    if sequence_df.shape[1] > 1:
        axes = sequence_df.plot(subplots=True, figsize=figsize, title='Multi step prediction', color='lightblue')
        for i, ax in enumerate(axes):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.plot(np.arange(0, prediction.shape[0]), prediction[:, i], color='green')
            ax.plot(np.arange(0, ground_truth.shape[0]), ground_truth[:, i], color='red')
            ax.set_xlabel('steps')
            ax.set_ylabel(sequence_df.columns[i])
            ax.legend(["previous sequence", "prediction", "ground truth"], loc='upper left')
    else: 
        ax = sequence_df.plot(figsize=(10, 5), title='Multi step prediction', color='lightblue')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.plot(np.arange(0, prediction.shape[0]), prediction, color='green')
        ax.plot(np.arange(0, ground_truth.shape[0]), ground_truth, color='red')
        ax.set_xlabel('steps')
        ax.set_ylabel(sequence_df.columns[i])
        ax.legend(["previous sequence", "prediction", "ground truth"], loc='upper left')
    
    plt.tight_layout()
    plt.show()
    