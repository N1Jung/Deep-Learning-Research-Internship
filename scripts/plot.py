import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.ticker import MaxNLocator
import pandas as pd, numpy as np
import torch
import torch.utils
import torch.utils.data


def plot_timeseries_predictions(sequence_df: pd.DataFrame, ground_truth: np.ndarray, prediction: np.ndarray, figsize=(10, 5)) -> None:
    """
    Plots timeseries prediction and groundtruth.
    """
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
    
    
def plot_confusion_matrix(model: torch.nn.Module, data: torch.utils.data.DataLoader) -> None:
    """
    Plots the confusion matrix based on the specified model and data.
    """
    import matplotlib.pylab as pylab
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    from matplotlib import style
    style.use('seaborn-v0_8-paper')
    params = {'legend.fontsize': 'large',
         'axes.labelsize': 'large',
         'axes.titlesize': 'xx-large',
         'axes.titleweight': 'bold',
         'xtick.labelsize': 'medium',
         'ytick.labelsize': 'medium'}
    pylab.rcParams.update(params)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    cm = np.array([[0, 0], [0, 0]])

    for X_test, y_test in data:
        X_test, y_test = X_test.to(device), y_test.to(device)
        y_pred = model(X_test)
        cm += confusion_matrix(y_test.int().detach().cpu().numpy(), torch.where(y_pred < 0.5, 0, 1).detach().cpu().numpy())

    # logging confusion matrix, modified version of 
    # https://stackoverflow.com/questions/60480777/plotting-already-calculated-confusion-matrix-using-python
    fig, ax = plt.subplots()
    ls = [0, 1]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=ls)
    disp.plot(include_values=True, cmap='Blues', ax=ax)
    plt.title('Confusion Matrix', fontsize=18)
    plt.tight_layout()
    fig.savefig('confusion_matrix_test.png')
    plt.close(fig=fig)
    