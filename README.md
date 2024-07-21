# Deep Learning Research Internship



## Installation

- Install miniconda according to https://docs.anaconda.com/miniconda/miniconda-install/.
- Open this folder as a project in a IDE like Visual Studio Code or navigate to this folder in the terminal and run ```conda env create -f environment.yml```. Activate the enviroment using ```conda activate dlri-group-2```.
- Install pytorch in the environment on the gpu (strongly recommended, otherwise the code takes a very long time), if possible, otherwise on the cpu according to https://pytorch.org/get-started/locally/.
- Install torcheval using pip: ```pip install torcheval```.

## General Info

- The code for the training is commented, as is the code for saving the transformed data set (must be commented out and the data set saved so as not to trigger an error) in the notebook for task 2.
- The code for hyperparameter training is commented out in both notebooks(takes a while to run)
- The dataset for task 2 is downloaded using a function that checks the file system to see whether the data already exists. This can trigger an operating system-dependent error and has only been tested under Linux and Windows.
- In general, this code was mainly developed on Linux. There may be path-related problems with mlflow, so it is recommended to set the log_model flag to false if they occur. Also there can be small path-related bugs where we forgot to use os independent path.
- This code was **NOT** tested on goolge colab and likely it will throw an error.
- Each function and class used in one of the notebooks is commented in Numpydoc style